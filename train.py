"""Unified training, monitoring, and evaluation runner for Project Sollertia."""

import argparse
import json
import math
import os
import time
from contextlib import nullcontext

import torch
import torch.nn.functional as F

from config import ModelConfig, TrainConfig, get_preset
from data import MemmapBatcher
from hint_corpus import NgramHintIndex
from model import build_model, count_parameters
from optim import build_optimizer


def make_hint_tuple(x_cpu_np, hint_index: NgramHintIndex, device: str, dropout_p: float = 0.0):
    import numpy as np

    hid, hlen, hcnt = hint_index.query_batch(x_cpu_np)
    if dropout_p > 0.0:
        drop = np.random.random(hlen.shape) < dropout_p
        hlen[drop] = 0.0
        hcnt[drop] = 0.0
    t_id = torch.from_numpy(hid).to(device, non_blocking=True)
    t_len = torch.from_numpy(hlen).to(device, non_blocking=True)
    t_cnt = torch.from_numpy(hcnt).to(device, non_blocking=True)
    return (t_id, t_len, t_cnt)


def get_lr_scale(step: int, total_steps: int, warmup_steps: int, min_lr_ratio: float) -> float:
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


@torch.no_grad()
def evaluate(model, val_batcher: MemmapBatcher, eval_batches: int, ctx, bytes_per_token: float, n_loops=None, hint_index=None):
    model.eval()
    val_batcher.reset()
    total_ce = 0.0
    loop_deltas_acc = None

    for _ in range(eval_batches):
        x, y = val_batcher.next_batch()
        ht = None
        if hint_index is not None:
            ht = make_hint_tuple(x.cpu().numpy(), hint_index, str(x.device), dropout_p=0.0)
        with ctx:
            kwargs = {"return_diagnostics": True}
            if n_loops is not None:
                kwargs["n_loops"] = n_loops
            if ht is not None:
                kwargs["hint_tuple"] = ht
            out = model(x, y, **kwargs)
        total_ce += out["ce_loss"].item()
        if "loop_deltas" in out:
            if loop_deltas_acc is None:
                loop_deltas_acc = [0.0] * len(out["loop_deltas"])
            for i, d in enumerate(out["loop_deltas"]):
                loop_deltas_acc[i] += d

    avg_ce = total_ce / eval_batches
    ppl = math.exp(min(avg_ce, 20.0))
    bpb = avg_ce / (math.log(2.0) * bytes_per_token)
    res = {"val_loss": avg_ce, "val_ppl": ppl, "val_bpb": bpb}
    if loop_deltas_acc is not None:
        res["loop_deltas"] = [round(d / eval_batches, 4) for d in loop_deltas_acc]
    model.train()
    return res


@torch.no_grad()
def sample_text(model, prompt: str, max_new_tokens: int = 80, temperature: float = 0.8, device: str = "cuda", ctx=None):
    import tiktoken

    model.eval()
    enc = tiktoken.get_encoding("gpt2")
    ids = enc.encode_ordinary(prompt)
    x = torch.tensor([ids], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        x_cond = x[:, -model.cfg.max_seq_len :]
        with (ctx if ctx is not None else nullcontext()):
            out = model(x_cond)
            logits = out["logits"][:, -1, :] / max(temperature, 1e-5)
            probs = F.softmax(logits.float(), dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
        x = torch.cat([x, next_tok], dim=1)

    model.train()
    return enc.decode(x[0].tolist())


def run_training(model_cfg: ModelConfig, train_cfg: TrainConfig):
    torch.manual_seed(train_cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(train_cfg.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pt_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[train_cfg.dtype]
    if device == "cuda" and pt_dtype == torch.bfloat16:
        cc_major, _ = torch.cuda.get_device_capability(0)
        if cc_major < 8 or not torch.cuda.is_bf16_supported():
            print(f"[Info] GPU compute capability {cc_major}.x (< 8.0): switching to native float16 Tensor Cores + GradScaler")
            pt_dtype = torch.float16
    ctx = torch.amp.autocast(device_type=device, dtype=pt_dtype) if device == "cuda" else nullcontext()

    # Load dataset metadata
    meta_path = os.path.join(train_cfg.data_dir, "meta.json")
    with open(meta_path, "r") as f:
        meta = json.load(f)
    bytes_per_token = meta.get("val_bytes_per_token", 4.0)

    train_bin_path = getattr(train_cfg, "train_bin", "") or os.path.join(train_cfg.data_dir, "train.bin")
    train_batcher = MemmapBatcher(
        train_bin_path,
        train_cfg.seq_len,
        train_cfg.micro_batch_size,
        device=device,
        seed=train_cfg.seed,
        sequential=False,
    )
    val_batcher = MemmapBatcher(
        os.path.join(train_cfg.data_dir, "val.bin"),
        train_cfg.seq_len,
        train_cfg.micro_batch_size,
        device=device,
        seed=train_cfg.seed + 1,
        sequential=True,
    )

    # Optional Offline Top-K Teacher Distillation + Rho-1 Selective Excess-Loss (v6)
    teacher_ids_mm = teacher_vals_mm = teacher_ce_mm = None
    teacher_top_k = 0
    teacher_max_start = 0
    if getattr(train_cfg, "teacher_dir", ""):
        import numpy as np

        with open(os.path.join(train_cfg.teacher_dir, "teacher_meta.json")) as f:
            t_meta = json.load(f)
        teacher_top_k = int(t_meta["top_k"])
        n_t = int(t_meta["num_tokens"])
        teacher_ids_mm = np.memmap(os.path.join(train_cfg.teacher_dir, "teacher_ids.bin"), dtype=np.uint16, mode="r", shape=(n_t, teacher_top_k))
        teacher_vals_mm = np.memmap(os.path.join(train_cfg.teacher_dir, "teacher_vals.bin"), dtype=np.float16, mode="r", shape=(n_t, teacher_top_k))
        teacher_ce_mm = np.memmap(os.path.join(train_cfg.teacher_dir, "teacher_ce.bin"), dtype=np.float16, mode="r", shape=(n_t,))
        teacher_max_start = n_t - train_cfg.seq_len - 1
        print(f"[Distill+Rho1] Loaded teacher cache ({t_meta['teacher']}, {n_t/1e6:.1f}M tok, top_k={teacher_top_k}, alpha={train_cfg.distill_alpha}, rho1={train_cfg.rho1_keep_ratio})")

    # Optional PR #380 Zero-Param CPU-RAM N-gram Hint Indices (strict A/B disjoint anti-leakage!)
    hint_idx_a = hint_idx_b = hint_idx_full = None
    train_half_mid = 0
    if model_cfg.use_ngram_hint:
        import numpy as np

        train_mm = np.memmap(train_bin_path, dtype=np.uint16, mode="r")
        effective_train_len = min(len(train_mm), teacher_max_start + train_cfg.seq_len + 1) if teacher_ids_mm is not None else len(train_mm)
        train_half_mid = effective_train_len // 2
        print(f"[Hint] Building strict A/B disjoint train hint tables (mid={train_half_mid/1e6:.1f}M) + full train-only val table...")
        hint_idx_a = NgramHintIndex(model_cfg.hint_table_bits).build_from_tokens(train_mm[:train_half_mid])
        hint_idx_b = NgramHintIndex(model_cfg.hint_table_bits).build_from_tokens(train_mm[train_half_mid:effective_train_len])
        hint_idx_full = NgramHintIndex(model_cfg.hint_table_bits).build_from_tokens(train_mm)
        os.makedirs(os.path.join(train_cfg.out_dir, train_cfg.run_name), exist_ok=True)
        hint_save_path = os.path.join(train_cfg.out_dir, train_cfg.run_name, "hint_index.npz")
        hint_idx_full.save(hint_save_path)
        print(f"[Hint] Saved train-only full hint index to {hint_save_path}")

    raw_model = build_model(model_cfg).to(device)
    init_from = getattr(train_cfg, "init_from", "")
    if init_from:
        ckpt = torch.load(init_from, map_location="cpu", weights_only=True)
        sd = ckpt["model"] if "model" in ckpt else ckpt
        sd_fp32 = {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
        if model_cfg.tie_embeddings and "lm_head.weight" not in sd_fp32 and "tok_emb.weight" in sd_fp32:
            sd_fp32["lm_head.weight"] = sd_fp32["tok_emb.weight"]
        missing, unexpected = raw_model.load_state_dict(sd_fp32, strict=False)
        bad_missing = [k for k in missing if not k.startswith("mtp_")]
        if bad_missing or unexpected:
            raise RuntimeError(f"[InitFrom] Unexpected weight mismatch! bad_missing={bad_missing}, unexpected={unexpected}")
        if model_cfg.tie_embeddings and hasattr(raw_model, "lm_head") and hasattr(raw_model, "tok_emb"):
            raw_model.lm_head.weight = raw_model.tok_emb.weight
        print(f"[InitFrom] Warm-started FP32 master weights from {init_from} (freshly initialized {len(missing)} MTP keys)")
    p_counts = count_parameters(raw_model)

    tokens_per_step = train_cfg.micro_batch_size * train_cfg.grad_accum_steps * train_cfg.seq_len
    total_steps = train_cfg.total_tokens // tokens_per_step
    warmup_steps = max(10, int(total_steps * train_cfg.warmup_ratio))

    run_dir = os.path.join(train_cfg.out_dir, train_cfg.run_name)
    os.makedirs(run_dir, exist_ok=True)
    log_path = os.path.join(run_dir, "metrics.jsonl")

    summary_header = {
        "run_name": train_cfg.run_name,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "params": p_counts,
        "tokens_per_step": tokens_per_step,
        "total_steps": total_steps,
        "model_cfg": model_cfg.to_dict(),
        "train_cfg": train_cfg.to_dict(),
    }
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(summary_header, f, indent=2)

    print("=" * 72)
    print(f"Project Sollertia | Run: {train_cfg.run_name} | Arch: {model_cfg.arch}")
    print(
        f"Params: total={p_counts['total']/1e6:.2f}M | gpu_core={p_counts['non_embedding']/1e6:.2f}M "
        f"| sparse_ram={p_counts.get('sparse_ram', 0)/1e6:.2f}M | emb={p_counts['embedding']/1e6:.2f}M"
    )
    print(
        f"Budget: {train_cfg.total_tokens/1e6:.1f}M tokens | {total_steps} steps "
        f"({tokens_per_step:,} tok/step) | opt={train_cfg.optimizer} | dtype={pt_dtype}"
    )
    print("=" * 72)

    optimizer = build_optimizer(raw_model, train_cfg)
    use_scaler = (device == "cuda" and pt_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    model = torch.compile(raw_model) if (train_cfg.use_compile and device == "cuda") else raw_model

    # Initial eval before training
    init_eval = evaluate(raw_model, val_batcher, min(10, train_cfg.eval_batches), ctx, bytes_per_token)
    print(f"[Step 0] init val_loss={init_eval['val_loss']:.4f} | val_bpb={init_eval['val_bpb']:.4f}")

    best_val_loss = float("inf")
    t_start = time.time()
    t_log = time.time()
    tokens_since_log = 0

    with open(log_path, "w") as log_f:
        for step in range(1, total_steps + 1):
            lr_scale = get_lr_scale(step - 1, total_steps, warmup_steps, train_cfg.min_lr_ratio)
            optimizer.set_lr_scale(lr_scale)
            optimizer.zero_grad(set_to_none=True)

            ce_accum = 0.0
            mid_accum = 0.0
            mtp_accum = 0.0

            for micro_i in range(train_cfg.grad_accum_steps):
                if model_cfg.use_ngram_hint or teacher_ids_mm is not None:
                    import numpy as np

                    max_hi = min(train_batcher.max_start, teacher_max_start) if teacher_ids_mm is not None else train_batcher.max_start
                    if model_cfg.use_ngram_hint:
                        # Strictly sample from Half A -> query Hint Table B (and vice versa): ZERO self-document leakage!
                        use_half_a = ((step + micro_i) % 2 == 0)
                        lo = 0 if use_half_a else train_half_mid
                        hi = (train_half_mid - train_cfg.seq_len - 1) if use_half_a else max_hi
                    else:
                        lo, hi = 0, max_hi

                    ix = train_batcher.rng.integers(lo, hi, size=(train_cfg.micro_batch_size,))
                    offsets = np.arange(train_cfg.seq_len + 1, dtype=np.int64)[None, :]
                    chunks = train_batcher.data[ix[:, None] + offsets].astype(np.int64)
                    x_np = chunks[:, :-1]
                    x = torch.from_numpy(x_np).pin_memory().to(device, non_blocking=True) if device.startswith("cuda") else torch.from_numpy(x_np).to(device)
                    y = torch.from_numpy(chunks[:, 1:]).pin_memory().to(device, non_blocking=True) if device.startswith("cuda") else torch.from_numpy(chunks[:, 1:]).to(device)
                    ht = (
                        make_hint_tuple(x_np, hint_idx_b if use_half_a else hint_idx_a, device, dropout_p=model_cfg.hint_dropout)
                        if model_cfg.use_ngram_hint
                        else None
                    )

                    if teacher_ids_mm is not None:
                        t_off = np.arange(train_cfg.seq_len, dtype=np.int64)[None, :]
                        t_pos = ix[:, None] + t_off  # (B, T)
                        t_ids = torch.from_numpy(teacher_ids_mm[t_pos].astype(np.int64)).to(device, non_blocking=True)
                        t_vals = torch.from_numpy(teacher_vals_mm[t_pos].astype(np.float32)).to(device, non_blocking=True)
                        t_ce = torch.from_numpy(teacher_ce_mm[t_pos].astype(np.float32)).to(device, non_blocking=True)
                        with ctx:
                            out = model(x, y, hint_tuple=ht) if ht is not None else model(x, y)
                            s_logits = out["logits"]  # (B, T, V)
                            # Per-token hard CE & Soft Rho-1 excess-loss weighting (keeps calibration on easy tokens!)
                            s_logits_f = s_logits.float()
                            log_z = torch.logsumexp(s_logits_f, dim=-1)  # (B, T) exact full-vocab partition!
                            y_logit = torch.gather(s_logits_f, -1, y.unsqueeze(-1)).squeeze(-1)
                            s_ce_tok = log_z - y_logit  # Exact full-vocab CE without extra allocation!
                            with torch.no_grad():
                                excess = s_ce_tok - t_ce
                                k_keep = max(1, int(excess.numel() * train_cfg.rho1_keep_ratio))
                                thresh = torch.kthvalue(excess.view(-1), excess.numel() - k_keep + 1).values
                                rho_w = torch.where(excess >= thresh, 1.3, 0.4)
                                rho_w = rho_w / (rho_w.mean() + 1e-6)

                            # Exact Full-Vocab Top-K Distillation: pushes down all 50,288 non-top-K logits!
                            T_kd = train_cfg.distill_temp
                            t_probs = F.softmax(t_vals / T_kd, dim=-1)  # (B, T, K)
                            log_z_t = torch.logsumexp(s_logits_f / T_kd, dim=-1, keepdim=True)  # (B, T, 1)
                            s_topk_logp = torch.gather(s_logits_f, -1, t_ids) / T_kd - log_z_t  # (B, T, K)
                            # Subtract teacher entropy so KD loss >= 0 and matches exact KL scale
                            t_ent = -(t_probs * torch.log(t_probs.clamp_min(1e-8))).sum(dim=-1)
                            kd_tok = (-(t_probs * s_topk_logp).sum(dim=-1) - t_ent) * (T_kd * T_kd)

                            alpha = train_cfg.distill_alpha
                            hard_ce_rho = (s_ce_tok * rho_w).mean()
                            kd_loss = (kd_tok * rho_w).mean()
                            # Clean aux_loss (mid + mtp ONLY, zero detached-CE double-gradient bug!)
                            aux_part = out.get("aux_loss", 0.0)
                            loss = ((1.0 - alpha) * hard_ce_rho + alpha * kd_loss + aux_part) / train_cfg.grad_accum_steps
                    else:
                        with ctx:
                            out = model(x, y, hint_tuple=ht)
                            loss = out["loss"] / train_cfg.grad_accum_steps
                else:
                    x, y = train_batcher.next_batch()
                    with ctx:
                        out = model(x, y)
                        loss = out["loss"] / train_cfg.grad_accum_steps
                if use_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                ce_accum += out["ce_loss"].item() / train_cfg.grad_accum_steps
                if "mid_loss" in out:
                    mid_accum += out["mid_loss"].item() / train_cfg.grad_accum_steps
                if "mtp_loss" in out:
                    mtp_accum += out["mtp_loss"].item() / train_cfg.grad_accum_steps

            if use_scaler:
                for opt in optimizer.optimizers:
                    scaler.unscale_(opt)
                grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), train_cfg.grad_clip).item()
                for opt in optimizer.optimizers:
                    scaler.step(opt)
                scaler.update()
            else:
                grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), train_cfg.grad_clip).item()
                optimizer.step()
            tokens_since_log += tokens_per_step

            if step % train_cfg.log_interval == 0 or step == 1 or step == total_steps:
                now = time.time()
                dt = max(now - t_log, 1e-6)
                tok_s = tokens_since_log / dt
                vram_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
                rec = {
                    "step": step,
                    "tokens": step * tokens_per_step,
                    "train_ce": round(ce_accum, 4),
                    "grad_norm": round(grad_norm, 3),
                    "lr_scale": round(lr_scale, 4),
                    "tok_s": round(tok_s, 1),
                    "vram_gb": round(vram_gb, 2),
                    "elapsed_s": round(now - t_start, 1),
                }
                if mid_accum > 0:
                    rec["mid_ce"] = round(mid_accum, 4)
                if mtp_accum > 0:
                    rec["mtp_ce"] = round(mtp_accum, 4)

                extra = ""
                if mid_accum > 0:
                    extra += f" | mid={mid_accum:.3f}"
                if mtp_accum > 0:
                    extra += f" | mtp={mtp_accum:.3f}"
                print(
                    f"step {step:4d}/{total_steps} | tok={step*tokens_per_step/1e6:6.2f}M "
                    f"| ce={ce_accum:.4f}{extra} | gnorm={grad_norm:.2f} | {tok_s/1e3:.1f}k tok/s "
                    f"| vram={vram_gb:.2f}GB | {now - t_start:.0f}s"
                )
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
                t_log = now
                tokens_since_log = 0

            if step % train_cfg.eval_interval == 0 or step == total_steps:
                ev = evaluate(raw_model, val_batcher, train_cfg.eval_batches, ctx, bytes_per_token, hint_index=hint_idx_full)
                ev_rec = {"step": step, "tokens": step * tokens_per_step, "eval": ev}
                hint_off_str = ""
                if model_cfg.use_ngram_hint:
                    ev_off = evaluate(raw_model, val_batcher, train_cfg.eval_batches, ctx, bytes_per_token, hint_index=None)
                    ev_rec["eval_hints_off"] = ev_off
                    hint_off_str = f" | [Hints OFF: {ev_off['val_loss']:.4f} / ppl={ev_off['val_ppl']:.2f}]"
                log_f.write(json.dumps(ev_rec) + "\n")
                log_f.flush()
                delta_str = f" | loop_deltas={ev['loop_deltas']}" if "loop_deltas" in ev else ""
                print(
                    f"  >>> [EVAL step {step}] val_loss={ev['val_loss']:.4f} | val_bpb={ev['val_bpb']:.4f} "
                    f"| ppl={ev['val_ppl']:.2f}{hint_off_str}{delta_str}"
                )
                if ev["val_loss"] < best_val_loss:
                    best_val_loss = ev["val_loss"]
                    if train_cfg.save_checkpoint:
                        torch.save(
                            {
                                "model": raw_model.state_dict(),
                                "model_cfg": model_cfg.to_dict(),
                                "step": step,
                                "val_loss": best_val_loss,
                                "val_bpb": ev["val_bpb"],
                            },
                            os.path.join(run_dir, "best.pt"),
                        )

    # Test-Time Loop Scaling evaluation for v1!
    test_time_scaling = {}
    if model_cfg.arch == "v1":
        print("\n[Test-Time Compute Scaling Check]")
        for loops in [2, 3, 4, 6, 8]:
            ev_r = evaluate(raw_model, val_batcher, train_cfg.eval_batches, ctx, bytes_per_token, n_loops=loops)
            test_time_scaling[str(loops)] = {"val_loss": round(ev_r["val_loss"], 4), "val_bpb": round(ev_r["val_bpb"], 4)}
            print(f"  loops={loops:2d} (eff_depth={model_cfg.n_prelude + model_cfg.n_core*loops + model_cfg.n_coda:2d}) -> val_loss={ev_r['val_loss']:.4f} | val_bpb={ev_r['val_bpb']:.4f}")

    # Sample generation
    sample = sample_text(raw_model, "In physics, the conservation of energy states that", max_new_tokens=64, device=device, ctx=ctx)
    print(f"\n[Sample Generation]\n{sample}\n")

    final_summary = {
        "run_name": train_cfg.run_name,
        "arch": model_cfg.arch,
        "params": p_counts,
        "best_val_loss": round(best_val_loss, 4),
        "best_val_bpb": round(best_val_loss / (math.log(2.0) * bytes_per_token), 4),
        "total_time_s": round(time.time() - t_start, 1),
        "test_time_scaling": test_time_scaling,
        "sample": sample,
    }
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(final_summary, f, indent=2)
    print(f"[Done] Final summary saved to {run_dir}/summary.json")
    return final_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", type=str, default="v0_baseline")
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--total_tokens", type=int, default=None)
    parser.add_argument("--eval_interval", type=int, default=None)
    parser.add_argument("--micro_batch_size", type=int, default=None)
    parser.add_argument("--grad_accum_steps", type=int, default=None)
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--train_bin", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--init_from", type=str, default=None)
    parser.add_argument("--lr_scale", type=float, default=None)
    parser.add_argument("--min_lr_ratio", type=float, default=None)
    parser.add_argument("--seq_len", type=int, default=None)
    parser.add_argument("--rope_theta", type=float, default=None)
    parser.add_argument("--hint_table_bits", type=int, default=None)
    parser.add_argument("--mid_aux_weight", type=float, default=None)
    parser.add_argument("--no_compile", action="store_true")
    args = parser.parse_args()

    m_cfg, t_cfg = get_preset(args.preset)
    if args.run_name is not None:
        t_cfg.run_name = args.run_name
    if args.total_tokens is not None:
        t_cfg.total_tokens = args.total_tokens
    if args.eval_interval is not None:
        t_cfg.eval_interval = args.eval_interval
    if args.micro_batch_size is not None:
        t_cfg.micro_batch_size = args.micro_batch_size
    if args.grad_accum_steps is not None:
        t_cfg.grad_accum_steps = args.grad_accum_steps
    if args.data_dir is not None:
        t_cfg.data_dir = args.data_dir
    if args.train_bin is not None:
        t_cfg.train_bin = args.train_bin
    if args.out_dir is not None:
        t_cfg.out_dir = args.out_dir
    if args.init_from is not None:
        t_cfg.init_from = args.init_from
    if args.lr_scale is not None:
        t_cfg.lr *= args.lr_scale
        t_cfg.muon_lr *= args.lr_scale
    if args.min_lr_ratio is not None:
        t_cfg.min_lr_ratio = args.min_lr_ratio
    if args.seq_len is not None:
        t_cfg.seq_len = args.seq_len
        m_cfg.max_seq_len = max(m_cfg.max_seq_len, args.seq_len)
    if args.rope_theta is not None:
        m_cfg.rope_theta = args.rope_theta
    if args.hint_table_bits is not None:
        m_cfg.hint_table_bits = args.hint_table_bits
    if args.mid_aux_weight is not None:
        m_cfg.mid_layer_aux_weight = args.mid_aux_weight
    if args.no_compile:
        t_cfg.use_compile = False

    run_training(m_cfg, t_cfg)
