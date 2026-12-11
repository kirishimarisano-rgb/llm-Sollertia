"""
Lightweight ORPO (Odds-Ratio Preference Optimization, Hong et al. 2024) for Project Sollertia.
Aligns a 90M-class SFT model WITHOUT needing a separate reference model in GPU VRAM!
Loss: L_ORPO = L_SFT(chosen) + beta * (-log sigmoid(log_odds(chosen) - log_odds(rejected)))
where log_odds(y|x) = log(p(y|x) / (1 - p(y|x))), with p(y|x) = exp(mean_logprob(y|x)).
"""

import argparse
import math
import os
import random
import time
import torch
import torch.nn.functional as F

from infer_laptop import load_model_safe, generate


def build_preference_pairs(max_pairs: int = 8000, max_seq_len: int = 1024):
    import tiktoken
    from datasets import load_dataset

    enc = tiktoken.get_encoding("gpt2")
    eot = 50256
    pairs = []

    sources = [
        ("argilla/distilabel-capybara-dpo-7k-binarized", "train"),
        ("HuggingFaceH4/ultrafeedback_binarized", "train_prefs"),
    ]
    for ds_name, split in sources:
        if len(pairs) >= max_pairs:
            break
        print(f"[ORPO] Loading {ds_name} ({split})...")
        try:
            ds = load_dataset(ds_name, split=split, streaming=True)
            for ex in ds:
                if len(pairs) >= max_pairs:
                    break
                chosen_msgs = ex.get("chosen") or []
                rejected_msgs = ex.get("rejected") or []
                if len(chosen_msgs) < 2 or len(rejected_msgs) < 2:
                    continue
                # Extract last user->assistant turn
                user_msg = ""
                chosen_resp = ""
                rejected_resp = ""
                for m in chosen_msgs:
                    if m.get("role") == "user":
                        user_msg = (m.get("content") or "").strip()
                    elif m.get("role") == "assistant":
                        chosen_resp = (m.get("content") or "").strip()
                for m in rejected_msgs:
                    if m.get("role") == "assistant":
                        rejected_resp = (m.get("content") or "").strip()
                if not user_msg or not chosen_resp or not rejected_resp or chosen_resp == rejected_resp:
                    continue
                p_ids = enc.encode_ordinary(f"User: {user_msg}\nAssistant: ")
                c_ids = enc.encode_ordinary(chosen_resp) + [eot]
                r_ids = enc.encode_ordinary(rejected_resp) + [eot]
                if len(p_ids) + len(c_ids) > max_seq_len or len(p_ids) + len(r_ids) > max_seq_len:
                    continue
                if len(c_ids) < 4 or len(r_ids) < 4:
                    continue
                pairs.append((p_ids, c_ids, r_ids))
        except Exception as e:
            print(f"[ORPO] Skipped {ds_name}: {e}")

    print(f"[ORPO] Prepared {len(pairs):,} clean preference pairs.")
    return pairs


def seq_mean_logprob(logits: torch.Tensor, labels: torch.Tensor):
    """Computes per-example mean log-prob and CE loss over non-masked (-100) response tokens."""
    B, T, V = logits.shape
    logp = F.log_softmax(logits.float(), dim=-1)
    mask = (labels != -100)
    safe_labels = labels.clamp(min=0)
    tok_lp = logp.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1) * mask
    lengths = mask.sum(dim=-1).clamp(min=1)
    mean_lp = tok_lp.sum(dim=-1) / lengths  # (B,) negative
    sft_loss = (-mean_lp).mean()
    return mean_lp, sft_loss


def compute_orpo_loss(model, bx_c, by_c, bx_r, by_r, beta: float, ctx):
    with ctx:
        logits_c = model(bx_c)["logits"]
        logits_r = model(bx_r)["logits"]
    lp_c, sft_loss = seq_mean_logprob(logits_c, by_c)
    lp_r, _ = seq_mean_logprob(logits_r, by_r)
    # log_odds = log(p / (1 - p)) = lp - log(1 - exp(lp))
    log_odds_c = lp_c - torch.log1p(-torch.exp(lp_c.clamp(max=-1e-5)).clamp(max=1.0 - 1e-6))
    log_odds_r = lp_r - torch.log1p(-torch.exp(lp_r.clamp(max=-1e-5)).clamp(max=1.0 - 1e-6))
    log_ratio = log_odds_c - log_odds_r
    or_loss = -F.logsigmoid(log_ratio).mean()
    pref_acc = (log_ratio > 0).float().mean().item()
    return sft_loss + beta * or_loss, sft_loss.item(), or_loss.item(), pref_acc


def run_orpo(
    base_ckpt: str,
    out_path: str,
    max_pairs: int = 8000,
    epochs: int = 1,
    batch_size: int = 4,
    grad_accum: int = 8,
    lr: float = 3e-5,
    beta: float = 0.15,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = load_model_safe(base_ckpt, device, use_fp16_weights=False)
    model.train()

    if model.cfg.max_seq_len > 1024 or getattr(model.cfg, "n_layers", 12) > 12:
        eff_bs = batch_size * grad_accum
        batch_size = 1
        grad_accum = max(1, eff_bs)
        print(f"[ORPO] Auto-scaled for long-ctx/deep model: batch_size={batch_size}, grad_accum={grad_accum}")

    pairs = build_preference_pairs(max_pairs=max_pairs, max_seq_len=model.cfg.max_seq_len)
    val_n = min(300, max(60, len(pairs) // 20))
    val_pairs = pairs[:val_n]
    train_pairs = pairs[val_n:]

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=(device == "cuda"))
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ctx = torch.amp.autocast(device_type="cuda", dtype=torch.float16) if use_amp else torch.no_grad()

    total_steps = (len(train_pairs) * epochs) // (batch_size * grad_accum)
    warmup = max(10, total_steps // 10)
    print(f"[ORPO] Training {epochs} ep | {total_steps} steps | lr={lr} | beta={beta} | train={len(train_pairs)} val={len(val_pairs)}")

    def make_pair_batch(items):
        def pad_side(seqs_labels):
            ml = max(len(x) for x, _ in seqs_labels)
            ml = ((ml + 7) // 8) * 8
            bx = torch.full((len(seqs_labels), ml), 50256, dtype=torch.long)
            by = torch.full((len(seqs_labels), ml), -100, dtype=torch.long)
            for i, (inp, lab) in enumerate(seqs_labels):
                bx[i, : len(inp)] = torch.tensor(inp, dtype=torch.long)
                by[i, : len(lab)] = torch.tensor(lab, dtype=torch.long)
            return bx.to(device, non_blocking=True), by.to(device, non_blocking=True)

        c_list = [((p + c)[:-1], [-100] * (len(p) - 1) + c) for p, c, _ in items]
        r_list = [((p + r)[:-1], [-100] * (len(p) - 1) + r) for p, _, r in items]
        return (*pad_side(c_list), *pad_side(r_list))

    @torch.no_grad()
    def eval_orpo():
        model.eval()
        tot_loss, tot_acc, n_b = 0.0, 0.0, 0
        for s in range(0, len(val_pairs), batch_size):
            batch = val_pairs[s : s + batch_size]
            if not batch:
                continue
            bx_c, by_c, bx_r, by_r = make_pair_batch(batch)
            loss, _, _, acc = compute_orpo_loss(model, bx_c, by_c, bx_r, by_r, beta, ctx)
            tot_loss += loss.item()
            tot_acc += acc
            n_b += 1
        model.train()
        return tot_loss / max(1, n_b), tot_acc / max(1, n_b)

    init_loss, init_acc = eval_orpo()
    print(f"[ORPO] Init val_loss={init_loss:.4f} | pref_acc={init_acc*100:.1f}%")
    best_val = init_loss

    rng = random.Random(42)
    step = 0
    t0 = time.time()
    for ep in range(epochs):
        rng.shuffle(train_pairs)
        ptr = 0
        while ptr + batch_size * grad_accum <= len(train_pairs):
            step += 1
            if step <= warmup:
                cur_lr = lr * (step / warmup)
            else:
                prog = (step - warmup) / max(1, total_steps - warmup)
                cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0))))
            for g in optimizer.param_groups:
                g["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            l_acc = sft_acc = or_acc = p_acc = 0.0
            for _ in range(grad_accum):
                bx_c, by_c, bx_r, by_r = make_pair_batch(train_pairs[ptr : ptr + batch_size])
                ptr += batch_size
                loss, sl, ol, pa = compute_orpo_loss(model, bx_c, by_c, bx_r, by_r, beta, ctx)
                scaler.scale(loss / grad_accum).backward()
                l_acc += loss.item() / grad_accum
                sft_acc += sl / grad_accum
                or_acc += ol / grad_accum
                p_acc += pa / grad_accum

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            if step % 25 == 0 or step == total_steps:
                print(f"[ORPO ep {ep+1}] step {step:4d}/{total_steps} | loss={l_acc:.4f} (sft={sft_acc:.3f}, or={or_acc:.3f}) | pref_acc={p_acc*100:.1f}% | {time.time()-t0:.0f}s")
            if step % 75 == 0 or step == total_steps:
                vl, va = eval_orpo()
                print(f"  >>> [ORPO EVAL step {step}] val_loss={vl:.4f} | val_pref_acc={va*100:.1f}%")
                if vl < best_val:
                    best_val = vl
                    m_cfg = model.cfg.to_dict()
                    m_cfg["mtp_steps"] = 0
                    clean_state = {}
                    for k, v in model.state_dict().items():
                        if k.startswith("mtp_"):
                            continue
                        if k == "lm_head.weight" and m_cfg.get("tie_embeddings", True):
                            continue
                        clean_state[k] = v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()
                    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
                    torch.save(
                        {
                            "model": clean_state,
                            "model_cfg": m_cfg,
                            "sft_val_loss": round(best_val, 4),
                            "orpo_pref_acc": round(va * 100.0, 2),
                            "base_val_loss": ckpt.get("base_val_loss") or ckpt.get("val_loss"),
                        },
                        out_path,
                    )

    model.eval()
    print("\n[ORPO Sample Chats]")
    for q in [
        "User: Explain what gravity is in simple terms.\nAssistant:",
        "User: Give me three tips for studying effectively.\nAssistant:",
    ]:
        txt, _ = generate(model, q, max_new_tokens=96, temperature=0.7, top_k=40, repetition_penalty=1.15, device=device)
        print(f"---\n{txt}\n")
    print(f"[ORPO Done] Best val_loss={best_val:.4f} saved to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_ckpt", type=str, required=True)
    parser.add_argument("--out_ckpt", type=str, required=True)
    parser.add_argument("--max_pairs", type=int, default=8000)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--beta", type=float, default=0.15)
    args = parser.parse_args()
    run_orpo(args.base_ckpt, args.out_ckpt, max_pairs=args.max_pairs, epochs=args.epochs, lr=args.lr, beta=args.beta)
