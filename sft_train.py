"""
Lightweight Instruction SFT (Chat Fine-Tuning) for Project Sollertia.
Transforms a pretrained Sollertia base model into a genuinely usable English mini-assistant
using assistant-only loss masking over clean instruction-response pairs (yahma/alpaca-cleaned
or HuggingFaceTB/smoltalk), saving a clean FP16 inference checkpoint ready for infer_laptop.py.
"""

import argparse
import json
import math
import os
import time
import torch
import torch.nn.functional as F

from config import ModelConfig
from model import build_model
from infer_laptop import load_model_safe, generate


def build_sft_examples(
    max_examples: int = 45000,
    max_seq_len: int = 1024,
    use_smoltalk: bool = True,
    replay_bin: str = "",
    replay_ratio: float = 0.10,
):
    import numpy as np
    import tiktoken
    from datasets import load_dataset

    enc = tiktoken.get_encoding("gpt2")
    eot = 50256
    samples = []

    # 1. Clean multi-turn / small-LLM-optimized dialogues from HuggingFaceTB/smol-smoltalk
    if use_smoltalk:
        smol_target = int(max_examples * 0.45)
        print(f"[SFT] Loading HuggingFaceTB/smol-smoltalk (target {smol_target:,} dialogues)...")
        try:
            ds_smol = load_dataset("HuggingFaceTB/smol-smoltalk", split="train", streaming=True)
            for ex in ds_smol:
                if len(samples) >= smol_target:
                    break
                msgs = ex.get("messages") or []
                if len(msgs) < 2:
                    continue
                full = []
                labels = []
                valid = True
                for m in msgs:
                    role = m.get("role", "")
                    content = (m.get("content") or "").strip()
                    if not content:
                        valid = False
                        break
                    if role == "user":
                        p_ids = enc.encode_ordinary(f"User: {content}\nAssistant: ")
                        full.extend(p_ids)
                        labels.extend([-100] * len(p_ids))
                    elif role == "assistant":
                        a_ids = enc.encode_ordinary(content) + [eot]
                        full.extend(a_ids)
                        labels.extend(a_ids)
                if not valid or len(full) > max_seq_len or len(full) < 12:
                    continue
                inputs = full[:-1]
                shifted_labels = labels[1:]
                if any(t != -100 for t in shifted_labels):
                    samples.append((inputs, shifted_labels))
            print(f"[SFT] Collected {len(samples):,} smol-smoltalk multi-turn dialogues.")
        except Exception as e:
            print(f"[SFT] smol-smoltalk skipped ({e}); using Alpaca-Cleaned.")

    # 2. High-quality general instructions from yahma/alpaca-cleaned
    print("[SFT] Loading yahma/alpaca-cleaned...")
    ds = load_dataset("yahma/alpaca-cleaned", split="train")
    for ex in ds:
        if len(samples) >= max_examples:
            break
        inst = (ex.get("instruction") or "").strip()
        inp = (ex.get("input") or "").strip()
        out = (ex.get("output") or "").strip()
        if not inst or not out:
            continue
        user_txt = f"{inst}\n{inp}" if inp else inst
        prompt_str = f"User: {user_txt}\nAssistant: "
        p_ids = enc.encode_ordinary(prompt_str)
        a_ids = enc.encode_ordinary(out) + [eot]
        full = p_ids + a_ids
        if len(full) > max_seq_len or len(full) < 8:
            continue
        labels = [-100] * (len(p_ids) - 1) + a_ids
        inputs = full[:-1]
        samples.append((inputs, labels))

    # 3. Pretraining Replay (10%) to prevent catastrophic forgetting on LAMBADA / world knowledge!
    if replay_bin and os.path.exists(replay_bin) and replay_ratio > 0.0:
        n_replay = int(len(samples) * replay_ratio)
        mm = np.memmap(replay_bin, dtype=np.uint16, mode="r")
        rng = np.random.default_rng(42)
        chunk_len = min(512, max_seq_len - 1)
        starts = rng.integers(0, len(mm) - chunk_len - 2, size=n_replay)
        for st in starts:
            toks = mm[st : st + chunk_len + 1].astype(np.int64).tolist()
            samples.append((toks[:-1], toks[1:]))
        print(f"[SFT] Added {n_replay:,} clean pretraining replay chunks from {replay_bin} (anti-forgetting).")

    print(f"[SFT] Prepared {len(samples):,} total assistant-masked + replay examples.")
    return samples


def run_sft(
    base_ckpt: str,
    out_path: str,
    max_examples: int = 45000,
    epochs: int = 2,
    batch_size: int = 8,
    grad_accum: int = 4,
    lr: float = 1.0e-4,
    replay_bin: str = "",
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = load_model_safe(base_ckpt, device, use_fp16_weights=False)
    model.train()

    if model.cfg.max_seq_len > 1024 or getattr(model.cfg, "n_layers", 12) > 12:
        eff_bs = batch_size * grad_accum
        batch_size = min(batch_size, 2)
        grad_accum = max(1, eff_bs // batch_size)
        print(f"[SFT] Auto-scaled for long-ctx/deep model: batch_size={batch_size}, grad_accum={grad_accum}")

    samples = build_sft_examples(max_examples=max_examples, max_seq_len=model.cfg.max_seq_len, replay_bin=replay_bin)
    val_split = min(500, max(100, len(samples) // 25))
    val_samples = samples[:val_split]
    train_samples = samples[val_split:]

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.02, fused=(device == "cuda"))
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ctx = torch.amp.autocast(device_type="cuda", dtype=torch.float16) if use_amp else torch.no_grad()

    total_steps = (len(train_samples) * epochs) // (batch_size * grad_accum)
    warmup = max(20, total_steps // 15)
    print(f"[SFT] Training {epochs} epochs | {total_steps} steps | lr={lr} | train={len(train_samples)} val={len(val_samples)}")

    def make_batch(batch_items):
        max_l = max(len(x) for x, _ in batch_items)
        # Pad to multiple of 8 for Tensor Cores
        max_l = ((max_l + 7) // 8) * 8
        bx = torch.full((len(batch_items), max_l), 50256, dtype=torch.long)
        by = torch.full((len(batch_items), max_l), -100, dtype=torch.long)
        for bi, (inp, lab) in enumerate(batch_items):
            bx[bi, : len(inp)] = torch.tensor(inp, dtype=torch.long)
            by[bi, : len(lab)] = torch.tensor(lab, dtype=torch.long)
        return bx.to(device, non_blocking=True), by.to(device, non_blocking=True)

    @torch.no_grad()
    def eval_sft():
        model.eval()
        tot_loss, n_b = 0.0, 0
        for s in range(0, len(val_samples), batch_size):
            bx, by = make_batch(val_samples[s : s + batch_size])
            with ctx:
                logits = model(bx)["logits"]
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), by.view(-1), ignore_index=-100)
            tot_loss += loss.item()
            n_b += 1
        model.train()
        return tot_loss / max(1, n_b)

    init_val = eval_sft()
    print(f"[SFT] Init val_loss={init_val:.4f}")
    best_val = init_val

    import random
    rng = random.Random(42)
    step = 0
    t0 = time.time()

    for ep in range(epochs):
        rng.shuffle(train_samples)
        ptr = 0
        while ptr + batch_size * grad_accum <= len(train_samples):
            step += 1
            if step <= warmup:
                cur_lr = lr * (step / warmup)
            else:
                prog = (step - warmup) / max(1, total_steps - warmup)
                cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0))))
            for g in optimizer.param_groups:
                g["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            loss_acc = 0.0
            for _ in range(grad_accum):
                bx, by = make_batch(train_samples[ptr : ptr + batch_size])
                ptr += batch_size
                with ctx:
                    logits = model(bx)["logits"]
                    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), by.view(-1), ignore_index=-100) / grad_accum
                scaler.scale(loss).backward()
                loss_acc += loss.item()

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            if step % 50 == 0 or step == total_steps:
                print(f"[SFT ep {ep+1}] step {step:4d}/{total_steps} | loss={loss_acc:.4f} | lr={cur_lr:.2e} | {time.time()-t0:.0f}s")
            if step % 200 == 0 or step == total_steps:
                vl = eval_sft()
                print(f"  >>> [SFT EVAL step {step}] val_loss={vl:.4f}")
                if vl < best_val:
                    best_val = vl
                    # Save clean FP16 inference checkpoint (stripped of MTP + duplicate tied lm_head)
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
                            "base_val_loss": ckpt.get("val_loss"),
                        },
                        out_path,
                    )

    # Quick chat samples!
    model.eval()
    print("\n[SFT Sample Chats]")
    for q in [
        "User: Explain what gravity is in simple terms.\nAssistant:",
        "User: Give me three tips for studying effectively.\nAssistant:",
    ]:
        txt, _ = generate(model, q, max_new_tokens=80, temperature=0.7, top_k=40, repetition_penalty=1.15, device=device)
        print(f"---\n{txt}\n")
    print(f"[SFT Done] Best val_loss={best_val:.4f} saved to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_ckpt", type=str, required=True)
    parser.add_argument("--out_ckpt", type=str, required=True)
    parser.add_argument("--max_examples", type=int, default=45000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--replay_bin", type=str, default="")
    args = parser.parse_args()
    run_sft(
        args.base_ckpt,
        args.out_ckpt,
        max_examples=args.max_examples,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        replay_bin=args.replay_bin,
    )
