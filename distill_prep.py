"""
Offline Top-K Teacher Logit + Rho-1 Reference Loss precomputation for Project Sollertia (v6).
Runs a single FP16 forward pass of openai-community/gpt2-large (774M, exact same gpt2 50257 tokenizer)
over train.bin and writes memory-mapped shards:
  - teacher_ids.bin   (uint16, N x K)
  - teacher_vals.bin  (float16, N x K)  [top-K log-softmax or raw logits]
  - teacher_ce.bin    (float16, N)      [exact per-token CE loss for Rho-1 Selective LM!]
"""

import argparse
import json
import os
import time
import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def build_teacher_cache(
    data_dir: str,
    out_dir: str,
    model_name: str = "openai-community/gpt2-large",
    num_tokens: int = 50_000_000,
    top_k: int = 16,
    seq_len: int = 1024,
    batch_size: int = 16,
):
    from transformers import AutoModelForCausalLM

    os.makedirs(out_dir, exist_ok=True)
    meta_path = os.path.join(out_dir, "teacher_meta.json")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        if meta.get("num_tokens", 0) >= num_tokens and meta.get("top_k") == top_k:
            print(f"[DistillPrep] Reusing existing teacher cache in {out_dir}: {meta}")
            return meta

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[DistillPrep] Loading teacher {model_name} in fp16 on {device}...")
    teacher = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16).to(device).eval()

    train_mm = np.memmap(os.path.join(data_dir, "train.bin"), dtype=np.uint16, mode="r")
    n_seqs = min(num_tokens, len(train_mm) - 1) // seq_len
    actual_tokens = n_seqs * seq_len
    print(f"[DistillPrep] Caching {actual_tokens/1e6:.2f}M tokens ({n_seqs} seqs of {seq_len}), top_k={top_k}...")

    ids_mm = np.memmap(os.path.join(out_dir, "teacher_ids.bin"), dtype=np.uint16, mode="w+", shape=(actual_tokens, top_k))
    vals_mm = np.memmap(os.path.join(out_dir, "teacher_vals.bin"), dtype=np.float16, mode="w+", shape=(actual_tokens, top_k))
    ce_mm = np.memmap(os.path.join(out_dir, "teacher_ce.bin"), dtype=np.float16, mode="w+", shape=(actual_tokens,))

    t0 = time.time()
    done_seqs = 0
    for start_seq in range(0, n_seqs, batch_size):
        b = min(batch_size, n_seqs - start_seq)
        tok_start = start_seq * seq_len
        tok_end = (start_seq + b) * seq_len
        # Grab x (b, seq_len) and y (b, seq_len)
        raw = train_mm[tok_start : tok_end + 1].astype(np.int64)
        x_np = raw[:-1].reshape(b, seq_len)
        y_np = raw[1:].reshape(b, seq_len)

        x = torch.from_numpy(x_np).to(device, non_blocking=True)
        y = torch.from_numpy(y_np).to(device, non_blocking=True)

        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            logits = teacher(x).logits  # (b, seq_len, 50257)

        # Compute exact per-token teacher CE for Rho-1
        ce = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), reduction="none")
        # Extract top-K logits & ids
        top_v, top_i = torch.topk(logits, top_k, dim=-1)  # (b, seq_len, K)

        ids_mm[tok_start:tok_end] = top_i.reshape(-1, top_k).cpu().numpy().astype(np.uint16)
        vals_mm[tok_start:tok_end] = top_v.reshape(-1, top_k).cpu().numpy().astype(np.float16)
        ce_mm[tok_start:tok_end] = ce.cpu().numpy().astype(np.float16)

        done_seqs += b
        if done_seqs % (batch_size * 40) == 0 or done_seqs == n_seqs:
            dt = time.time() - t0
            toks_done = done_seqs * seq_len
            print(
                f"[DistillPrep] {toks_done/1e6:5.2f}M / {actual_tokens/1e6:.2f}M tokens "
                f"| {toks_done/dt/1e3:.1f}k tok/s | elapsed={dt:.0f}s"
            )

    ids_mm.flush()
    vals_mm.flush()
    ce_mm.flush()

    meta = {
        "teacher": model_name,
        "num_tokens": int(actual_tokens),
        "seq_len": int(seq_len),
        "top_k": int(top_k),
        "prep_seconds": round(time.time() - t0, 1),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[DistillPrep] Finished in {meta['prep_seconds']}s! Saved to {out_dir}")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="/content/sollertia_data")
    parser.add_argument("--out_dir", type=str, default="/content/sollertia_teacher")
    parser.add_argument("--model_name", type=str, default="openai-community/gpt2-large")
    parser.add_argument("--num_tokens", type=int, default=50_000_000)
    parser.add_argument("--top_k", type=int, default=16)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()
    build_teacher_cache(
        args.data_dir, args.out_dir, args.model_name, args.num_tokens, args.top_k, batch_size=args.batch_size
    )
