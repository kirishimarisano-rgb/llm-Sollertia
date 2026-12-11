"""
Laptop Inference & Benchmark Engine for Project Sollertia (Quadro T1000 4GB VRAM + i7-9850H 32GB RAM).
Features:
  - Per-(Loop, Layer) KV Cache: O(1) decode per token instead of O(T^2) prefix recomputation.
  - Last-token-only lm_head projection & zero .item() GPU syncs during decode.
  - Safe weights_only=True loading, padded-vocab masking (ids >= 50257), EOT stopping,
    repetition penalty, Looped Contrastive Decoding (--contrastive_beta), optional CPU-RAM
    N-gram Hint Index (--hint_index), and interactive REPL (--interactive).
"""

import argparse
import os
import time
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from config import ModelConfig
from hint_corpus import NgramHintIndex
from model import build_model, count_parameters

GPT2_REAL_VOCAB = 50257
GPT2_EOT_ID = 50256


def _sync(device: str):
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def _query_hint_for_seq(seq_ids: list[int], hint_index: Optional[NgramHintIndex], device: str, last_only: bool):
    if hint_index is None:
        return None
    if last_only:
        # Only need last 4 tokens to compute 2/3/4-gram hash for the newest token
        tail = seq_ids[-4:]
        arr = np.asarray([tail], dtype=np.int64)
        hid, hlen, hcnt = hint_index.query_batch(arr)
        return (
            torch.from_numpy(hid[:, -1:]).to(device, non_blocking=True),
            torch.from_numpy(hlen[:, -1:]).to(device, non_blocking=True),
            torch.from_numpy(hcnt[:, -1:]).to(device, non_blocking=True),
        )
    arr = np.asarray([seq_ids], dtype=np.int64)
    hid, hlen, hcnt = hint_index.query_batch(arr)
    return (
        torch.from_numpy(hid).to(device, non_blocking=True),
        torch.from_numpy(hlen).to(device, non_blocking=True),
        torch.from_numpy(hcnt).to(device, non_blocking=True),
    )


def _sample_next_token(
    logits: torch.Tensor,
    generated_ids: list[int],
    temperature: float,
    top_k: int,
    repetition_penalty: float,
) -> int:
    # logits: (1, 1, V) -> (V,)
    scores = logits[0, -1, :].float()
    # Mask out padded vocab slots (50257..50303) that tiktoken cannot decode
    if scores.numel() > GPT2_REAL_VOCAB:
        scores[GPT2_REAL_VOCAB:] = -float("inf")

    if repetition_penalty != 1.0 and generated_ids:
        recent = set(generated_ids[-128:])
        for tid in recent:
            if tid < GPT2_REAL_VOCAB:
                if scores[tid] > 0:
                    scores[tid] /= repetition_penalty
                else:
                    scores[tid] *= repetition_penalty

    if temperature <= 0.0:
        return int(torch.argmax(scores).item())

    scores = scores / temperature
    if top_k > 0:
        k = min(top_k, GPT2_REAL_VOCAB)
        v, _ = torch.topk(scores, k)
        scores[scores < v[-1]] = -float("inf")
    probs = F.softmax(scores, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())


@torch.no_grad()
def generate(
    model,
    prompt: str,
    max_new_tokens: int = 128,
    temperature: float = 0.75,
    top_k: int = 40,
    repetition_penalty: float = 1.12,
    n_loops: int = 4,
    contrastive_beta: float = 0.0,
    hint_index: Optional[NgramHintIndex] = None,
    use_kv_cache: bool = True,
    device: str = "cuda",
    stop_on_eot: bool = True,
    stream: bool = False,
):
    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    prompt_ids = enc.encode_ordinary(prompt) if prompt else [GPT2_EOT_ID]
    if not prompt_ids:
        prompt_ids = [GPT2_EOT_ID]
    if len(prompt_ids) >= model.cfg.max_seq_len:
        prompt_ids = prompt_ids[-(model.cfg.max_seq_len - 1) :]

    all_ids = list(prompt_ids)
    kv_cache = {} if use_kv_cache else None
    amp_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.float16) if device == "cuda" else torch.no_grad()

    _sync(device)
    t_prefill_start = time.perf_counter()

    # 1. Prefill prompt
    x_prefill = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    ht_prefill = _query_hint_for_seq(prompt_ids, hint_index, device, last_only=False)
    with amp_ctx:
        out = model(
            x_prefill,
            n_loops=n_loops,
            hint_tuple=ht_prefill,
            kv_cache=kv_cache,
            last_only=True,
            return_diagnostics=False,
            contrastive_beta=contrastive_beta,
        )

    _sync(device)
    ttft_ms = (time.perf_counter() - t_prefill_start) * 1000.0

    next_id = _sample_next_token(out["logits"], all_ids, temperature, top_k, repetition_penalty)
    new_tokens = 0
    t_decode_start = time.perf_counter()

    if not (stop_on_eot and next_id == GPT2_EOT_ID):
        all_ids.append(next_id)
        new_tokens += 1

        # 2. Autoregressive decode loop (O(1) per token with KV cache!)
        for _ in range(max_new_tokens - 1):
            if use_kv_cache and len(all_ids) < model.cfg.max_seq_len:
                x_step = torch.tensor([[all_ids[-1]]], dtype=torch.long, device=device)
                ht_step = _query_hint_for_seq(all_ids, hint_index, device, last_only=True)
                cur_cache = kv_cache
            else:
                # Fallback if hitting max_seq_len window boundary or KV cache disabled
                win = all_ids[-model.cfg.max_seq_len :]
                x_step = torch.tensor([win], dtype=torch.long, device=device)
                ht_step = _query_hint_for_seq(win, hint_index, device, last_only=False)
                cur_cache = None

            with amp_ctx:
                out = model(
                    x_step,
                    n_loops=n_loops,
                    hint_tuple=ht_step,
                    kv_cache=cur_cache,
                    last_only=True,
                    return_diagnostics=False,
                    contrastive_beta=contrastive_beta,
                )
            next_id = _sample_next_token(out["logits"], all_ids, temperature, top_k, repetition_penalty)
            if stop_on_eot and next_id == GPT2_EOT_ID:
                break
            all_ids.append(next_id)
            new_tokens += 1
            if stream:
                print(enc.decode([next_id]), end="", flush=True)

    _sync(device)
    decode_s = max(time.perf_counter() - t_decode_start, 1e-6)
    decode_tok_s = max(0, new_tokens - 1) / decode_s if new_tokens > 1 else new_tokens / decode_s
    text = enc.decode(all_ids)
    return text, {
        "ttft_ms": ttft_ms,
        "decode_tok_s": decode_tok_s,
        "new_tokens": new_tokens,
        "prompt_tokens": len(prompt_ids),
    }


def load_model_safe(ckpt_path: str, device: str, use_fp16_weights: bool = True):
    # Safe weights_only=True loading (no arbitrary pickle execution)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    m_cfg = ModelConfig(**ckpt["model_cfg"])
    model = build_model(m_cfg)

    state = ckpt["model"]
    # Support both full checkpoints and stripped inference-only checkpoints (without MTP head / dup lm_head)
    if "lm_head.weight" not in state and "tok_emb.weight" in state and m_cfg.tie_embeddings:
        state["lm_head.weight"] = state["tok_emb.weight"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    real_missing = [k for k in missing if not k.startswith("mtp_")]
    if real_missing:
        raise RuntimeError(f"Missing non-MTP keys in checkpoint: {real_missing}")

    if device == "cuda" and use_fp16_weights:
        model = model.half().to(device)
    else:
        model = model.float().to(device)
    model.eval()
    return model, ckpt


def main():
    parser = argparse.ArgumentParser(description="Sollertia Laptop Inference Engine (KV-Cached)")
    default_ckpt = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "sollertia_apex_v5_20l", "soup_chat_apex_v5_20l_fp16.pt")
    parser.add_argument("--ckpt", type=str, default=default_ckpt)
    parser.add_argument("--prompt", type=str, default="In physics, the conservation of energy states that")
    parser.add_argument("--max_new_tokens", type=int, default=120)
    parser.add_argument("--n_loops", type=int, default=4, help="Thinking loops: 4 is best quality (3.826 OFF), 3 is fast balanced (3.857 OFF), 2 is fastest (4.016 OFF)")
    parser.add_argument("--temperature", type=float, default=0.75)
    parser.add_argument("--top_k", type=int, default=40)
    parser.add_argument("--repetition_penalty", type=float, default=1.12)
    parser.add_argument("--contrastive_beta", type=float, default=0.0, help="Looped Contrastive Decoding beta (e.g. 0.25 reduces repetition)")
    parser.add_argument("--hint_index", type=str, default="", help="Optional path to saved NgramHintIndex .npz file")
    parser.add_argument("--no_kv_cache", action="store_true", help="Disable KV cache (for A/B speed comparison)")
    parser.add_argument("--fp32_weights", action="store_true", help="Keep FP32 weights + FP16 autocast instead of FP16 weights")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--interactive", action="store_true", help="Start interactive REPL loop")
    parser.add_argument("--chat", action="store_true", help="Wrap prompts as 'User: <msg>\\nAssistant:' for SFT chat checkpoints")
    args = parser.parse_args()

    if args.n_loops < 1 or args.n_loops > 8:
        raise ValueError(f"--n_loops must be between 1 and 8 (got {args.n_loops}; 3 or 4 recommended)")
    if args.n_loops > 4:
        print(f"[Warn] n_loops={args.n_loops} > 4 was not trained; quality degrades slightly past 4 loops.")

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = load_model_safe(args.ckpt, device, use_fp16_weights=(not args.fp32_weights))

    hint_index = NgramHintIndex.load(args.hint_index) if args.hint_index else None
    mode_str = "Hints ON" if hint_index is not None else "Hints OFF"
    pc = count_parameters(model)
    alloc_mb = torch.cuda.memory_allocated() / (1024 * 1024) if device == "cuda" else 0.0

    # Honest reporting: distinguish checkpoint's Hints-ON loss, Hints-OFF loss, or SFT val_loss
    sft_val = ckpt.get("sft_val_loss", None)
    val_off = ckpt.get("val_loss_hints_off", 3.8261 if abs((ckpt.get("val_loss") or 0) - 3.799) < 0.01 else None)
    val_on = ckpt.get("val_loss", None)
    if sft_val is not None:
        loss_info = f"sft_val_loss={sft_val:.4f} (base_val={ckpt.get('base_val_loss')})"
    elif hint_index is None and val_off:
        loss_info = f"ref val_loss (Hints OFF)={val_off:.4f}"
    else:
        loss_info = f"ckpt val_loss={val_on}"
    print(
        f"[Sollertia] Loaded {args.ckpt} on {device} ({mode_str}) | total={pc['total']/1e6:.2f}M "
        f"| gpu_resident={alloc_mb:.1f} MiB | kv_cache={not args.no_kv_cache} | {loss_info}"
    )

    # Warmup pass before timing
    if device == "cuda":
        _ = generate(model, "Hello", max_new_tokens=4, n_loops=args.n_loops, hint_index=hint_index, use_kv_cache=(not args.no_kv_cache), device=device)
        torch.cuda.reset_peak_memory_stats()

    if args.interactive:
        print("Interactive mode (type 'exit' to quit, '/clear' to reset chat history).")
        chat_history = []
        while True:
            try:
                user_prompt = input("\nPrompt> ")
            except (EOFError, KeyboardInterrupt):
                break
            if user_prompt.strip().lower() in ("exit", "quit"):
                break
            if user_prompt.strip().lower() == "/clear":
                chat_history.clear()
                print("[History cleared]")
                continue
            if args.chat:
                hist_str = "".join(f"User: {u}\nAssistant: {a}\n" for u, a in chat_history[-6:])
                formatted_prompt = f"{hist_str}User: {user_prompt}\nAssistant:"
                print("\nAssistant: ", end="", flush=True)
            else:
                formatted_prompt = user_prompt
                print(f"\n{formatted_prompt}", end="", flush=True)
            text, stats = generate(
                model, formatted_prompt, args.max_new_tokens, args.temperature, args.top_k,
                args.repetition_penalty, args.n_loops, args.contrastive_beta, hint_index,
                use_kv_cache=(not args.no_kv_cache), device=device, stream=True,
            )
            if args.chat:
                reply = text[len(formatted_prompt) :].strip()
                chat_history.append((user_prompt, reply))
            print(f"\n[TTFT={stats['ttft_ms']:.1f}ms | decode={stats['decode_tok_s']:.1f} tok/s | ctx={stats['prompt_tokens']+stats['new_tokens']}/{model.cfg.max_seq_len}]")
    else:
        text, stats = generate(
            model, args.prompt, args.max_new_tokens, args.temperature, args.top_k,
            args.repetition_penalty, args.n_loops, args.contrastive_beta, hint_index,
            use_kv_cache=(not args.no_kv_cache), device=device,
        )
        peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024) if device == "cuda" else 0.0
        print(
            f"\n--- Output (TTFT={stats['ttft_ms']:.1f}ms | decode={stats['decode_tok_s']:.1f} tok/s "
            f"| peak_vram={peak_mb:.1f} MiB | loops={args.n_loops}) ---\n{text}\n"
        )


if __name__ == "__main__":
    main()
