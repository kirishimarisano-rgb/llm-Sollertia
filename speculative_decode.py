"""
Innovation #1: Zero-Param Layer-6 Self-Speculative Decoding (Lossless!) for Project Sollertia.
Uses Layers 1..K (default K=6 of 12) of SollertiaV0 as a built-in 2x-speed Draft Model
to speculate `gamma` tokens, then verifies all `gamma` tokens in ONE parallel 12-layer pass
with exact Leviathan et al. (2023) rejection sampling (100% mathematically lossless!).

Also includes Innovation #2: Entropy-Gated Hint Logit Boosting — adaptively boosts
high-confidence CPU-RAM PR #380 N-gram hits ONLY when model entropy is high!
"""

import time
from typing import Optional

import torch
import torch.nn.functional as F

from hint_corpus import NgramHintIndex
from infer_laptop import GPT2_EOT_ID, GPT2_REAL_VOCAB, _query_hint_for_seq, _sync


def _apply_filters(logits_1d: torch.Tensor, generated_ids: list[int], temperature: float, top_k: int, repetition_penalty: float) -> torch.Tensor:
    scores = logits_1d.float().clone()
    if scores.numel() > GPT2_REAL_VOCAB:
        scores[GPT2_REAL_VOCAB:] = -float("inf")
    if repetition_penalty != 1.0 and generated_ids:
        for tid in set(generated_ids[-128:]):
            if tid < GPT2_REAL_VOCAB:
                scores[tid] = scores[tid] / repetition_penalty if scores[tid] > 0 else scores[tid] * repetition_penalty
    if temperature <= 0.0:
        return scores
    scores = scores / temperature
    if top_k > 0:
        k = min(top_k, GPT2_REAL_VOCAB)
        v, _ = torch.topk(scores, k)
        scores[scores < v[-1]] = -float("inf")
    return scores


def _entropy_boost_hint(scores: torch.Tensor, seq: list[int], hint_index: Optional[NgramHintIndex], boost_alpha: float = 0.0) -> torch.Tensor:
    """Innovation #2: Boosts strong 3/4-gram CPU-RAM hint ONLY when model uncertainty (entropy) is high."""
    if hint_index is None or boost_alpha <= 0.0 or len(seq) < 3:
        return scores
    ht = _query_hint_for_seq(seq, hint_index, "cpu", last_only=True)
    hid = int(ht[0][0, 0].item())
    hlen = float(ht[1][0, 0].item())  # normalized order/4 (0.75 = 3-gram, 1.0 = 4-gram)
    hcnt = float(ht[2][0, 0].item())  # log1p(count) / 10
    if hlen < 0.70 or hid >= GPT2_REAL_VOCAB:
        return scores
    probs = F.softmax(scores, dim=-1)
    entropy = -(probs * torch.log(probs.clamp(min=1e-9))).sum().item()
    if entropy > 1.5:  # Only intervene when model is genuinely uncertain!
        scores = scores.clone()
        scores[hid] = scores[hid] + boost_alpha * min(entropy / 4.0, 1.5) * hlen * min(hcnt * 3.0, 1.5)
    return scores


def _trim_kv_cache(kv_cache: dict, keep_len: int):
    for k, v in list(kv_cache.items()):
        if k == "_pos":
            kv_cache[k] = keep_len
        elif isinstance(v, tuple) and len(v) == 2:
            kv_cache[k] = (v[0][:, :, :keep_len, :], v[1][:, :, :keep_len, :])


@torch.no_grad()
def generate_speculative(
    model,
    prompt: str,
    max_new_tokens: int = 128,
    gamma: int = 4,
    draft_layers: int = 6,
    temperature: float = 0.0,
    top_k: int = 40,
    repetition_penalty: float = 1.0,
    hint_index: Optional[NgramHintIndex] = None,
    entropy_hint_boost: float = 0.0,
    device: str = "cuda",
    stop_on_eot: bool = True,
) -> tuple[str, dict]:
    import tiktoken

    assert model.cfg.arch == "v0", "Layer-Skip Self-Speculative Decoding targets SollertiaV0 (Dense ResFormer)"
    enc = tiktoken.get_encoding("gpt2")
    prompt_ids = enc.encode_ordinary(prompt) or [GPT2_EOT_ID]
    max_ctx = model.cfg.max_seq_len
    if len(prompt_ids) > max_ctx - 1:
        prompt_ids = prompt_ids[-(max_ctx - 1) :]

    amp_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.float16) if device == "cuda" else torch.no_grad()
    kv_cache = {}

    _sync(device)
    t0 = time.perf_counter()

    # 1. Full 12-layer Prefill
    x_pre = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    ht_pre = _query_hint_for_seq(prompt_ids, hint_index, device, last_only=False)
    with amp_ctx:
        out = model(x_pre, hint_tuple=ht_pre, kv_cache=kv_cache, last_only=True, return_diagnostics=False)
    _sync(device)
    ttft_ms = (time.perf_counter() - t0) * 1000.0

    all_ids = list(prompt_ids)
    s0 = _entropy_boost_hint(_apply_filters(out["logits"][0, -1], all_ids, temperature, top_k, repetition_penalty), all_ids, hint_index, entropy_hint_boost)
    first_tok = int(torch.argmax(s0).item()) if temperature <= 0.0 else int(torch.multinomial(F.softmax(s0, dim=-1), 1).item())
    if stop_on_eot and first_tok == GPT2_EOT_ID:
        return enc.decode(all_ids), {"ttft_ms": ttft_ms, "decode_tok_s": 0.0, "new_tokens": 0, "accept_rate": 0.0, "tok_per_verify": 0.0}

    all_ids.append(first_tok)
    new_tokens = 1
    total_drafted = 0
    total_accepted = 0
    verify_calls = 0

    t_dec0 = time.perf_counter()

    while new_tokens < max_new_tokens and len(all_ids) < max_ctx - 1:
        cur_gamma = min(gamma, max_new_tokens - new_tokens, max_ctx - 1 - len(all_ids))
        if cur_gamma <= 0:
            break

        # 2. Shallow Draft Phase (Layers 1..draft_layers ONLY!)
        base_pos = int(kv_cache["_pos"])  # == len(all_ids) - 1 (last token not yet in KV cache)
        draft_kv = {("_pos"): base_pos}
        for i in range(draft_layers):
            draft_kv[("v0", i)] = kv_cache[("v0", i)]

        draft_toks = []
        draft_probs = []
        draft_seq = list(all_ids)
        cur_tok = all_ids[-1]

        for _ in range(cur_gamma):
            x_d = torch.tensor([[cur_tok]], dtype=torch.long, device=device)
            ht_d = _query_hint_for_seq(draft_seq, hint_index, device, last_only=True)
            with amp_ctx:
                d_out = model(x_d, hint_tuple=ht_d, kv_cache=draft_kv, last_only=True, exit_layer=draft_layers)
            draft_kv["_pos"] += 1
            ds = _apply_filters(d_out["logits"][0, -1], draft_seq, temperature, top_k, repetition_penalty)
            if temperature <= 0.0:
                dtok = int(torch.argmax(ds).item())
                dp = None
            else:
                dp = F.softmax(ds, dim=-1)
                dtok = int(torch.multinomial(dp, 1).item())
            draft_toks.append(dtok)
            draft_probs.append(dp)
            draft_seq.append(dtok)
            cur_tok = dtok

        total_drafted += len(draft_toks)

        # 3. Single Parallel 12-Layer Verification Pass on [last_accepted, d_1, ..., d_gamma]!
        verify_input = [all_ids[-1]] + draft_toks
        verify_full_seq = all_ids + draft_toks
        x_v = torch.tensor([verify_input], dtype=torch.long, device=device)
        ht_v = None
        if hint_index is not None:
            ht_all = _query_hint_for_seq(verify_full_seq, hint_index, device, last_only=False)
            ht_v = tuple(t[:, -len(verify_input) :] for t in ht_all)
        with amp_ctx:
            v_out = model(x_v, hint_tuple=ht_v, kv_cache=kv_cache, last_only=False)
        verify_calls += 1
        v_logits = v_out["logits"][0]  # (cur_gamma + 1, V)

        # 4. Exact Lossless Acceptance / Rejection Sampling
        n_acc = 0
        next_bonus = None
        stopped = False
        for i in range(len(draft_toks)):
            ctx_prefix = all_ids  # tokens up to position i
            ts = _entropy_boost_hint(_apply_filters(v_logits[i], ctx_prefix, temperature, top_k, repetition_penalty), ctx_prefix, hint_index, entropy_hint_boost)
            if temperature <= 0.0:
                target_tok = int(torch.argmax(ts).item())
                if target_tok == draft_toks[i]:
                    n_acc += 1
                    total_accepted += 1
                    if stop_on_eot and target_tok == GPT2_EOT_ID:
                        stopped = True
                        break
                    all_ids.append(target_tok)
                    new_tokens += 1
                else:
                    next_bonus = target_tok
                    break
            else:
                tp = F.softmax(ts, dim=-1)
                dp = draft_probs[i]
                dtok = draft_toks[i]
                ratio = (tp[dtok] / dp[dtok].clamp(min=1e-9)).clamp(max=1.0).item()
                if torch.rand(1).item() < ratio:
                    n_acc += 1
                    total_accepted += 1
                    if stop_on_eot and dtok == GPT2_EOT_ID:
                        stopped = True
                        break
                    all_ids.append(dtok)
                    new_tokens += 1
                else:
                    resid = (tp - dp).clamp(min=0.0)
                    resid_sum = resid.sum()
                    if resid_sum > 1e-8:
                        next_bonus = int(torch.multinomial(resid / resid_sum, 1).item())
                    else:
                        next_bonus = int(torch.multinomial(tp, 1).item())
                    break

        if stopped:
            _trim_kv_cache(kv_cache, base_pos + 1 + n_acc)
            break

        # If ALL gamma draft tokens were accepted, sample bonus token from v_logits[cur_gamma]!
        if next_bonus is None and new_tokens < max_new_tokens and len(all_ids) < max_ctx:
            ts_bonus = _entropy_boost_hint(_apply_filters(v_logits[len(draft_toks)], all_ids, temperature, top_k, repetition_penalty), all_ids, hint_index, entropy_hint_boost)
            next_bonus = int(torch.argmax(ts_bonus).item()) if temperature <= 0.0 else int(torch.multinomial(F.softmax(ts_bonus, dim=-1), 1).item())

        # Trim KV cache to exact accepted length (keeping the token just before next_bonus!)
        # After verify, kv_cache has base_pos + 1 + cur_gamma entries; we keep base_pos + 1 + n_acc.
        _trim_kv_cache(kv_cache, base_pos + 1 + n_acc)

        if next_bonus is not None:
            if stop_on_eot and next_bonus == GPT2_EOT_ID:
                break
            all_ids.append(next_bonus)
            new_tokens += 1

    _sync(device)
    dt = max(time.perf_counter() - t_dec0, 1e-6)
    return enc.decode(all_ids), {
        "ttft_ms": ttft_ms,
        "decode_tok_s": max(0, new_tokens - 1) / dt,
        "new_tokens": new_tokens,
        "accept_rate": round(total_accepted / max(1, total_drafted) * 100.0, 1),
        "tok_per_verify": round(new_tokens / max(1, verify_calls), 2),
    }
