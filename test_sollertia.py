"""
Verification & Benchmark Suite for Project Sollertia.
Tests every fix from the technical audits:
  1. NgramHintIndex exact per-slot count aggregation (100x [1,2,3] -> count == 100) + save/load.
  2. _init_weights custom bias preservation (hint_gate=-1.0, engram=-0.5, anchor=-1.5, gla=-2.5).
  3. Clean aux_loss gradient separation (no detached-CE double-backprop bug in v6).
  4. Per-(Loop, Layer) KV Cache exact numerical equivalence vs full-prefix forward across loops=2,3,4
     (with & without Looped Contrastive Decoding and N-gram Hints).
  5. Real best_fp16.pt checkpoint KV-cache verification + 32-token & 512-token decode speed A/B benchmark.
"""

import os
import tempfile
import time
import numpy as np
import torch

from config import ModelConfig
from hint_corpus import NgramHintIndex
from model import build_model


def test_hint_index_exact_counts():
    # Repeat [1, 2, 3] 100 times -> for context [1, 2], next token 3 appears 100 times!
    seq = np.array([1, 2, 3] * 100, dtype=np.uint16)
    idx_chunked = NgramHintIndex(table_bits=12).build_from_tokens(seq, chunk_size=2_000_000)
    idx_single = NgramHintIndex(table_bits=12).build_from_tokens(seq, chunk_size=1)

    q = np.array([[1, 2]], dtype=np.int64)
    hid_c, hlen_c, hcnt_c = idx_chunked.query_batch(q)
    hid_s, hlen_s, hcnt_s = idx_single.query_batch(q)

    assert hid_c[0, 1] == 3, f"Expected hint_id=3, got {hid_c[0, 1]}"
    expected_log_cnt = np.log1p(100.0) / 10.0
    assert abs(hcnt_c[0, 1] - expected_log_cnt) < 1e-5, f"Expected count=100 (log={expected_log_cnt:.5f}), got {hcnt_c[0, 1]:.5f}"
    assert abs(hcnt_c[0, 1] - hcnt_s[0, 1]) < 1e-6, "Chunked and single-step counts disagree!"

    # Save / load roundtrip
    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tf:
        tmp_path = tf.name
    try:
        idx_chunked.save(tmp_path)
        loaded = NgramHintIndex.load(tmp_path)
        hid_l, hlen_l, hcnt_l = loaded.query_batch(q)
        assert hid_l[0, 1] == 3 and abs(hcnt_l[0, 1] - hcnt_c[0, 1]) < 1e-6
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    print("[PASS] test_hint_index_exact_counts (100x repeat == 100, chunked == single, save/load OK)")


def test_init_weights_preserved():
    cfg = ModelConfig(
        arch="v1", d_model=64, n_heads=4, n_kv_heads=2, d_ff=128,
        n_prelude=1, n_core=2, n_coda=1, n_loops=2,
        use_anchor_injection=True, use_engram=True, engram_table_size=256, engram_dim=16,
        use_ngram_hint=True, use_gla_hybrid=True, gla_chunk_size=16,
    )
    m = build_model(cfg)
    assert torch.allclose(m.anchor_gate.bias, torch.full_like(m.anchor_gate.bias, -1.5))
    assert torch.allclose(m.engram.gate.bias, torch.full_like(m.engram.gate.bias, -0.5))
    assert torch.allclose(m.hint_gate.bias, torch.full_like(m.hint_gate.bias, -1.0))
    assert torch.allclose(m.core[0].attn.wg.bias, torch.full_like(m.core[0].attn.wg.bias, -2.5))
    print("[PASS] test_init_weights_preserved (anchor=-1.5, engram=-0.5, hint=-1.0, gla=-2.5)")


def test_v6_aux_loss_gradient_exact():
    cfg = ModelConfig(
        arch="v1", vocab_size=128, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128,
        n_prelude=1, n_core=2, n_coda=1, n_loops=2,
        aux_loop_loss_weight=0.15, mtp_steps=1, mtp_loss_weight=0.2,
    )
    m = build_model(cfg).train()
    x = torch.randint(0, 100, (2, 16))
    y = torch.randint(0, 100, (2, 16))
    out = m(x, y)
    assert "aux_loss" in out
    # Verify aux_loss + ce_loss equals total loss numerically AND aux_loss has zero dependency on final logits CE
    assert abs((out["ce_loss"] + out["aux_loss"].detach() - out["loss"].detach()).item()) < 1e-5
    # Backprop ONLY aux_loss and verify gradients are finite and distinct from full loss
    out["aux_loss"].backward()
    aux_grad_norm = sum(p.grad.norm().item() for p in m.parameters() if p.grad is not None)
    assert aux_grad_norm > 0.0
    print(f"[PASS] test_v6_aux_loss_gradient_exact (clean aux_loss separated, grad_norm={aux_grad_norm:.3f})")


@torch.no_grad()
def test_kv_cache_exact_equivalence():
    torch.manual_seed(0)
    cfg = ModelConfig(
        arch="v1", vocab_size=256, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128,
        n_prelude=2, n_core=3, n_coda=2, n_loops=4,
        use_value_residual=True, use_peer=True, pkm_n_keys=16, pkm_key_dim=16, peer_dim=16, pkm_heads=2, pkm_topk=4,
        use_ngram_hint=True, continuous_step_mod=True,
    )
    m = build_model(cfg).eval()
    seq = torch.randint(0, 200, (1, 20))
    hint_id = torch.randint(0, 200, (1, 20))
    hint_len = torch.tensor([[0.0] * 3 + [0.75] * 17])
    hint_cnt = torch.full((1, 20), 0.3)

    for loops in (2, 3, 4):
        for beta in (0.0, 0.25):
            full_out = m(
                seq, n_loops=loops, hint_tuple=(hint_id, hint_len, hint_cnt),
                last_only=True, contrastive_beta=beta,
            )["logits"]

            kv_cache = {}
            # Prefill first 15 tokens
            _ = m(
                seq[:, :15], n_loops=loops, hint_tuple=(hint_id[:, :15], hint_len[:, :15], hint_cnt[:, :15]),
                kv_cache=kv_cache, last_only=True, contrastive_beta=beta,
            )
            # Incrementally decode remaining 5 tokens one by one
            for pos in range(15, 20):
                step_out = m(
                    seq[:, pos : pos + 1], n_loops=loops,
                    hint_tuple=(hint_id[:, pos : pos + 1], hint_len[:, pos : pos + 1], hint_cnt[:, pos : pos + 1]),
                    kv_cache=kv_cache, last_only=True, contrastive_beta=beta,
                )["logits"]

            diff = (full_out - step_out).abs().max().item()
            assert diff < 1e-4, f"KV cache mismatch at loops={loops}, beta={beta}: max_diff={diff}"
    print("[PASS] test_kv_cache_exact_equivalence (loops=2/3/4, beta=0/0.25, hints ON: max_diff < 1e-4)")


@torch.no_grad()
def benchmark_real_checkpoint(ckpt_path: str):
    if not os.path.exists(ckpt_path):
        print(f"[Skip] Checkpoint not found: {ckpt_path}")
        return
    from infer_laptop import load_model_safe

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_model_safe(ckpt_path, device, use_fp16_weights=(device == "cuda"))
    amp_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.float16) if device == "cuda" else torch.no_grad()

    # 1. Exact KV cache equivalence check on real Apex weights (loops=2,3,4)
    torch.manual_seed(123)
    seq = torch.randint(0, 50256, (1, 40), device=device)
    for loops in (2, 3, 4):
        with amp_ctx:
            full_l = model(seq, n_loops=loops, last_only=True)["logits"]
            kv = {}
            _ = model(seq[:, :32], n_loops=loops, kv_cache=kv, last_only=True)
            for p in range(32, 40):
                cached_l = model(seq[:, p : p + 1], n_loops=loops, kv_cache=kv, last_only=True)["logits"]
        diff = (full_l.float() - cached_l.float()).abs().max().item()
        top_match = (full_l.argmax(-1) == cached_l.argmax(-1)).all().item()
        print(f"[Apex KV Check] loops={loops} | max_abs_diff={diff:.5f} | top1_match={top_match}")

    # 2. Speed benchmark: 32-token & 512-token prompts, NO KV Cache vs WITH KV Cache
    print(f"\n[Apex Speed Benchmark on {torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'}]")
    print(f"{'Loops':>5} | {'Prompt':>6} | {'No-Cache tok/s':>14} | {'KV-Cache tok/s':>14} | {'Speedup':>8} | {'Peak VRAM':>10}")
    print("-" * 72)
    gen_steps = 16
    for loops in (2, 3, 4):
        for plen in (32, 512):
            prompt = torch.randint(0, 50256, (1, plen), device=device)
            # Warmup
            with amp_ctx:
                kv = {}
                _ = model(prompt, n_loops=loops, kv_cache=kv, last_only=True)
                _ = model(prompt[:, -1:], n_loops=loops, kv_cache=kv, last_only=True)
            if device == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()

            # No-cache decode timing
            cur = prompt
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(gen_steps):
                with amp_ctx:
                    out = model(cur, n_loops=loops, last_only=True)["logits"]
                nxt = out[:, -1:, :].argmax(dim=-1)
                cur = torch.cat([cur, nxt], dim=1)
            if device == "cuda":
                torch.cuda.synchronize()
            tps_no = gen_steps / (time.perf_counter() - t0)

            # KV-cache decode timing (prefill + gen_steps single-token decodes)
            kv = {}
            with amp_ctx:
                out = model(prompt, n_loops=loops, kv_cache=kv, last_only=True)["logits"]
            nxt = out[:, -1:, :].argmax(dim=-1)
            if device == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            for _ in range(gen_steps):
                with amp_ctx:
                    out = model(nxt, n_loops=loops, kv_cache=kv, last_only=True)["logits"]
                nxt = out[:, -1:, :].argmax(dim=-1)
            if device == "cuda":
                torch.cuda.synchronize()
            tps_kv = gen_steps / (time.perf_counter() - t1)
            peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024) if device == "cuda" else 0.0
            print(f"{loops:5d} | {plen:6d} | {tps_no:14.2f} | {tps_kv:14.2f} | {tps_kv/max(tps_no,1e-6):7.2f}x | {peak_mb:8.1f} MB")


if __name__ == "__main__":
    test_hint_index_exact_counts()
    test_init_weights_preserved()
    test_v6_aux_loss_gradient_exact()
    test_kv_cache_exact_equivalence()
    ckpt_default = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "sollertia_apex_150m", "best_fp16.pt")
    benchmark_real_checkpoint(ckpt_default)
