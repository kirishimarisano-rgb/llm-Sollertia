"""Configuration definitions for Project Sollertia Phase 0 experiments."""

from dataclasses import dataclass, asdict
from typing import Optional


@dataclass
class ModelConfig:
    arch: str = "v0"  # "v0" (Llama baseline), "v1" (Recursive Latent-Depth)
    vocab_size: int = 50304  # GPT-2 50257 padded to multiple of 64
    d_model: int = 512
    n_heads: int = 8
    n_kv_heads: int = 4  # GQA 2:1
    d_ff: int = 1344  # ~8/3 * d_model, multiple of 64
    max_seq_len: int = 1024
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    tie_embeddings: bool = True
    qk_norm: bool = True

    # v0 specific
    n_layers: int = 12

    # v1 (Recursive Latent-Depth) specific
    n_prelude: int = 2
    n_core: int = 4
    n_coda: int = 2
    n_loops: int = 4  # Effective depth = n_prelude + n_core * n_loops + n_coda (2 + 16 + 2 = 20)
    sandwich_norm: bool = True
    use_anchor_injection: bool = True
    use_step_modulation: bool = True
    aux_loop_loss_weight: float = 0.15  # Deep supervision on intermediate loop (enables early exit)
    mtp_steps: int = 0  # Multi-Token Prediction extra future tokens (0 = off, 1 = predict t+1 and t+2)
    mtp_loss_weight: float = 0.2
    continuous_step_mod: bool = False  # Smooth normalized trajectory modulation for test-time loop scaling

    # v2 (Dual-Brain: CPU-RAM Ultra-Sparse Memory Banks)
    use_engram: bool = False
    engram_table_size: int = 131072  # Sparse N-gram hash table slots (scales to millions in 32GB RAM)
    engram_dim: int = 128  # Per-slot dim (131072 * 128 = 16.8M sparse params per table)
    use_pkm: bool = False
    pkm_n_keys: int = 256  # Product-Key grid: 256 x 256 = 65,536 semantic memory slots
    pkm_key_dim: int = 128
    pkm_val_dim: int = 256  # 65536 * 256 = 16.8M sparse semantic memory params
    pkm_heads: int = 2
    pkm_topk: int = 16  # Only 16/65536 slots fetched per head (<0.025% active!)

    # v3 (Constant-Memory Hybrid: Chunkwise Gated Linear Attention + Local GQA)
    use_gla_hybrid: bool = False  # 3/4 core blocks use O(1)-memory Chunkwise GLA, 1/4 uses GQA
    gla_chunk_size: int = 64

    # v4 (Apex Core: Factorized Emb + ResFormer V_0 + PEER Micro-Experts + Truncated BPTT)
    emb_factor_dim: int = 0  # 0 = standard emb; >0 (e.g. 128) = low-rank factorized embedding
    use_value_residual: bool = False  # ResFormer: blend V_0 into every subsequent attention layer
    use_peer: bool = False  # PEER: 65,536 single-neuron non-linear FFN micro-experts in RAM
    peer_dim: int = 128  # Bottleneck dim per PEER expert (u_i, v_i in R^128)
    truncated_bptt_loops: int = 0  # 0 = full BPTT; k > 0 = no_grad on first (loops - k) loops

    # v5 (PR #380 Zero-Param CPU-RAM N-gram Hinted LM)
    use_ngram_hint: bool = False
    hint_table_bits: int = 21  # 2^21 = 2.1M slots per order (~75MB RAM, zero GPU params!)
    hint_dropout: float = 0.35  # Drop 35% of hints during training so core never gets lazy
    mid_layer_aux_weight: float = 0.0  # Zero-param Layer-6 Early-Exit alignment for 2x Self-Speculative Drafting!

    # v6 (Offline Top-K Teacher Distillation + Rho-1 Selective Excess-Loss)
    teacher_dir: str = ""  # Non-empty enables offline Top-K KL + Rho-1 selective weighting
    distill_alpha: float = 0.5  # Weight on Top-K KL divergence (1 - alpha on hard CE)
    distill_temp: float = 1.5  # Softmax temperature for teacher/student KL
    rho1_keep_ratio: float = 0.65  # Keep top 65% tokens by excess loss (student_ce - teacher_ce)

    def to_dict(self):
        return asdict(self)


@dataclass
class TrainConfig:
    run_name: str = "sollertia_v0_baseline"
    data_dir: str = "/content/sollertia_data"
    out_dir: str = "/content/sollertia_runs"
    seed: int = 42

    # Training budget (fixed token budget for fair architecture comparison)
    total_tokens: int = 200_000_000  # 200M tokens (~10-15 min on L4 for 50-60M models)
    seq_len: int = 1024
    micro_batch_size: int = 16
    grad_accum_steps: int = 4  # Effective batch = 16 * 4 * 1024 = 65,536 tokens/step (~3051 steps)

    # Optimizer
    optimizer: str = "adamw"  # "adamw" or "muon"
    lr: float = 6e-4
    muon_lr: float = 0.02
    sparse_lr: float = 6e-4  # Higher LR (e.g. 5e-3) for ultra-sparse RAM tables (Engram / PEER)
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    warmup_ratio: float = 0.05

    # System & Logging
    use_compile: bool = True
    dtype: str = "bfloat16"  # "bfloat16" on L4/A100, "float16" on T4/T1000
    log_interval: int = 25
    eval_interval: int = 200
    eval_batches: int = 40
    save_checkpoint: bool = True

    # v5 (PR #380 Zero-Param CPU-RAM N-gram Hinted LM)
    use_ngram_hint: bool = False
    hint_table_bits: int = 21  # 2^21 = 2.1M slots per order (~75MB RAM, zero GPU params!)
    hint_dropout: float = 0.35  # Drop 35% of hints during training so core never gets lazy
    mid_layer_aux_weight: float = 0.0  # Zero-param Layer-6 Early-Exit alignment for 2x Self-Speculative Drafting!

    # v6 (Offline Top-K Teacher Distillation + Rho-1 Selective Excess-Loss)
    teacher_dir: str = ""  # Non-empty enables offline Top-K KL + Rho-1 selective weighting
    distill_alpha: float = 0.5  # Weight on Top-K KL divergence (1 - alpha on hard CE)
    distill_temp: float = 1.5  # Softmax temperature for teacher/student KL
    rho1_keep_ratio: float = 0.65  # Keep top 65% tokens by excess loss (student_ce - teacher_ce)

    def to_dict(self):
        return asdict(self)


def get_preset(name: str) -> tuple[ModelConfig, TrainConfig]:
    """Return predefined Phase 0 experiment configurations."""
    if name == "v0_baseline":
        m = ModelConfig(
            arch="v0",
            d_model=512,
            n_layers=12,
            n_heads=8,
            n_kv_heads=4,
            d_ff=1344,
            qk_norm=True,
        )
        t = TrainConfig(run_name="sollertia_v0_baseline", optimizer="adamw", lr=6e-4)
        return m, t

    if name == "v0_muon_mtp":
        # Critical scientific control: Standard 12-layer Dense Transformer + Muon + MTP + ResFormer V_0
        # Tests whether Dense beats Recursive at EQUAL WALL-CLOCK TIME & EQUAL TOKENS!
        m = ModelConfig(
            arch="v0",
            d_model=512,
            n_layers=12,
            n_heads=8,
            n_kv_heads=4,
            d_ff=1344,
            qk_norm=True,
            use_value_residual=True,
            mtp_steps=1,
            mtp_loss_weight=0.2,
        )
        t = TrainConfig(
            run_name="sollertia_v0_muon_mtp",
            optimizer="muon",
            lr=6e-4,
            muon_lr=0.02,
        )
        return m, t

    if name == "v1_recursive_adamw":
        # 8 unique blocks (~22.8M non-emb params vs v0's 34.2M: 33% fewer non-emb params!)
        # Effective depth: 2 + 4*4 + 2 = 20 layers
        m = ModelConfig(
            arch="v1",
            d_model=512,
            n_heads=8,
            n_kv_heads=4,
            d_ff=1344,
            n_prelude=2,
            n_core=4,
            n_coda=2,
            n_loops=4,
            qk_norm=True,
            sandwich_norm=True,
            use_anchor_injection=True,
            use_step_modulation=True,
            aux_loop_loss_weight=0.15,
            mtp_steps=0,
        )
        t = TrainConfig(run_name="sollertia_v1_recursive_adamw", optimizer="adamw", lr=6e-4)
        return m, t

    if name == "v1_recursive_muon_mtp":
        # Same compact v1 architecture, boosted with Muon + MTP + Continuous Step Trajectory
        m = ModelConfig(
            arch="v1",
            d_model=512,
            n_heads=8,
            n_kv_heads=4,
            d_ff=1344,
            n_prelude=2,
            n_core=4,
            n_coda=2,
            n_loops=4,
            qk_norm=True,
            sandwich_norm=False,
            use_anchor_injection=True,
            use_step_modulation=True,
            continuous_step_mod=True,
            aux_loop_loss_weight=0.15,
            mtp_steps=1,
            mtp_loss_weight=0.2,
        )
        t = TrainConfig(
            run_name="sollertia_v1_5_muon_mtp",
            optimizer="muon",
            lr=6e-4,
            muon_lr=0.02,
        )
        return m, t

    if name == "v2_dual_brain":
        # Dual-Brain Architecture for Quadro T1000 (4GB VRAM) + i7-9850H (32GB RAM):
        # Tiny ~24M GPU Recursive Reasoning Core + ~50M Ultra-Sparse RAM Memory (Engram + PKM)
        m = ModelConfig(
            arch="v1",
            d_model=512,
            n_heads=8,
            n_kv_heads=4,
            d_ff=1344,
            n_prelude=2,
            n_core=4,
            n_coda=2,
            n_loops=4,
            qk_norm=True,
            sandwich_norm=False,
            use_anchor_injection=True,
            use_step_modulation=True,
            continuous_step_mod=True,
            aux_loop_loss_weight=0.15,
            mtp_steps=1,
            mtp_loss_weight=0.2,
            use_engram=True,
            engram_table_size=131072,
            engram_dim=128,
            use_pkm=True,
            pkm_n_keys=256,
            pkm_key_dim=128,
            pkm_val_dim=256,
            pkm_heads=2,
            pkm_topk=16,
        )
        t = TrainConfig(
            run_name="sollertia_v2_dual_brain",
            optimizer="muon",
            lr=6e-4,
            muon_lr=0.02,
        )
        return m, t

    if name == "v3_constant_mem_dual_brain":
        # Sollertia-v3: Dual-Brain + O(1) Constant-Memory Hybrid (3 GLA + 1 GQA in Core)
        m = ModelConfig(
            arch="v1",
            d_model=512,
            n_heads=8,
            n_kv_heads=4,
            d_ff=1344,
            n_prelude=2,
            n_core=4,
            n_coda=2,
            n_loops=4,
            qk_norm=True,
            sandwich_norm=False,
            use_anchor_injection=True,
            use_step_modulation=True,
            continuous_step_mod=True,
            aux_loop_loss_weight=0.15,
            mtp_steps=1,
            mtp_loss_weight=0.2,
            use_engram=True,
            engram_table_size=131072,
            engram_dim=128,
            use_pkm=True,
            pkm_n_keys=256,
            pkm_key_dim=128,
            pkm_val_dim=256,
            pkm_heads=2,
            pkm_topk=16,
            use_gla_hybrid=True,
            gla_chunk_size=64,
        )
        t = TrainConfig(
            run_name="sollertia_v3_constant_mem",
            optimizer="muon",
            lr=6e-4,
            muon_lr=0.02,
        )
        return m, t

    if name == "v4_apex_core":
        # Sollertia-v4: Factorized Emb (saves 19M VRAM -> reinvested into wider d=640 core!)
        # + ResFormer Value Residual + PEER Single-Neuron Micro-Experts + Engram @ 8x Sparse LR
        # + Truncated BPTT (fast + low VRAM) + Muon + MTP + Continuous Step Trajectory
        m = ModelConfig(
            arch="v1",
            d_model=640,
            n_heads=10,
            n_kv_heads=5,
            d_ff=1728,
            n_prelude=2,
            n_core=4,
            n_coda=2,
            n_loops=4,
            qk_norm=True,
            sandwich_norm=False,
            use_anchor_injection=True,
            use_step_modulation=True,
            continuous_step_mod=True,
            aux_loop_loss_weight=0.0,  # Disabled when truncated_bptt_loops=2
            mtp_steps=1,
            mtp_loss_weight=0.2,
            emb_factor_dim=128,
            use_value_residual=True,
            use_engram=True,
            engram_table_size=131072,
            engram_dim=128,
            use_pkm=False,
            use_peer=True,
            pkm_n_keys=256,
            pkm_key_dim=128,
            peer_dim=128,
            pkm_heads=2,
            pkm_topk=16,
            truncated_bptt_loops=2,
        )
        t = TrainConfig(
            run_name="sollertia_v4_apex_core",
            optimizer="muon",
            lr=6e-4,
            muon_lr=0.02,
            sparse_lr=5e-3,  # 8.3x higher LR for sparse RAM memory tables!
        )
        return m, t

    if name == "v5_ngram_hint_apex":
        # Sollertia-v5: Best core (v1.5 + ResFormer V_0 + PEER @ 8x LR) + PR #380 Zero-Param CPU-RAM N-gram Hint!
        # Keeps full rank-512 wte (zero Softmax bottleneck, and wte is borrowed by N-gram hints for free!)
        m = ModelConfig(
            arch="v1",
            d_model=512,
            n_heads=8,
            n_kv_heads=4,
            d_ff=1344,
            n_prelude=2,
            n_core=4,
            n_coda=2,
            n_loops=4,
            qk_norm=True,
            sandwich_norm=False,
            use_anchor_injection=True,
            use_step_modulation=True,
            continuous_step_mod=True,
            aux_loop_loss_weight=0.15,
            mtp_steps=1,
            mtp_loss_weight=0.2,
            emb_factor_dim=0,  # Full 512-dim wte: zero Softmax bottleneck + rich borrowed hint vectors!
            use_value_residual=True,
            use_engram=False,
            use_pkm=False,
            use_peer=True,
            pkm_n_keys=256,
            pkm_key_dim=128,
            peer_dim=128,
            pkm_heads=2,
            pkm_topk=16,
            truncated_bptt_loops=0,
            use_ngram_hint=True,
            hint_table_bits=21,
            hint_dropout=0.35,
        )
        t = TrainConfig(
            run_name="sollertia_v5_ngram_hint",
            optimizer="muon",
            lr=6e-4,
            muon_lr=0.02,
            sparse_lr=5e-3,
        )
        return m, t

    if name == "v6_distill_rho1_apex":
        # Sollertia-v6: Champion v5 architecture (Recursive Core + ResFormer V_0 + PEER + PR #380 N-gram Hints)
        # supercharged with Offline Top-16 GPT-2-Large Distillation + Rho-1 Selective Excess-Loss!
        m, t = get_preset("v5_ngram_hint_apex")
        t.run_name = "sollertia_v6_distill_rho1"
        t.teacher_dir = "/content/sollertia_teacher"
        t.distill_alpha = 0.5
        t.distill_temp = 1.5
        t.rho1_keep_ratio = 0.65
        return m, t

    if name == "sollertia_apex":
        # Sollertia-Apex: Final Overnight Base Model Champion!
        # Combines every proven winner:
        #   - Compact ~25.1M GPU inference core (2+4x4+2=20 effective layers, 102MB FP16 on Quadro T1000!)
        #   - Pre-Norm + QK-Norm + LayerScale + Residual Anchor + Continuous Step Trajectory
        #   - ResFormer V_0 Value Residual
        #   - PEER Single-Neuron Micro-Experts in RAM (16.78M @ 3e-3 LR)
        #   - PR #380 Zero-Param 150M-token CPU-RAM N-gram Hint Corpus (table_bits=22 = 4.2M slots/order!)
        #   - Muon Optimizer + MTP + Intermediate Loop Deep Supervision (early exit)
        #   - 150M unique FineWeb-Edu tokens (3x Phase 0, zero epoch repetition!)
        m = ModelConfig(
            arch="v1",
            d_model=512,
            n_heads=8,
            n_kv_heads=4,
            d_ff=1344,
            n_prelude=2,
            n_core=4,
            n_coda=2,
            n_loops=4,
            qk_norm=True,
            sandwich_norm=False,
            use_anchor_injection=True,
            use_step_modulation=True,
            continuous_step_mod=True,
            aux_loop_loss_weight=0.15,
            mtp_steps=1,
            mtp_loss_weight=0.2,
            emb_factor_dim=0,
            use_value_residual=True,
            use_engram=False,
            use_pkm=False,
            use_peer=True,
            pkm_n_keys=256,
            pkm_key_dim=128,
            peer_dim=128,
            pkm_heads=2,
            pkm_topk=16,
            truncated_bptt_loops=0,
            use_ngram_hint=True,
            hint_table_bits=22,
            hint_dropout=0.35,
        )
        t = TrainConfig(
            run_name="sollertia_apex_150m",
            total_tokens=150_000_000,
            optimizer="muon",
            lr=6e-4,
            muon_lr=0.02,
            sparse_lr=3e-3,
            eval_interval=200,
        )
        return m, t

    if name == "sollertia_apex_v2":
        # Sollertia-Apex-v2: Equal-Time & Laptop-Latency Champion!
        # 12-layer Dense (d=640, GQA 10:5, SwiGLU 1728) + ResFormer V_0 + Muon + MTP
        # + Fixed-Count PR #380 210M-token CPU-RAM N-gram Hint Corpus (exported as .npz!)
        # ~87.3M inference params (~175 MB FP16 on Quadro T1000 4GB VRAM), 1.5x faster than recursive!
        m = ModelConfig(
            arch="v0",
            d_model=640,
            n_layers=12,
            n_heads=10,
            n_kv_heads=5,
            d_ff=1728,
            qk_norm=True,
            use_value_residual=True,
            mtp_steps=1,
            mtp_loss_weight=0.2,
            use_ngram_hint=True,
            hint_table_bits=22,
            hint_dropout=0.35,
        )
        t = TrainConfig(
            run_name="sollertia_apex_v2_210m",
            total_tokens=210_000_000,
            optimizer="muon",
            lr=6e-4,
            muon_lr=0.02,
            eval_interval=250,
        )
        return m, t

    if name == "sollertia_apex_v5_20l":
        # Sollertia-Apex-v5: LLaMA-Pro Depth Up-Scaled 20-Layer Champion (134M total / 102M core)
        # Breaks through the 61M-core capacity wall while staying ~256 MB FP16 (<7% of 4GB T1000 VRAM)!
        m = ModelConfig(
            arch="v0",
            d_model=640,
            n_layers=20,
            n_heads=10,
            n_kv_heads=5,
            d_ff=1728,
            qk_norm=True,
            use_value_residual=True,
            mtp_steps=1,
            mtp_loss_weight=0.2,
            use_ngram_hint=True,
            hint_table_bits=22,
            hint_dropout=0.35,
            mid_layer_aux_weight=0.05,
        )
        t = TrainConfig(
            run_name="sollertia_apex_v5_20l",
            total_tokens=200_000_000,
            micro_batch_size=8,
            grad_accum_steps=8,
            optimizer="muon",
            lr=6e-4,
            muon_lr=0.02,
            eval_interval=300,
        )
        return m, t

    raise ValueError(f"Unknown preset: {name}")
