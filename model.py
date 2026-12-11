"""Model architectures for Project Sollertia (v0 Baseline & v1 Recursive Latent-Depth)."""

import math
from typing import Optional, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * norm).type_as(x) * self.weight


def precompute_rope_freqs(head_dim: int, max_seq_len: int, theta: float = 10000.0, device=None):
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(max_seq_len, device=device).float()
    angles = torch.outer(t, freqs)
    cos = torch.cos(angles)
    sin = torch.sin(angles)
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, pos_offset: int = 0) -> torch.Tensor:
    # x: (B, H, T, D)
    T = x.shape[2]
    cos = cos[pos_offset : pos_offset + T].unsqueeze(0).unsqueeze(0).to(x.dtype)
    sin = sin[pos_offset : pos_offset + T].unsqueeze(0).unsqueeze(0).to(x.dtype)
    x1, x2 = x[..., ::2], x[..., 1::2]
    out = torch.stack((-x2 * sin + x1 * cos, x2 * cos + x1 * sin), dim=-1)
    return out.flatten(-2)


class GroupedQueryAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.n_rep = self.n_heads // self.n_kv_heads
        self.qk_norm = cfg.qk_norm

        self.wq = nn.Linear(cfg.d_model, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(self.n_heads * self.head_dim, cfg.d_model, bias=False)

        if self.qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps)

        self.use_value_residual = cfg.use_value_residual
        if self.use_value_residual:
            self.v_res_logit = nn.Parameter(torch.tensor(-1.0))

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: Optional[torch.Tensor] = None,
        kv_cache: Optional[Dict[Any, tuple[torch.Tensor, torch.Tensor]]] = None,
        cache_key: Any = None,
        pos_offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v_raw = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.use_value_residual and v0 is not None:
            lam = torch.sigmoid(self.v_res_logit).to(v_raw.dtype)
            v = (1.0 - lam) * v_raw + lam * v0
        else:
            v = v_raw

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = apply_rope(q, cos, sin, pos_offset=pos_offset)
        k = apply_rope(k, cos, sin, pos_offset=pos_offset)

        past_len = 0
        if kv_cache is not None and cache_key is not None:
            if cache_key in kv_cache:
                k_past, v_past = kv_cache[cache_key]
                past_len = k_past.shape[2]
                k = torch.cat([k_past, k], dim=2)
                v = torch.cat([v_past, v], dim=2)
            kv_cache[cache_key] = (k, v)

        if self.n_rep > 1:
            k_att = k.repeat_interleave(self.n_rep, dim=1)
            v_att = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_att, v_att = k, v

        if past_len == 0:
            y = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=(T > 1))
        elif T == 1:
            # Single-token decode attends to all past_len + 1 cached positions
            y = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=False)
        else:
            # Multi-token chunk append with exact causal mask
            total_k = past_len + T
            q_pos = torch.arange(past_len, total_k, device=x.device).unsqueeze(1)
            k_pos = torch.arange(0, total_k, device=x.device).unsqueeze(0)
            attn_mask = k_pos <= q_pos
            y = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=attn_mask)

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.wo(y), v_raw


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.w1 = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w3 = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w2 = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class ChunkwiseGatedLinearAttention(nn.Module):
    """
    O(1) Constant-Memory Gated Linear Attention (GLA / Mamba-2 style scalar-decay fast weights).
    Uses exact chunkwise parallel training (chunk_size=64) and keeps only a fixed 64 KB
    (H, D, D) recurrent state per layer at inference — zero KV cache growth at 32K–1M context!
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.chunk_size = cfg.gla_chunk_size

        self.wq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wg = nn.Linear(cfg.d_model, self.n_heads, bias=True)  # Per-head data-dependent decay
        self.w_ogate = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        self.q_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps)
        self.out_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps)

        # Initialize decay bias so initial retention is ~0.95 (log_g ~ -0.05)
        nn.init.constant_(self.wg.bias, -2.5)

    def forward(self, x: torch.Tensor, cos: torch.Tensor = None, sin: torch.Tensor = None) -> torch.Tensor:
        B, T, C = x.shape
        H, D = self.n_heads, self.head_dim
        cs = self.chunk_size

        # Pad sequence if not divisible by chunk_size (for arbitrary prompt lengths at inference)
        pad_len = (cs - (T % cs)) % cs
        if pad_len > 0:
            x_in = F.pad(x, (0, 0, 0, pad_len))
        else:
            x_in = x
        T_pad = x_in.shape[1]
        NC = T_pad // cs

        q = self.q_norm(F.silu(self.wq(x_in)).view(B, T_pad, H, D)) * (D ** -0.5)
        k = self.k_norm(F.silu(self.wk(x_in)).view(B, T_pad, H, D))
        v = self.wv(x_in).view(B, T_pad, H, D)
        ogate = F.silu(self.w_ogate(x_in)).view(B, T_pad, H, D)

        # Negative log-decay per head in fp32 for rock-solid numerical stability
        log_g = -F.softplus(self.wg(x_in).float())  # (B, T_pad, H)
        log_g = log_g.clamp(min=-6.0, max=-1e-4)

        # Reshape into chunks: (B, H, NC, cs, D)
        q_c = q.transpose(1, 2).contiguous().view(B, H, NC, cs, D).float()
        k_c = k.transpose(1, 2).contiguous().view(B, H, NC, cs, D).float()
        v_c = v.transpose(1, 2).contiguous().view(B, H, NC, cs, D).float()
        g_c = log_g.transpose(1, 2).contiguous().view(B, H, NC, cs)

        cum_g = torch.cumsum(g_c, dim=-1)  # (B, H, NC, cs)

        # 1. Parallel intra-chunk causal gated attention
        causal = torch.tril(torch.ones(cs, cs, device=x.device, dtype=torch.bool))
        diff = (cum_g.unsqueeze(-1) - cum_g.unsqueeze(-2)).masked_fill(~causal, -1e9)
        decay_intra = torch.exp(diff.clamp(min=-30.0, max=0.0)) * causal
        attn_intra = torch.matmul(q_c, k_c.transpose(-1, -2)) * decay_intra
        o_intra = torch.matmul(attn_intra, v_c)  # (B, H, NC, cs, D)

        # 2. Fast inter-chunk state recurrence (only NC=16 steps for T=1024!)
        S = torch.zeros(B, H, D, D, device=x.device, dtype=torch.float32)
        o_inter_list = []
        chunk_end_g = cum_g[:, :, :, -1:]  # (B, H, NC, 1)
        q_decay = torch.exp(cum_g.clamp(min=-30.0, max=0.0)).unsqueeze(-1)  # (B, H, NC, cs, 1)
        k_decay = torch.exp((chunk_end_g - cum_g).clamp(min=-30.0, max=0.0)).unsqueeze(-1)
        state_decay = torch.exp(chunk_end_g.clamp(min=-30.0, max=0.0)).unsqueeze(-1)  # (B, H, NC, 1, 1)

        for c in range(NC):
            o_inter_c = torch.matmul(q_c[:, :, c] * q_decay[:, :, c], S)  # (B, H, cs, D)
            o_inter_list.append(o_inter_c)
            kv_c = torch.matmul((k_c[:, :, c] * k_decay[:, :, c]).transpose(-1, -2), v_c[:, :, c])
            S = S * state_decay[:, :, c] + kv_c

        o_inter = torch.stack(o_inter_list, dim=2)  # (B, H, NC, cs, D)
        y = (o_intra + o_inter).to(x.dtype).view(B, H, T_pad, D).transpose(1, 2)
        y = self.out_norm(y) * ogate
        if pad_len > 0:
            y = y[:, :T]
        return self.wo(y.contiguous().view(B, T, C))


class TransformerBlock(nn.Module):
    """Modern Transformer block with Pre-Norm, QK-Norm (or O(1) GLA), optional LayerScale & Step Modulation."""

    def __init__(self, cfg: ModelConfig, use_layerscale: bool = False, layerscale_init: float = 0.5, use_gla: bool = False):
        super().__init__()
        self.use_layerscale = use_layerscale
        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = ChunkwiseGatedLinearAttention(cfg) if use_gla else GroupedQueryAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.ffn = SwiGLU(cfg)

        if use_layerscale:
            self.attn_ls = nn.Parameter(torch.full((cfg.d_model,), layerscale_init))
            self.ffn_ls = nn.Parameter(torch.full((cfg.d_model,), layerscale_init))

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mod: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        v0: Optional[torch.Tensor] = None,
        return_v: bool = False,
        kv_cache: Optional[Dict[Any, tuple[torch.Tensor, torch.Tensor]]] = None,
        cache_key: Any = None,
        pos_offset: int = 0,
    ):
        h = self.attn_norm(x)
        if mod is not None:
            attn_scale, ffn_scale = mod
            h = h * (1.0 + attn_scale)
        if isinstance(self.attn, GroupedQueryAttention):
            attn_out, v_raw = self.attn(
                h, cos, sin, v0=v0, kv_cache=kv_cache, cache_key=cache_key, pos_offset=pos_offset
            )
        else:
            attn_out = self.attn(h, cos, sin)
            v_raw = None
        if self.use_layerscale:
            attn_out = attn_out * self.attn_ls
        x = x + attn_out

        h = self.ffn_norm(x)
        if mod is not None:
            h = h * (1.0 + ffn_scale)
        ffn_out = self.ffn(h)
        if self.use_layerscale:
            ffn_out = ffn_out * self.ffn_ls
        x = x + ffn_out
        if return_v:
            return x, v_raw
        return x


class SollertiaV0(nn.Module):
    """Baseline: Standard Llama-style Dense Transformer."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(cfg, use_layerscale=False) for _ in range(cfg.n_layers)])
        # Optional PR #380 Zero-Param CPU-RAM N-gram Hint Fusion (borrows tok_emb!)
        if cfg.use_ngram_hint:
            self.hint_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
            self.hint_gate = nn.Linear(cfg.d_model * 2 + 2, cfg.d_model, bias=True)
            self.hint_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            nn.init.normal_(self.hint_gate.weight, mean=0.0, std=0.01)
            nn.init.constant_(self.hint_gate.bias, -1.0)
            nn.init.normal_(self.hint_proj.weight, mean=0.0, std=0.02)

        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        if cfg.mtp_steps > 0:
            self.mtp_proj = nn.Linear(cfg.d_model * 2, cfg.d_model, bias=False)
            self.mtp_block = TransformerBlock(cfg, use_layerscale=False)
            self.mtp_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)

        cos, sin = precompute_rope_freqs(cfg.d_model // cfg.n_heads, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_weights()

    def _init_weights(self):
        std = 0.02
        resid_std = std / math.sqrt(2 * self.cfg.n_layers)
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                s = resid_std if (name.endswith(".wo") or name.endswith(".w2")) else std
                nn.init.normal_(module.weight, mean=0.0, std=s)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)
        if self.cfg.use_ngram_hint:
            nn.init.normal_(self.hint_gate.weight, mean=0.0, std=0.01)
            nn.init.constant_(self.hint_gate.bias, -1.0)
            nn.init.normal_(self.hint_proj.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        hint_tuple: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        kv_cache: Optional[Dict[Any, Any]] = None,
        last_only: bool = False,
        return_diagnostics: bool = False,
        exit_layer: Optional[int] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        pos_offset = int(kv_cache.get("_pos", 0)) if kv_cache is not None else 0
        x = self.tok_emb(idx)
        v0 = None
        h_mid = None
        mid_idx = len(self.blocks) // 2 - 1
        max_b = exit_layer if exit_layer is not None else len(self.blocks)
        for b_idx, blk in enumerate(self.blocks):
            if b_idx >= max_b:
                break
            ck = ("v0", b_idx) if kv_cache is not None else None
            if b_idx == 0 and self.cfg.use_value_residual:
                x, v0 = blk(x, self.rope_cos, self.rope_sin, return_v=True, kv_cache=kv_cache, cache_key=ck, pos_offset=pos_offset)
            else:
                x = blk(x, self.rope_cos, self.rope_sin, v0=v0, kv_cache=kv_cache, cache_key=ck, pos_offset=pos_offset)
            # Fuse PR #380 N-gram Hints after block 1 (matches v1's 2-layer Prelude!)
            if b_idx == 1 and self.cfg.use_ngram_hint and hint_tuple is not None:
                hint_id, hint_len, hint_cnt = hint_tuple
                active_mask = (hint_len > 0.0).unsqueeze(-1).to(x.dtype)
                hint_emb = self.hint_norm(self.tok_emb(hint_id))
                meta = torch.stack([hint_len, hint_cnt], dim=-1).to(x.dtype)
                g = torch.sigmoid(self.hint_gate(torch.cat([x, hint_emb, meta], dim=-1)))
                x = x + active_mask * g * self.hint_proj(hint_emb)
            if b_idx == mid_idx:
                h_mid = x

        h_final = self.final_norm(x)
        if last_only and targets is None:
            logits = self.lm_head(h_final[:, -1:, :])
        else:
            logits = self.lm_head(h_final)

        if kv_cache is not None and exit_layer is None:
            kv_cache["_pos"] = pos_offset + idx.shape[1]

        out: Dict[str, Any] = {"logits": logits}
        if targets is not None:
            ce_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            aux_loss = torch.zeros((), device=idx.device, dtype=ce_loss.dtype)
            out["ce_loss"] = ce_loss.detach()
            if self.training and h_mid is not None and getattr(self.cfg, "mid_layer_aux_weight", 0.0) > 0.0:
                mid_logits = self.lm_head(self.final_norm(h_mid))
                mid_loss = F.cross_entropy(mid_logits.view(-1, mid_logits.size(-1)), targets.view(-1))
                aux_loss = aux_loss + self.cfg.mid_layer_aux_weight * mid_loss
                out["mid_loss"] = mid_loss.detach()
            if self.training and self.cfg.mtp_steps > 0 and targets.size(1) > 1:
                next_emb = self.tok_emb(targets[:, :-1])
                mtp_in = self.mtp_proj(torch.cat([h_final[:, :-1, :], next_emb], dim=-1))
                mtp_h = self.mtp_block(mtp_in, self.rope_cos, self.rope_sin)
                mtp_logits = self.lm_head(self.mtp_norm(mtp_h))
                mtp_targets = targets[:, 1:]
                mtp_loss = F.cross_entropy(mtp_logits.reshape(-1, mtp_logits.size(-1)), mtp_targets.reshape(-1))
                aux_loss = aux_loss + self.cfg.mtp_loss_weight * mtp_loss
                out["mtp_loss"] = mtp_loss.detach()
            out["aux_loss"] = aux_loss
            out["loss"] = ce_loss + aux_loss
        return out


class ContinuousStepModulator(nn.Module):
    """Smoothly maps normalized loop progress t in [0, 1] to per-core-block scales."""

    def __init__(self, n_core: int, d_model: int, hidden_dim: int = 64):
        super().__init__()
        self.n_core = n_core
        self.d_model = d_model
        self.net = nn.Sequential(
            nn.Linear(5, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, n_core * 2 * d_model),
        )
        # Zero-init output so modulation starts at exact identity
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, t_norm: float, device, dtype) -> torch.Tensor:
        ang = t_norm * math.pi
        feat = torch.tensor(
            [t_norm, math.sin(ang), math.cos(ang), math.sin(2.0 * ang), math.cos(2.0 * ang)],
            device=device,
            dtype=dtype,
        )
        return self.net(feat).view(self.n_core, 2, self.d_model)


class NgramEngramBank(nn.Module):
    """
    RAM-resident O(1) deterministic N-gram hash memory (Dual-Brain Lexical Memory).
    Fetches only 4 tiny vectors per token (bigram x2 + trigram x2), freeing GPU core
    from memorizing idioms, phrases, and named entities.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.table_size = cfg.engram_table_size
        self.engram_dim = cfg.engram_dim
        self.engram_bi = nn.Embedding(self.table_size, self.engram_dim)
        self.engram_tri = nn.Embedding(self.table_size, self.engram_dim)
        self.mem_norm = RMSNorm(self.engram_dim * 2, eps=cfg.norm_eps)
        self.proj = nn.Linear(self.engram_dim * 2, cfg.d_model, bias=False)
        self.gate = nn.Linear(cfg.d_model + self.engram_dim * 2, cfg.d_model, bias=True)

        nn.init.normal_(self.engram_bi.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.engram_tri.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.gate.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.gate.bias, -0.5)

    def forward(self, idx: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        # idx: (B, T) int64 token ids
        B, T = idx.shape
        prev1 = F.pad(idx[:, :-1], (1, 0), value=0)
        prev2 = F.pad(idx[:, :-2], (2, 0), value=0)

        # Deterministic fast multiplicative hashes (pure integer math, zero routing cost)
        h_bi1 = ((idx * 1000003) ^ (prev1 * 2654435761)) & (self.table_size - 1)
        h_bi2 = ((idx * 2246822519) ^ (prev1 * 3266489917)) & (self.table_size - 1)
        h_tri1 = ((idx * 1000003) ^ (prev1 * 2654435761) ^ (prev2 * 1597334677)) & (self.table_size - 1)
        h_tri2 = ((idx * 374761393) ^ (prev1 * 668265263) ^ (prev2 * 2246822519)) & (self.table_size - 1)

        bi_vec = 0.5 * (self.engram_bi(h_bi1) + self.engram_bi(h_bi2))
        tri_vec = 0.5 * (self.engram_tri(h_tri1) + self.engram_tri(h_tri2))
        mem = self.mem_norm(torch.cat([bi_vec, tri_vec], dim=-1))

        g = torch.sigmoid(self.gate(torch.cat([h, mem], dim=-1)))
        return h + g * self.proj(mem)


class ProductKeyMemoryBank(nn.Module):
    """
    RAM-resident Ultra-Sparse Semantic Memory Bank (Dual-Brain Factual Knowledge).
    Uses O(sqrt(N)) Product-Key routing over K x K = 65,536+ slots, fetching only
    top-16 tiny vectors per head (<0.025% active) with near-zero PCIe bandwidth.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_keys = cfg.pkm_n_keys
        self.key_dim = cfg.pkm_key_dim
        self.val_dim = cfg.pkm_val_dim
        self.n_heads = cfg.pkm_heads
        self.topk = cfg.pkm_topk
        self.total_slots = self.n_keys * self.n_keys

        self.in_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.query_proj = nn.Linear(cfg.d_model, self.n_heads * 2 * self.key_dim, bias=False)
        self.q_norm = RMSNorm(self.key_dim, eps=cfg.norm_eps)

        # Sub-keys live on GPU (tiny: H * 2 * 256 * 128 ~ 130K params!)
        self.keys1 = nn.Parameter(torch.randn(self.n_heads, self.n_keys, self.key_dim) * 0.05)
        self.keys2 = nn.Parameter(torch.randn(self.n_heads, self.n_keys, self.key_dim) * 0.05)
        self.logit_scale = nn.Parameter(torch.full((self.n_heads, 1, 1), 1.0 / math.sqrt(self.key_dim)))

        # Huge sparse value table lives in 32GB CPU RAM at inference time!
        self.pkm_values = nn.Embedding(self.total_slots, self.val_dim)
        self.val_norm = RMSNorm(self.n_heads * self.val_dim, eps=cfg.norm_eps)
        self.out_proj = nn.Linear(self.n_heads * self.val_dim, cfg.d_model, bias=False)
        self.out_scale = nn.Parameter(torch.full((cfg.d_model,), 0.1))

        nn.init.normal_(self.pkm_values.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.query_proj.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        N = B * T
        h = self.in_norm(x).view(N, C)
        q = self.query_proj(h).view(N, self.n_heads, 2, self.key_dim)
        q1 = self.q_norm(q[:, :, 0, :]).transpose(0, 1)  # (H, N, Dk)
        q2 = self.q_norm(q[:, :, 1, :]).transpose(0, 1)  # (H, N, Dk)

        k1 = F.normalize(self.keys1, dim=-1)
        k2 = F.normalize(self.keys2, dim=-1)

        s1 = torch.bmm(q1, k1.transpose(1, 2)) * self.logit_scale  # (H, N, K)
        s2 = torch.bmm(q2, k2.transpose(1, 2)) * self.logit_scale  # (H, N, K)

        cand = self.topk  # 16 x 16 = 256 candidate pairs
        v1, i1 = torch.topk(s1, cand, dim=-1)  # (H, N, cand)
        v2, i2 = torch.topk(s2, cand, dim=-1)  # (H, N, cand)

        # Cartesian sum of scores & indices
        pair_scores = (v1.unsqueeze(-1) + v2.unsqueeze(-2)).view(self.n_heads, N, cand * cand)
        pair_idx = (i1.unsqueeze(-1) * self.n_keys + i2.unsqueeze(-2)).view(self.n_heads, N, cand * cand)

        top_scores, top_pos = torch.topk(pair_scores, self.topk, dim=-1)  # (H, N, topk)
        top_idx = torch.gather(pair_idx, -1, top_pos)  # (H, N, topk)
        weights = F.softmax(top_scores.float(), dim=-1).to(x.dtype)  # (H, N, topk)

        vals = self.pkm_values(top_idx)  # (H, N, topk, Dv)
        agg = torch.einsum("hnk,hnkd->nhd", weights, vals).reshape(B, T, self.n_heads * self.val_dim)
        out = self.out_proj(self.val_norm(agg)) * self.out_scale
        return x + out


class PEERMemoryBank(nn.Module):
    """
    Parameter Efficient Expert Retrieval (PEER) for 32GB CPU-RAM + 4GB Quadro T1000.
    Upgrades passive PKM lookup into 65,536+ input-dependent non-linear single-neuron FFN experts:
      y = sum_{k in topk} w_k * silu(u_k^T x_low) * v_k
    Same ~8 KB PCIe transfer per token, dramatically higher conditional compute expressiveness!
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_keys = cfg.pkm_n_keys
        self.key_dim = cfg.pkm_key_dim
        self.peer_dim = cfg.peer_dim
        self.n_heads = cfg.pkm_heads
        self.topk = cfg.pkm_topk
        self.total_experts = self.n_keys * self.n_keys

        self.in_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.query_proj = nn.Linear(cfg.d_model, self.n_heads * 2 * self.key_dim, bias=False)
        self.q_norm = RMSNorm(self.key_dim, eps=cfg.norm_eps)
        self.x_down = nn.Linear(cfg.d_model, self.n_heads * self.peer_dim, bias=False)

        self.keys1 = nn.Parameter(torch.randn(self.n_heads, self.n_keys, self.key_dim) * 0.05)
        self.keys2 = nn.Parameter(torch.randn(self.n_heads, self.n_keys, self.key_dim) * 0.05)
        self.logit_scale = nn.Parameter(torch.full((self.n_heads, 1, 1), 1.0 / math.sqrt(self.key_dim)))

        # 65,536 single-neuron FFN experts: u_i (input weight) & v_i (output weight) in RAM!
        self.peer_u = nn.Embedding(self.total_experts, self.peer_dim)
        self.peer_v = nn.Embedding(self.total_experts, self.peer_dim)
        self.out_norm = RMSNorm(self.n_heads * self.peer_dim, eps=cfg.norm_eps)
        self.out_proj = nn.Linear(self.n_heads * self.peer_dim, cfg.d_model, bias=False)
        self.out_scale = nn.Parameter(torch.full((cfg.d_model,), 0.3))

        nn.init.normal_(self.peer_u.weight, mean=0.0, std=0.04)
        nn.init.normal_(self.peer_v.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.query_proj.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.x_down.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        N = B * T
        h = self.in_norm(x).view(N, C)
        q = self.query_proj(h).view(N, self.n_heads, 2, self.key_dim)
        q1 = self.q_norm(q[:, :, 0, :]).transpose(0, 1)  # (H, N, Dk)
        q2 = self.q_norm(q[:, :, 1, :]).transpose(0, 1)  # (H, N, Dk)
        x_low = self.x_down(h).view(N, self.n_heads, self.peer_dim).transpose(0, 1)  # (H, N, Dp)

        k1 = F.normalize(self.keys1, dim=-1)
        k2 = F.normalize(self.keys2, dim=-1)

        s1 = torch.bmm(q1, k1.transpose(1, 2)) * self.logit_scale
        s2 = torch.bmm(q2, k2.transpose(1, 2)) * self.logit_scale

        cand = self.topk
        v1, i1 = torch.topk(s1, cand, dim=-1)
        v2, i2 = torch.topk(s2, cand, dim=-1)

        pair_scores = (v1.unsqueeze(-1) + v2.unsqueeze(-2)).view(self.n_heads, N, cand * cand)
        pair_idx = (i1.unsqueeze(-1) * self.n_keys + i2.unsqueeze(-2)).view(self.n_heads, N, cand * cand)

        top_scores, top_pos = torch.topk(pair_scores, self.topk, dim=-1)
        top_idx = torch.gather(pair_idx, -1, top_pos)  # (H, N, topk)
        weights = F.softmax(top_scores.float(), dim=-1).to(x.dtype)

        u = self.peer_u(top_idx)  # (H, N, topk, Dp)
        v = self.peer_v(top_idx)  # (H, N, topk, Dp)
        # Non-linear single-neuron FFN expert activation: silu(u_i^T x_low) * v_i
        act = F.silu((u * x_low.unsqueeze(2)).sum(dim=-1))  # (H, N, topk)
        agg = torch.einsum("hnk,hnkd->nhd", weights * act, v).reshape(B, T, self.n_heads * self.peer_dim)
        return x + self.out_proj(self.out_norm(agg)) * self.out_scale


class SollertiaV1(nn.Module):
    """
    Sollertia-v1: Recursive Latent-Depth Architecture.
    Prelude (encode) -> Shared Recurrent Core x R loops (latent reasoning) -> Coda (decode).
    Features:
      - Gated Anchor Injection: blends Prelude anchor h_0 into each loop so context never drifts.
      - Step-Conditioned Modulation: lightweight per-loop scale modulation for role specialization.
      - Sandwich Norm + QK-Norm: rock-solid hidden variance across deep recurrence.
      - Intermediate Loop Deep Supervision: trains mid-loop exit (stronger gradients + test-time early exit).
      - Optional Multi-Token Prediction (MTP) auxiliary head for t+2 lookahead.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.emb_dim = cfg.emb_factor_dim if cfg.emb_factor_dim > 0 else cfg.d_model
        self.tok_emb = nn.Embedding(cfg.vocab_size, self.emb_dim)
        if cfg.emb_factor_dim > 0:
            self.emb_up = nn.Linear(self.emb_dim, cfg.d_model, bias=False)
            self.lm_down = nn.Linear(cfg.d_model, self.emb_dim, bias=False)
        else:
            self.emb_up = None
            self.lm_down = None

        self.prelude = nn.ModuleList(
            [TransformerBlock(cfg, use_layerscale=True, layerscale_init=1.0) for _ in range(cfg.n_prelude)]
        )
        self.core = nn.ModuleList(
            [
                TransformerBlock(
                    cfg,
                    use_layerscale=True,
                    layerscale_init=0.5,
                    use_gla=(cfg.use_gla_hybrid and (i < cfg.n_core - 1)),  # 3 GLA + 1 GQA in core!
                )
                for i in range(cfg.n_core)
            ]
        )
        self.coda = nn.ModuleList(
            [TransformerBlock(cfg, use_layerscale=True, layerscale_init=1.0) for _ in range(cfg.n_coda)]
        )

        # Gated Anchor Injection: fuses latent state s with prelude anchor h_0
        if cfg.use_anchor_injection:
            self.anchor_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
            self.anchor_gate = nn.Linear(cfg.d_model * 2, cfg.d_model, bias=True)
            self.anchor_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        # Step-Conditioned Modulation: continuous trajectory MLP or discrete table
        if cfg.use_step_modulation:
            if cfg.continuous_step_mod:
                self.step_mod_mlp = ContinuousStepModulator(cfg.n_core, cfg.d_model)
            else:
                self.max_loops = max(16, cfg.n_loops)
                self.step_mod = nn.Parameter(torch.zeros(self.max_loops, cfg.n_core, 2, cfg.d_model))

        # Dual-Brain Ultra-Sparse RAM Memory Banks (v2 PKM / v4 PEER)
        self.engram = NgramEngramBank(cfg) if cfg.use_engram else None
        if cfg.use_peer:
            self.pkm = PEERMemoryBank(cfg)
        elif cfg.use_pkm:
            self.pkm = ProductKeyMemoryBank(cfg)
        else:
            self.pkm = None

        # Optional PR #380 Zero-Param CPU-RAM N-gram Hint Fusion (borrows tok_emb!)
        if cfg.use_ngram_hint:
            self.hint_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
            self.hint_gate = nn.Linear(cfg.d_model * 2 + 2, cfg.d_model, bias=True)
            self.hint_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            nn.init.normal_(self.hint_gate.weight, mean=0.0, std=0.01)
            nn.init.constant_(self.hint_gate.bias, -1.0)
            nn.init.normal_(self.hint_proj.weight, mean=0.0, std=0.02)

        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(self.emb_dim, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        # Optional Multi-Token Prediction (MTP) head: predicts t+2 given [h_t, emb(x_{t+1})]
        if cfg.mtp_steps > 0:
            self.mtp_proj = nn.Linear(cfg.d_model * 2, cfg.d_model, bias=False)
            self.mtp_block = TransformerBlock(cfg, use_layerscale=True, layerscale_init=1.0)
            self.mtp_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)

        cos, sin = precompute_rope_freqs(cfg.d_model // cfg.n_heads, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_weights()

    def _init_weights(self):
        std = 0.02
        eff_depth = self.cfg.n_prelude + self.cfg.n_core * self.cfg.n_loops + self.cfg.n_coda
        resid_std = std / math.sqrt(2 * eff_depth)
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                s = resid_std if (name.endswith(".wo") or name.endswith(".w2")) else std
                nn.init.normal_(module.weight, mean=0.0, std=s)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)

        # Restore custom submodule initializations AFTER generic loop (prevents overwrite!)
        if self.cfg.use_anchor_injection:
            nn.init.constant_(self.anchor_gate.bias, -1.5)
            nn.init.normal_(self.anchor_proj.weight, mean=0.0, std=std * 0.5)
        if self.cfg.use_step_modulation and self.cfg.continuous_step_mod:
            nn.init.zeros_(self.step_mod_mlp.net[-1].weight)
            nn.init.zeros_(self.step_mod_mlp.net[-1].bias)
        if self.engram is not None:
            nn.init.normal_(self.engram.proj.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.engram.gate.weight, mean=0.0, std=0.01)
            nn.init.constant_(self.engram.gate.bias, -0.5)
        if self.cfg.use_ngram_hint:
            nn.init.normal_(self.hint_gate.weight, mean=0.0, std=0.01)
            nn.init.constant_(self.hint_gate.bias, -1.0)
            nn.init.normal_(self.hint_proj.weight, mean=0.0, std=0.02)
        if isinstance(self.pkm, PEERMemoryBank):
            nn.init.normal_(self.pkm.peer_u.weight, mean=0.0, std=0.04)
            nn.init.normal_(self.pkm.peer_v.weight, mean=0.0, std=0.02)
        for module in self.modules():
            if isinstance(module, ChunkwiseGatedLinearAttention):
                nn.init.constant_(module.wg.bias, -2.5)

    def _embed_tokens(self, idx: torch.Tensor) -> torch.Tensor:
        h = self.tok_emb(idx)
        return self.emb_up(h) if self.emb_up is not None else h

    def _project_logits(self, h: torch.Tensor) -> torch.Tensor:
        if self.lm_down is not None:
            h = self.lm_down(h)
        return self.lm_head(h)

    def _decode_coda(
        self,
        s: torch.Tensor,
        v0: Optional[torch.Tensor] = None,
        kv_cache: Optional[Dict[Any, Any]] = None,
        cache_prefix: str = "coda",
        pos_offset: int = 0,
    ) -> torch.Tensor:
        x = s
        for c_idx, blk in enumerate(self.coda):
            ck = (cache_prefix, c_idx) if kv_cache is not None else None
            x = blk(x, self.rope_cos, self.rope_sin, v0=v0, kv_cache=kv_cache, cache_key=ck, pos_offset=pos_offset)
        return self.final_norm(x)

    def _run_one_loop(
        self,
        s: torch.Tensor,
        h_anchor: torch.Tensor,
        r: int,
        loops: int,
        v0: Optional[torch.Tensor],
        kv_cache: Optional[Dict[Any, Any]] = None,
        pos_offset: int = 0,
    ):
        if self.cfg.use_anchor_injection and r > 0:
            h_anc_n = self.anchor_norm(h_anchor)
            gate = torch.sigmoid(self.anchor_gate(torch.cat([s, h_anc_n], dim=-1)))
            s = s + gate * self.anchor_proj(h_anc_n)

        if self.pkm is not None:
            s = self.pkm(s)

        step_mods = None
        if self.cfg.use_step_modulation:
            if self.cfg.continuous_step_mod:
                t_norm = r / max(loops - 1, 1)
                step_mods = self.step_mod_mlp(t_norm, s.device, s.dtype)
            else:
                r_clamped = min(r, self.max_loops - 1)
                step_mods = self.step_mod[r_clamped]

        for b_idx, blk in enumerate(self.core):
            mod = (step_mods[b_idx, 0], step_mods[b_idx, 1]) if step_mods is not None else None
            ck = ("core", r, b_idx) if kv_cache is not None else None
            s = blk(s, self.rope_cos, self.rope_sin, mod=mod, v0=v0, kv_cache=kv_cache, cache_key=ck, pos_offset=pos_offset)
        return s

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        n_loops: Optional[int] = None,
        hint_tuple: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        kv_cache: Optional[Dict[Any, Any]] = None,
        last_only: bool = False,
        return_diagnostics: bool = False,
        contrastive_beta: float = 0.0,
    ) -> Dict[str, Any]:
        loops = n_loops if n_loops is not None else self.cfg.n_loops
        pos_offset = int(kv_cache.get("_pos", 0)) if kv_cache is not None else 0

        # 1. Prelude: encode tokens into rich anchor representation h_0 (+ ResFormer V_0)
        h = self._embed_tokens(idx)
        v0 = None
        for p_idx, blk in enumerate(self.prelude):
            ck = ("pre", p_idx) if kv_cache is not None else None
            if p_idx == 0 and self.cfg.use_value_residual:
                h, v0 = blk(h, self.rope_cos, self.rope_sin, return_v=True, kv_cache=kv_cache, cache_key=ck, pos_offset=pos_offset)
            else:
                h = blk(h, self.rope_cos, self.rope_sin, v0=v0, kv_cache=kv_cache, cache_key=ck, pos_offset=pos_offset)
        if self.engram is not None:
            h = self.engram(idx, h)

        # PR #380 Zero-Param N-gram Hint Fusion (borrows tok_emb locally on GPU!)
        if self.cfg.use_ngram_hint and hint_tuple is not None:
            hint_id, hint_len, hint_cnt = hint_tuple
            active_mask = (hint_len > 0.0).unsqueeze(-1).to(h.dtype)
            hint_emb = self.hint_norm(self._embed_tokens(hint_id))
            meta = torch.stack([hint_len, hint_cnt], dim=-1).to(h.dtype)
            g = torch.sigmoid(self.hint_gate(torch.cat([h, hint_emb, meta], dim=-1)))
            h = h + active_mask * g * self.hint_proj(hint_emb)

        h_anchor = h

        # 2. Recurrent Latent Reasoning Core (with optional Per-(Loop, Layer) KV Cache!)
        s = h_anchor
        mid_loop_idx = loops // 2 - 1
        mid_state = None
        shallow_state = None
        loop_deltas = []
        no_grad_until = (
            max(0, loops - self.cfg.truncated_bptt_loops)
            if (self.training and self.cfg.truncated_bptt_loops > 0)
            else 0
        )

        for r in range(loops):
            s_prev = s
            if r < no_grad_until:
                with torch.no_grad():
                    s = self._run_one_loop(s, h_anchor, r, loops, v0, kv_cache=kv_cache, pos_offset=pos_offset)
                if r == no_grad_until - 1:
                    s = s.detach()
            else:
                s = self._run_one_loop(s, h_anchor, r, loops, v0, kv_cache=kv_cache, pos_offset=pos_offset)

            if return_diagnostics and not self.training:
                with torch.no_grad():
                    delta = (s - s_prev).float().norm(dim=-1).mean() / (s_prev.float().norm(dim=-1).mean() + 1e-6)
                    loop_deltas.append(delta.item())

            if r == 0:
                shallow_state = s
            if r == mid_loop_idx:
                mid_state = s

        # 3. Coda: decode latent reasoning state to logits
        h_final = self._decode_coda(s, v0=v0, kv_cache=kv_cache, cache_prefix="coda", pos_offset=pos_offset)
        if last_only and targets is None:
            logits = self._project_logits(h_final[:, -1:, :])
        else:
            logits = self._project_logits(h_final)

        # Optional Looped Contrastive Decoding (DoLa-style: deep loop - beta * shallow loop)
        if contrastive_beta > 0.0 and targets is None and shallow_state is not None and loops >= 2:
            h_shallow = self._decode_coda(
                shallow_state, v0=v0, kv_cache=kv_cache, cache_prefix="coda_shallow", pos_offset=pos_offset
            )
            shallow_logits = self._project_logits(h_shallow[:, -1:, :] if last_only else h_shallow)
            logits = logits - contrastive_beta * shallow_logits

        if kv_cache is not None:
            kv_cache["_pos"] = pos_offset + idx.shape[1]

        out: Dict[str, Any] = {
            "logits": logits,
        }
        if return_diagnostics:
            out["loop_deltas"] = loop_deltas

        if targets is not None:
            ce_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            aux_loss = torch.zeros((), device=idx.device, dtype=ce_loss.dtype)
            out["ce_loss"] = ce_loss.detach()

            # Deep supervision on mid-loop state (only when mid_state has grad)
            if (
                self.training
                and self.cfg.aux_loop_loss_weight > 0.0
                and mid_state is not None
                and mid_state.requires_grad
                and loops >= 2
            ):
                h_mid = self._decode_coda(mid_state, v0=v0)
                mid_logits = self._project_logits(h_mid)
                mid_loss = F.cross_entropy(mid_logits.view(-1, mid_logits.size(-1)), targets.view(-1))
                aux_loss = aux_loss + self.cfg.aux_loop_loss_weight * mid_loss
                out["mid_loss"] = mid_loss.detach()

            # Optional Multi-Token Prediction (predict t+2 given [h_final_t, emb(targets_t)])
            if self.training and self.cfg.mtp_steps > 0 and targets.size(1) > 1:
                next_emb = self._embed_tokens(targets[:, :-1])
                mtp_in = self.mtp_proj(torch.cat([h_final[:, :-1, :], next_emb], dim=-1))
                mtp_h = self.mtp_block(mtp_in, self.rope_cos, self.rope_sin)
                mtp_logits = self._project_logits(self.mtp_norm(mtp_h))
                mtp_targets = targets[:, 1:]
                mtp_loss = F.cross_entropy(mtp_logits.reshape(-1, mtp_logits.size(-1)), mtp_targets.reshape(-1))
                aux_loss = aux_loss + self.cfg.mtp_loss_weight * mtp_loss
                out["mtp_loss"] = mtp_loss.detach()

            out["aux_loss"] = aux_loss
            out["loss"] = ce_loss + aux_loss

        return out


def build_model(cfg: ModelConfig) -> nn.Module:
    if cfg.arch == "v0":
        return SollertiaV0(cfg)
    elif cfg.arch == "v1":
        return SollertiaV1(cfg)
    else:
        raise ValueError(f"Unknown architecture: {cfg.arch}")


def count_parameters(model: nn.Module) -> Dict[str, int]:
    unique_params = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            unique_params[p.data_ptr()] = (name, p.numel())
    total = sum(v[1] for v in unique_params.values())
    emb = sum(v[1] for v in unique_params.values() if "tok_emb" in v[0] or "lm_head" in v[0])
    sparse_ram = sum(
        v[1]
        for v in unique_params.values()
        if any(k in v[0] for k in ("engram_bi", "engram_tri", "pkm_values", "peer_u", "peer_v"))
    )
    return {
        "total": total,
        "embedding": emb,
        "sparse_ram": sparse_ram,
        "non_embedding": total - emb - sparse_ram,
    }
