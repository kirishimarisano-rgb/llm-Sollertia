"""Optimizers for Project Sollertia: AdamW and Muon (Newton-Schulz Orthogonalized Momentum)."""

import math
import torch
from torch.optim import Optimizer


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """
    Newton-Schulz iteration to compute the zeroth power / orthogonalization of G.
    Uses quintic coefficients tuned for fast convergence in bfloat16.
    """
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16() if (G.is_cuda and torch.cuda.is_bf16_supported()) else G.float()
    if G.size(0) > G.size(1):
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if G.size(0) > G.size(1):
        X = X.T
    return X


class Muon(Optimizer):
    """
    Muon - MomentUm Orthogonalized by Newton-schulz.
    Applies orthogonalized momentum updates to 2D hidden weight matrices,
    yielding dramatically faster convergence on small-to-medium LLMs.
    """

    def __init__(self, params, lr=0.02, weight_decay=0.01, momentum=0.95, nesterov=True, ns_steps=5):
        defaults = dict(lr=lr, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(g)
                if nesterov:
                    g = g.add(buf, alpha=momentum)
                else:
                    g = buf

                u = zeropower_via_newtonschulz5(g, steps=ns_steps)
                # RMS-aligned scaling so Muon LR transfers across matrix shapes
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(u.to(p.dtype), alpha=-lr * scale)

        return loss


class DualOptimizer:
    """Wraps Muon (for 2D hidden matrices) + AdamW (for embeddings, norms, biases, 1D/3D+ params)."""

    def __init__(self, optimizers):
        self.optimizers = optimizers

    def zero_grad(self, set_to_none=True):
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self):
        for opt in self.optimizers:
            opt.step()

    def set_lr_scale(self, scale: float):
        for opt in self.optimizers:
            for group in opt.param_groups:
                group["lr"] = group["base_lr"] * scale


def build_optimizer(model: torch.nn.Module, train_cfg):
    # Deduplicate tied parameters
    seen = set()
    muon_params = []
    adamw_decay = []
    adamw_no_decay = []
    sparse_ram_params = []

    for name, p in model.named_parameters():
        if not p.requires_grad or p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())

        is_sparse = any(k in name for k in ("engram_bi", "engram_tri", "pkm_values", "peer_u", "peer_v"))
        is_emb_or_head = ("tok_emb" in name) or ("lm_head" in name)
        if is_sparse:
            sparse_ram_params.append(p)
        elif train_cfg.optimizer == "muon" and p.ndim == 2 and not is_emb_or_head:
            muon_params.append(p)
        elif p.ndim >= 2 and not is_emb_or_head:
            adamw_decay.append(p)
        else:
            adamw_no_decay.append(p)

    sparse_lr = getattr(train_cfg, "sparse_lr", train_cfg.lr)
    adamw_groups = [
        {"params": adamw_decay, "weight_decay": train_cfg.weight_decay, "lr": train_cfg.lr, "base_lr": train_cfg.lr},
        {"params": adamw_no_decay, "weight_decay": 0.0, "lr": train_cfg.lr, "base_lr": train_cfg.lr},
    ]
    if sparse_ram_params:
        adamw_groups.append(
            {"params": sparse_ram_params, "weight_decay": 0.0, "lr": sparse_lr, "base_lr": sparse_lr}
        )

    if train_cfg.optimizer == "muon":
        opt_muon = Muon(muon_params, lr=train_cfg.muon_lr, weight_decay=train_cfg.weight_decay * 0.2)
        for g in opt_muon.param_groups:
            g["base_lr"] = train_cfg.muon_lr

        opt_adamw = torch.optim.AdamW(
            adamw_groups,
            betas=(train_cfg.beta1, train_cfg.beta2),
            fused=torch.cuda.is_available(),
        )
        return DualOptimizer([opt_muon, opt_adamw])

    opt_adamw = torch.optim.AdamW(
        adamw_groups,
        betas=(train_cfg.beta1, train_cfg.beta2),
        fused=torch.cuda.is_available(),
    )
    return DualOptimizer([opt_adamw])
