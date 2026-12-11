"""
Clean Checkpoint Exporter for Project Sollertia.
Strips training-only MTP head (3.4M params) and duplicate tied lm_head copy from a checkpoint,
shrinking best_fp16.pt from ~194 MB -> ~135 MB with zero inference quality change.
"""

import argparse
import os
import torch


def export_clean_checkpoint(in_path: str, out_path: str, val_loss_hints_off: float = 3.8261):
    ckpt = torch.load(in_path, map_location="cpu", weights_only=True)
    state = ckpt["model"]
    m_cfg = dict(ckpt["model_cfg"])

    clean_state = {}
    dropped = []
    for k, v in state.items():
        if k.startswith("mtp_"):
            dropped.append(k)
            continue
        if k == "lm_head.weight" and m_cfg.get("tie_embeddings", True):
            dropped.append(k)
            continue
        clean_state[k] = v.half() if v.is_floating_point() else v

    m_cfg["mtp_steps"] = 0
    out_ckpt = {
        "model": clean_state,
        "model_cfg": m_cfg,
        "step": ckpt.get("step"),
        "val_loss": ckpt.get("val_loss"),
        "val_loss_hints_off": val_loss_hints_off,
        "val_bpb": ckpt.get("val_bpb"),
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    torch.save(out_ckpt, out_path)

    in_mb = os.path.getsize(in_path) / (1024 * 1024)
    out_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"[Export] {in_path} ({in_mb:.1f} MB) -> {out_path} ({out_mb:.1f} MB) | dropped {len(dropped)} keys (MTP + tied lm_head)")


if __name__ == "__main__":
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "sollertia_apex_150m")
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_ckpt", type=str, default=os.path.join(base, "best_fp16.pt"))
    parser.add_argument("--out_ckpt", type=str, default=os.path.join(base, "best_clean_fp16.pt"))
    args = parser.parse_args()
    export_clean_checkpoint(args.in_ckpt, args.out_ckpt)
