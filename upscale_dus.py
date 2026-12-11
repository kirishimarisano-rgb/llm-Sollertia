"""
LLaMA-Pro Function-Preserving Depth Up-Scaling (DUS) for Project Sollertia (Apex-v4 12L -> Apex-v5 20L).

Takes a trained 12-layer SollertiaV0 checkpoint (93.37M total / 61.18M core) and expands it to
20 layers (134.16M total / 101.97M core, ~256 MB FP16) by inserting 8 identity-initialized
TransformerBlocks after blocks 2..9 (keeping blocks 0..1 intact so PR #380 hint fusion at block 1
is preserved!).

Each inserted block copies all weights from its parent block EXCEPT:
  - attn.wo.weight = 0.0
  - ffn.w2.weight = 0.0
This guarantees exact mathematical identity f(x) = x at Step 0 (max logit diff < 1e-5 in FP32,
zero catastrophic forgetting of the 1.02B pretraining tokens), while giving immediate non-zero
gradients on Step 1!
"""

import argparse
import copy
import torch

from config import ModelConfig
from model import build_model


def upscale_v0_depth(src_ckpt_path: str, out_ckpt_path: str, target_layers: int = 20) -> None:
    ckpt = torch.load(src_ckpt_path, map_location="cpu", weights_only=True)
    m_cfg_dict = dict(ckpt["model_cfg"])
    src_layers = int(m_cfg_dict["n_layers"])
    assert m_cfg_dict["arch"] == "v0", f"Expected arch='v0', got {m_cfg_dict['arch']}"
    assert target_layers > src_layers, f"target_layers ({target_layers}) must be > src_layers ({src_layers})"

    n_insert = target_layers - src_layers
    # Keep blocks 0 and 1 fixed (block 1 is the PR #380 hint fusion point).
    # Evenly distribute n_insert identity blocks across blocks 2..(src_layers - 1).
    eligible = list(range(2, src_layers))
    assert n_insert <= len(eligible), f"Cannot insert more than {len(eligible)} blocks in one pass"
    # Pick evenly spaced indices from eligible
    step = len(eligible) / n_insert
    insert_after = {eligible[int(i * step)] for i in range(n_insert)}
    assert len(insert_after) == n_insert

    src_sd = ckpt["model"]
    # Strip _orig_mod. prefix if present
    src_sd = {k.replace("_orig_mod.", ""): v for k, v in src_sd.items()}

    new_sd = {}
    # Copy non-block keys verbatim
    for k, v in src_sd.items():
        if not k.startswith("blocks."):
            new_sd[k] = v.clone()

    # Map old blocks -> new blocks + identity insertions
    dst_idx = 0
    inserted_dst_indices = []
    for old_idx in range(src_layers):
        prefix_old = f"blocks.{old_idx}."
        prefix_new = f"blocks.{dst_idx}."
        for k, v in src_sd.items():
            if k.startswith(prefix_old):
                new_sd[prefix_new + k[len(prefix_old):]] = v.clone()
        dst_idx += 1

        if old_idx in insert_after:
            prefix_ins = f"blocks.{dst_idx}."
            for k, v in src_sd.items():
                if k.startswith(prefix_old):
                    subkey = k[len(prefix_old):]
                    if subkey in ("attn.wo.weight", "ffn.w2.weight"):
                        new_sd[prefix_ins + subkey] = torch.zeros_like(v)
                    else:
                        new_sd[prefix_ins + subkey] = v.clone()
            inserted_dst_indices.append(dst_idx)
            dst_idx += 1

    assert dst_idx == target_layers, f"Expected {target_layers} blocks, built {dst_idx}"

    new_cfg_dict = copy.deepcopy(m_cfg_dict)
    new_cfg_dict["n_layers"] = target_layers

    # Handle tied lm_head.weight cleanly
    if new_cfg_dict.get("tie_embeddings", True) and "lm_head.weight" not in new_sd:
        new_sd["lm_head.weight"] = new_sd["tok_emb.weight"].clone()

    # Verify exact mathematical identity at Step 0 in FP32!
    src_model = build_model(ModelConfig(**m_cfg_dict)).eval().float()
    src_sd_f = {k: v.float() for k, v in src_sd.items()}
    if m_cfg_dict.get("tie_embeddings", True) and "lm_head.weight" not in src_sd_f:
        src_sd_f["lm_head.weight"] = src_sd_f["tok_emb.weight"]
    src_model.load_state_dict(src_sd_f, strict=False)

    dst_model = build_model(ModelConfig(**new_cfg_dict)).eval().float()
    missing, unexpected = dst_model.load_state_dict({k: v.float() for k, v in new_sd.items()}, strict=False)
    assert not missing and not unexpected, f"State dict mismatch! missing={missing}, unexpected={unexpected}"

    torch.manual_seed(42)
    test_ids = torch.randint(0, m_cfg_dict["vocab_size"], (2, 32))
    with torch.no_grad():
        logits_src = src_model(test_ids)["logits"]
        logits_dst = dst_model(test_ids)["logits"]
    max_diff = (logits_src - logits_dst).abs().max().item()
    print(f"[DUS] Expanded {src_layers}L -> {target_layers}L (inserted identity blocks at {inserted_dst_indices})")
    print(f"[DUS] Exact Step-0 Logit Equivalence Check: max_abs_diff = {max_diff:.2e}")
    assert max_diff < 1e-4, f"Identity check FAILED! max_diff={max_diff}"

    total_params = sum(p.numel() for p in dst_model.parameters())
    emb_params = dst_model.tok_emb.weight.numel()
    core_params = total_params - emb_params
    print(f"[DUS] New Params: total={total_params/1e6:.2f}M | core={core_params/1e6:.2f}M | emb={emb_params/1e6:.2f}M")

    out_ckpt = {
        "model": new_sd,
        "model_cfg": new_cfg_dict,
        "step": 0,
        "val_loss": ckpt.get("val_loss", float("inf")),
        "val_loss_hints_off": ckpt.get("val_loss_hints_off", float("inf")),
        "dus_source": src_ckpt_path,
        "dus_inserted_blocks": inserted_dst_indices,
    }
    torch.save(out_ckpt, out_ckpt_path)
    print(f"[DUS] Saved verified {target_layers}L checkpoint to {out_ckpt_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--target_layers", type=int, default=20)
    args = parser.parse_args()
    upscale_v0_depth(args.src, args.out, args.target_layers)
