# Project Sollertia (`llm-sollertia`)

**From-Scratch 124M / 1.22B-Token 2K-Context English LLM Engineered on a Single Colab T4 for 4 GB Laptop GPUs**

> Full 10-chapter audited technical report (Traditional Chinese): **[SOLLERTIA_TECHNICAL_REPORT.md](SOLLERTIA_TECHNICAL_REPORT.md)**

---

## Highlights

- **End-to-End From-Scratch Pipeline on a Single Turing T4 (FP16, no native BF16)**:
  15 pretraining stages (8 controlled 50M-token ablations + 7 scaling/annealing stages) → **1.22B unique tokens** → **2K RoPE ABF (`rope_theta=50,000`)** → **LLaMA-Pro Function-Preserving Depth Up-Scaling (`12L → 20L`)** → **2K Multi-Turn SFT (with 10% replay)** → **Zero-Ref ORPO** → **3-Anchor Task-Vector Model Soup**.
- **Breaking the 61M-Core Capacity Wall (`Apex-v4 12L → Apex-v5 20L`)**:
  Using zero-initialized residual block insertion (`upscale_dus.py`, verified `0.00e+00` Step-0 logit diff), core non-embedding capacity scales from `55.81M → 92.19M` (+65.2%, `124.39M` total inference params, **`237.32 MiB` FP16** — only 5.9% of a 4 GB Quadro T1000).
- **Lossless Layer-Mid Self-Speculative Decoding Roofline Flip (`0.82x → 1.20x`)**:
  Honest wall-clock `tok/s` audit (`EXACT_MATCH: True`, T4 FP16, `batch=1`):
  - **12L (`Apex-v4`)**: Standard KV Cache `45.99 tok/s` vs Layer-6 Speculative `37.93 tok/s` (**`0.82x`**, slowed by `32.19M` `lm_head` bandwidth).
  - **20L (`Apex-v5`)**: Standard KV Cache `32.04 tok/s` vs Layer-10 Speculative **`38.45 tok/s` (`1.20x` real speedup**, `79.5%` draft acceptance, `4.13 tok/verify`).
- **Statistical Rigor & Full Reproducibility**:
  All raw run summaries (`runs/**/summary*.json`), 1,000-item benchmarks with 95% Wald confidence intervals (`runs/sollertia_apex_v5_20l/eval_1k_*.json`), and 10-question blind qualitative outputs (`qual_10q_v5_soup.json`) are committed in this repo for independent verification.

---

## Key Results (1,000-Item Benchmarks with 95% Wald CI)

| Model | Layers / Inference Params | Size (FP16) | Tokens / Ctx | FineWeb-Edu `val_loss` (PPL) | HellaSwag (`n=1000`) | LAMBADA Acc / PPL (`n=1000`) | ARC-Easy (`n=1000`) | Winogrande (`n=1000`) | Distinct-4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Apex-v4 12L Base** | 12L / 88.00M (55.81M core) | 167.90 MiB | 1.02B / 2K | `3.4252` (`30.73`) | `33.9% ± 2.93%` | `19.8% ± 2.47%` / `349.46` | `42.6% ± 3.06%` | `51.9% ± 3.10%` | `99.45%` |
| **Apex-v5 20L Base** | 20L / 124.39M (92.19M core) | 237.32 MiB | 1.22B / 2K | **`3.3410`** (`28.25`)\* | `33.8% ± 2.93%` | **`21.5% ± 2.55%`** / **`257.54`** | `43.8% ± 3.08%` | **`52.9% ± 3.09%`** | **`100.0%`** |
| **Apex-v5 20L Soup** | 20L / 124.39M (`0.25B+0.20S+0.55O`) | 237.32 MiB | 1.22B / 2K | — | **`34.2% ± 2.94%`** | `18.9% ± 2.43%` / `399.96` | **`44.1% ± 3.08%`** | `51.3% ± 3.10%` | **`100.0%`** |

*\*Note: On the identical 163,840-token 2K validation slice, `Apex-v5 20L` improves from its Step-0 12L-equivalent identity baseline `3.3959 (PPL 29.84)` to `3.3410 (PPL 28.25)` (`-0.0549 nats / -1.59 PPL`).*

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```
*(For NVIDIA GPU inference on Windows, install PyTorch with CUDA 12.x from [pytorch.org](https://pytorch.org/get-started/locally/).)*

### 2. Download Pretrained Checkpoints
Download `soup_chat_apex_v5_20l_fp16.pt` (237 MiB) from **GitHub Releases** and place it in:
```text
runs/sollertia_apex_v5_20l/soup_chat_apex_v5_20l_fp16.pt
```

### 3. Run Local Chat Web UI or Streaming CLI
```bash
# Zero-dependency dark-mode Web UI (SSE streaming + live tok/s & VRAM telemetry)
python sollertia_web.py

# Streaming multi-turn CLI chat (/clear to reset history)
python infer_laptop.py --interactive --chat
```

---

## Repository Structure

| File | Description |
|---|---|
| `model.py`, `config.py`, `optim.py` | Sollertia architectures (`v0` Dense GQA + ResFormer + QK-Norm + Mid-Layer Supervision, `v1` Recursive, GLA, PEER) & Muon/AdamW optimizers |
| `upscale_dus.py` | LLaMA-Pro Function-Preserving Depth Up-Scaling (`12L → 20L`, verified `0.00e+00` Step-0 diff) |
| `speculative_decode.py` | Lossless Layer-Mid Self-Speculative Decoding (`EXACT_MATCH: True`, `1.20x` speedup on 20L) |
| `hint_corpus.py`, `infinigram_cpu.py` | PR #380 zero-param CPU N-gram hint index & `5–16-gram` Infini-gram long-suffix retrieval prototype (`0.052 ms/tok`) |
| `train.py`, `data.py`, `export_clean.py` | FP16 Tensor Core pretraining engine, multi-domain data pipelines & clean FP16 inference exporter |
| `sft_train.py`, `orpo_train.py` | 2K multi-turn SFT (with 10% replay) & zero-reference-model ORPO preference alignment |
| `eval_bench.py` | 5-benchmark zero-shot evaluation suite (HellaSwag, LAMBADA, ARC-Easy, Winogrande, Distinct-4) with 95% Wald CI |
| `infer_laptop.py`, `sollertia_web.py` | KV-cached streaming CLI & zero-dependency local Web Chat UI |
| `SOLLERTIA_TECHNICAL_REPORT.md` | Complete 10-chapter audited technical whitepaper (Traditional Chinese) |
| `runs/**/*.json` | Primary-source run summaries, 1,000-item eval results, and 10-question qualitative outputs |

---

## License

MIT License — see [LICENSE](LICENSE).
