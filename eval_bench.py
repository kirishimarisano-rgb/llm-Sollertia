"""
Downstream Zero-Shot Evaluation Suite for Project Sollertia.
Measures REAL language understanding beyond val_loss:
  1. HellaSwag (200-item zero-shot commonsense completion accuracy, length-normalized).
  2. LAMBADA (200-item last-word exact accuracy & perplexity).
  3. 4-gram Generation Distinctness (measures repetition rate on fixed prompts).
"""

import argparse
import json
import math
import torch
import torch.nn.functional as F

from infer_laptop import load_model_safe, generate


@torch.no_grad()
def eval_hellaswag(model, device: str, n_items: int = 200, n_loops: int = None):
    import tiktoken
    from datasets import load_dataset

    enc = tiktoken.get_encoding("gpt2")
    ds = load_dataset("Rowan/hellaswag", split="validation")
    correct = 0
    total = min(n_items, len(ds))
    amp_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.float16) if device == "cuda" else torch.no_grad()

    for i in range(total):
        ex = ds[i]
        ctx_str = ex["ctx"]
        endings = ex["endings"]
        label = int(ex["label"])
        ctx_ids = enc.encode_ordinary(ctx_str)

        best_score = -1e9
        best_idx = 0
        for e_idx, end_str in enumerate(endings):
            end_ids = enc.encode_ordinary(" " + end_str)
            full_ids = (ctx_ids + end_ids)[-model.cfg.max_seq_len :]
            end_len = min(len(end_ids), len(full_ids) - 1)
            if end_len <= 0:
                continue
            x = torch.tensor([full_ids[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([full_ids[1:]], dtype=torch.long, device=device)
            with amp_ctx:
                kwargs = {"n_loops": n_loops} if (n_loops is not None and model.cfg.arch == "v1") else {}
                logits = model(x, **kwargs)["logits"].float()
            logp = F.log_softmax(logits[0, -end_len:, :], dim=-1)
            tok_lp = logp.gather(-1, y[0, -end_len:].unsqueeze(-1)).squeeze(-1)
            score = tok_lp.mean().item()  # Length-normalized log-prob
            if score > best_score:
                best_score = score
                best_idx = e_idx
        if best_idx == label:
            correct += 1
    return {"hellaswag_acc": round(correct / max(1, total) * 100.0, 2), "n": total}


@torch.no_grad()
def eval_lambada(model, device: str, n_items: int = 200, n_loops: int = None):
    import tiktoken
    from datasets import load_dataset

    enc = tiktoken.get_encoding("gpt2")
    ds = load_dataset("EleutherAI/lambada_openai", "en", split="test")
    correct = 0
    total_nll = 0.0
    total = min(n_items, len(ds))
    amp_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.float16) if device == "cuda" else torch.no_grad()

    for i in range(total):
        text = ds[i]["text"].strip()
        parts = text.rsplit(" ", 1)
        if len(parts) != 2:
            continue
        ctx_ids = enc.encode_ordinary(parts[0])
        tgt_ids = enc.encode_ordinary(" " + parts[1])
        full_ids = (ctx_ids + tgt_ids)[-model.cfg.max_seq_len :]
        tlen = min(len(tgt_ids), len(full_ids) - 1)
        if tlen <= 0:
            continue
        x = torch.tensor([full_ids[:-1]], dtype=torch.long, device=device)
        y = torch.tensor([full_ids[1:]], dtype=torch.long, device=device)
        with amp_ctx:
            kwargs = {"n_loops": n_loops} if (n_loops is not None and model.cfg.arch == "v1") else {}
            logits = model(x, **kwargs)["logits"].float()
        target_logits = logits[0, -tlen:, :]
        target_y = y[0, -tlen:]
        nll = F.cross_entropy(target_logits, target_y, reduction="sum").item()
        total_nll += nll
        if (target_logits.argmax(dim=-1) == target_y).all().item():
            correct += 1
    avg_nll = total_nll / max(1, total)
    return {
        "lambada_acc": round(correct / max(1, total) * 100.0, 2),
        "lambada_ppl": round(math.exp(min(avg_nll, 20.0)), 2),
        "n": total,
    }


@torch.no_grad()
def eval_arc_easy(model, device: str, n_items: int = 200, n_loops: int = None):
    import tiktoken
    from datasets import load_dataset

    enc = tiktoken.get_encoding("gpt2")
    ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    correct = 0
    total = min(n_items, len(ds))
    amp_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.float16) if device == "cuda" else torch.no_grad()

    for i in range(total):
        ex = ds[i]
        q_str = f"Question: {ex['question']}\nAnswer:"
        choices = ex["choices"]["text"]
        labels = ex["choices"]["label"]
        ans_key = ex["answerKey"]
        if ans_key not in labels:
            continue
        target_idx = labels.index(ans_key)
        ctx_ids = enc.encode_ordinary(q_str)

        best_score = -1e9
        best_idx = 0
        for c_idx, c_str in enumerate(choices):
            c_ids = enc.encode_ordinary(" " + c_str)
            full_ids = (ctx_ids + c_ids)[-model.cfg.max_seq_len :]
            c_len = min(len(c_ids), len(full_ids) - 1)
            if c_len <= 0:
                continue
            x = torch.tensor([full_ids[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([full_ids[1:]], dtype=torch.long, device=device)
            with amp_ctx:
                kwargs = {"n_loops": n_loops} if (n_loops is not None and model.cfg.arch == "v1") else {}
                logits = model(x, **kwargs)["logits"].float()
            logp = F.log_softmax(logits[0, -c_len:, :], dim=-1)
            tok_lp = logp.gather(-1, y[0, -c_len:].unsqueeze(-1)).squeeze(-1)
            score = tok_lp.mean().item()
            if score > best_score:
                best_score = score
                best_idx = c_idx
        if best_idx == target_idx:
            correct += 1
    return {"arc_easy_acc": round(correct / max(1, total) * 100.0, 2)}


@torch.no_grad()
def eval_winogrande(model, device: str, n_items: int = 200, n_loops: int = None):
    import tiktoken
    from datasets import load_dataset

    enc = tiktoken.get_encoding("gpt2")
    ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
    correct = 0
    total = min(n_items, len(ds))
    amp_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.float16) if device == "cuda" else torch.no_grad()

    for i in range(total):
        ex = ds[i]
        sent = ex["sentence"]
        if "_" not in sent:
            continue
        prefix, suffix = sent.split("_", 1)
        opts = [ex["option1"], ex["option2"]]
        label = int(ex["answer"]) - 1  # "1" or "2" -> 0 or 1
        suf_ids = enc.encode_ordinary(suffix)
        if not suf_ids:
            continue
        scores = []
        for opt in opts:
            ctx_ids = enc.encode_ordinary(prefix + opt)
            full_ids = (ctx_ids + suf_ids)[-model.cfg.max_seq_len :]
            slen = min(len(suf_ids), len(full_ids) - 1)
            if slen <= 0:
                scores.append(-1e9)
                continue
            x = torch.tensor([full_ids[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([full_ids[1:]], dtype=torch.long, device=device)
            with amp_ctx:
                kwargs = {"n_loops": n_loops} if (n_loops is not None and model.cfg.arch == "v1") else {}
                logits = model(x, **kwargs)["logits"].float()
            logp = F.log_softmax(logits[0, -slen:, :], dim=-1)
            tok_lp = logp.gather(-1, y[0, -slen:].unsqueeze(-1)).squeeze(-1)
            scores.append(tok_lp.mean().item())
        if scores[label] >= scores[1 - label]:
            correct += 1
    return {"winogrande_acc": round(correct / max(1, total) * 100.0, 2)}


def eval_distinct4(model, device: str, n_loops: int = 4):
    prompts = [
        "In physics, the conservation of energy states that",
        "The history of modern computing began in the twentieth century when",
        "Photosynthesis is the biological process by which plants",
    ]
    ratios = []
    for p in prompts:
        txt, _ = generate(model, p, max_new_tokens=64, temperature=0.75, top_k=40, repetition_penalty=1.12, n_loops=n_loops, device=device)
        words = txt.split()
        ngrams = [tuple(words[i : i + 4]) for i in range(max(0, len(words) - 3))]
        ratios.append(len(set(ngrams)) / max(1, len(ngrams)))
    return {"distinct_4": round(sum(ratios) / len(ratios) * 100.0, 2)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--n_loops", type=int, default=4)
    parser.add_argument("--n_items", type=int, default=200)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_model_safe(args.ckpt, device, use_fp16_weights=(device == "cuda"))
    res = {"ckpt": args.ckpt, "arch": model.cfg.arch, "n_loops": args.n_loops}
    res.update(eval_hellaswag(model, device, n_items=args.n_items, n_loops=args.n_loops))
    res.update(eval_lambada(model, device, n_items=args.n_items, n_loops=args.n_loops))
    res.update(eval_arc_easy(model, device, n_items=args.n_items, n_loops=args.n_loops))
    res.update(eval_winogrande(model, device, n_items=args.n_items, n_loops=args.n_loops))
    res.update(eval_distinct4(model, device, n_loops=args.n_loops))
    # Exact binomial 95% confidence intervals (± 1.96 * sqrt(p*(1-p)/n)) for scientific rigor
    n_eval = max(1, args.n_items)
    for k in ("hellaswag_acc", "lambada_acc", "arc_easy_acc", "winogrande_acc"):
        if k in res:
            p = res[k] / 100.0
            ci = 1.96 * math.sqrt(max(0.0, p * (1.0 - p)) / n_eval) * 100.0
            res[k.replace("_acc", "_ci95")] = round(ci, 2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
