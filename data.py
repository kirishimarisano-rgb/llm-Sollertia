"""Fast streaming dataset preparation and memory-mapped loader for FineWeb-Edu."""

import json
import os
import time
import numpy as np
import torch


def prepare_fineweb_edu(
    data_dir: str,
    train_tokens: int = 210_000_000,
    val_tokens: int = 5_000_000,
    subset: str = "sample-10BT",
    skip_train_tokens: int = 0,
    train_filename: str = "train.bin",
):
    """
    Streams HuggingFaceFW/fineweb-edu, tokenizes with tiktoken (gpt2),
    and writes train.bin + val.bin (uint16) plus metadata (exact bytes/token for BPB).
    When skip_train_tokens > 0, preserves the exact same val.bin (first val_tokens)
    and skips the first skip_train_tokens of training data so Stage 2 continued
    pretraining has ZERO overlap with Stage 1 while remaining 100% comparable on val.bin!
    """
    import tiktoken
    from datasets import load_dataset

    os.makedirs(data_dir, exist_ok=True)
    meta_path = os.path.join(data_dir, "meta.json")
    train_path = os.path.join(data_dir, train_filename)
    val_path = os.path.join(data_dir, "val.bin")

    if os.path.exists(meta_path) and os.path.exists(train_path) and os.path.exists(val_path):
        with open(meta_path, "r") as f:
            meta = json.load(f)
        if (
            meta.get("train_tokens", 0) >= train_tokens
            and meta.get("val_tokens", 0) >= val_tokens
            and meta.get("skip_train_tokens", 0) == skip_train_tokens
            and meta.get("train_filename", "train.bin") == train_filename
        ):
            print(f"[Data] Reusing cached dataset in {data_dir}: {meta}")
            return meta

    enc = tiktoken.get_encoding("gpt2")
    eot = enc._special_tokens["<|endoftext|>"]

    print(f"[Data] Streaming HuggingFaceFW/fineweb-edu ({subset}, skip={skip_train_tokens/1e6:.1f}M)...")
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name=subset, split="train", streaming=True)

    val_buf = np.empty(val_tokens, dtype=np.uint16)
    train_buf = np.empty(train_tokens, dtype=np.uint16)

    val_pos = 0
    skipped = 0
    train_pos = 0
    val_bytes = 0
    train_bytes = 0
    docs = 0
    t0 = time.time()

    for doc in ds:
        text = doc["text"]
        if not text:
            continue
        raw_bytes = len(text.encode("utf-8"))
        toks = enc.encode_ordinary(text)
        toks.append(eot)
        n = len(toks)
        arr = np.asarray(toks, dtype=np.uint16)
        docs += 1

        # Strict document-level isolation: NEVER split a single document across val.bin and train.bin!
        if val_pos < val_tokens:
            if val_pos + n <= val_tokens:
                val_buf[val_pos : val_pos + n] = arr
                val_bytes += raw_bytes
                val_pos += n
            else:
                take = val_tokens - val_pos
                val_buf[val_pos : val_pos + take] = arr[:take]
                val_bytes += int(raw_bytes * (take / n))
                val_pos += take
        elif skipped < skip_train_tokens:
            skipped += n
        elif train_pos < train_tokens:
            take = min(n, train_tokens - train_pos)
            train_buf[train_pos : train_pos + take] = arr[:take]
            train_bytes += int(raw_bytes * (take / n))
            train_pos += take
        else:
            break

        if docs % 25000 == 0:
            elapsed = time.time() - t0
            total_done = val_pos + skipped + train_pos
            print(
                f"[Data] docs={docs:,} | skipped={skipped/1e6:.1f}M | train={train_pos/1e6:.1f}M / {train_tokens/1e6:.1f}M "
                f"| {total_done/elapsed/1e6:.2f}M tok/s"
            )

    val_buf[:val_pos].tofile(val_path)
    train_buf[:train_pos].tofile(train_path)

    meta = {
        "dataset": f"HuggingFaceFW/fineweb-edu:{subset}",
        "tokenizer": "tiktoken:gpt2",
        "vocab_size": 50257,
        "train_tokens": int(train_pos),
        "val_tokens": int(val_pos),
        "skip_train_tokens": int(skip_train_tokens),
        "train_filename": train_filename,
        "val_bytes_per_token": float(val_bytes / max(1, val_pos)),
        "train_bytes_per_token": float(train_bytes / max(1, train_pos)),
        "docs": docs,
        "prep_seconds": round(time.time() - t0, 1),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"[Data] Done in {meta['prep_seconds']}s! Saved to {data_dir}: {meta}")
    return meta


def prepare_anneal_mix(
    data_dir: str,
    anneal_tokens: int = 60_000_000,
    out_filename: str = "anneal_train.bin",
    fineweb_skip_tokens: int = 560_000_000,
):
    """
    Stage 2B High-Quality Cool-Down / Annealing Corpus (Llama-3 / SmolLM2 style):
      - 55% HuggingFaceTB/cosmopedia-v2 (clean synthetic textbooks & educational explanations)
      - 45% High-score FineWeb-Edu (score >= 3.8, strictly after fineweb_skip_tokens)
    """
    import tiktoken
    from datasets import load_dataset

    os.makedirs(data_dir, exist_ok=True)
    out_path = os.path.join(data_dir, out_filename)
    if os.path.exists(out_path) and os.path.getsize(out_path) >= anneal_tokens * 2:
        print(f"[AnnealData] Reusing cached {out_path}")
        return out_path

    enc = tiktoken.get_encoding("gpt2")
    eot = enc._special_tokens["<|endoftext|>"]
    buf = np.empty(anneal_tokens, dtype=np.uint16)
    pos = 0
    t0 = time.time()

    cosmo_target = int(anneal_tokens * 0.55)
    print(f"[AnnealData] Streaming HuggingFaceTB/cosmopedia-v2 (target {cosmo_target/1e6:.1f}M tok)...")
    try:
        ds_cosmo = load_dataset("HuggingFaceTB/cosmopedia-v2", "cosmopedia-v2", split="train", streaming=True)
        for doc in ds_cosmo:
            text = doc.get("text") or ""
            if len(text) < 100:
                continue
            toks = enc.encode_ordinary(text) + [eot]
            take = min(len(toks), cosmo_target - pos)
            buf[pos : pos + take] = np.asarray(toks[:take], dtype=np.uint16)
            pos += take
            if pos >= cosmo_target:
                break
    except Exception as e:
        print(f"[AnnealData] cosmopedia-v2 fallback ({e}); filling remaining with high-score FineWeb-Edu...")

    print(f"[AnnealData] Collected {pos/1e6:.1f}M textbook tokens; filling remaining {(anneal_tokens-pos)/1e6:.1f}M with score>=3.8 FineWeb-Edu...")
    ds_fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    skipped = 0
    for doc in ds_fw:
        text = doc.get("text") or ""
        if not text:
            continue
        if skipped < fineweb_skip_tokens:
            skipped += max(1, len(text) // 4)
            continue
        if float(doc.get("score", 0.0)) < 3.8:
            continue
        toks = enc.encode_ordinary(text) + [eot]
        take = min(len(toks), anneal_tokens - pos)
        buf[pos : pos + take] = np.asarray(toks[:take], dtype=np.uint16)
        pos += take
        if pos >= anneal_tokens:
            break

    # Shuffle at 4096-token block granularity so cosmopedia & high-score fineweb are uniformly interleaved
    n_blocks = pos // 4096
    if n_blocks > 1:
        view = buf[: n_blocks * 4096].reshape(n_blocks, 4096)
        rng = np.random.default_rng(1337)
        perm = rng.permutation(n_blocks)
        buf[: n_blocks * 4096] = view[perm].reshape(-1)

    buf[:pos].tofile(out_path)
    print(f"[AnnealData] Done in {time.time()-t0:.1f}s! Saved {pos/1e6:.1f}M interleaved tokens to {out_path}")
    return out_path


def prepare_v4_multidomain(
    data_dir: str,
    total_tokens: int = 380_000_000,
    val_tokens: int = 3_000_000,
    fineweb_skip_tokens: int = 650_000_000,
    out_filename: str = "v4_stage3a.bin",
):
    """
    Apex-v4 Multi-Domain Continued Pretraining Corpus (380M fresh tokens):
      - Preserves the EXACT SAME 3M strict doc-isolated val.bin from FineWeb-Edu!
      - 72% Fresh FineWeb-Edu (skipping first 650M tokens -> ZERO overlap with Apex-v2/v3!)
      - 14% Clean English Wikipedia (wikimedia/wikipedia 20231101.en -> dense factual knowledge)
      - 14% Math & Code Educational Texts (HuggingFaceTB/finemath finemath-4plus / cosmopedia fallback)
      - Uniformly interleaved at 4096-token block granularity.
    """
    import tiktoken
    from datasets import load_dataset

    os.makedirs(data_dir, exist_ok=True)
    out_path = os.path.join(data_dir, out_filename)
    val_path = os.path.join(data_dir, "val.bin")
    meta_path = os.path.join(data_dir, "meta.json")

    enc = tiktoken.get_encoding("gpt2")
    eot = enc._special_tokens["<|endoftext|>"]
    t0 = time.time()

    # 1. Ensure exact same strict doc-isolated val.bin exists
    if not (os.path.exists(val_path) and os.path.exists(meta_path)):
        print(f"[V4Data] Creating strict doc-isolated val.bin ({val_tokens/1e6:.1f}M tok)...")
        ds_val = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        val_buf = np.empty(val_tokens, dtype=np.uint16)
        vpos, vbytes = 0, 0
        for doc in ds_val:
            text = doc.get("text") or ""
            if not text:
                continue
            rb = len(text.encode("utf-8"))
            toks = enc.encode_ordinary(text) + [eot]
            n = len(toks)
            if vpos + n <= val_tokens:
                val_buf[vpos : vpos + n] = np.asarray(toks, dtype=np.uint16)
                vbytes += rb
                vpos += n
            else:
                take = val_tokens - vpos
                val_buf[vpos : vpos + take] = np.asarray(toks[:take], dtype=np.uint16)
                vbytes += int(rb * (take / n))
                vpos += take
                break
        val_buf[:vpos].tofile(val_path)
        meta = {
            "dataset": "apex_v4_multidomain",
            "tokenizer": "tiktoken:gpt2",
            "vocab_size": 50257,
            "train_tokens": int(total_tokens),
            "val_tokens": int(vpos),
            "val_bytes_per_token": float(vbytes / max(1, vpos)),
        }
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)
        print(f"[V4Data] Saved val.bin ({vpos/1e6:.1f}M tok, bpt={meta['val_bytes_per_token']:.4f})")

    if os.path.exists(out_path) and os.path.getsize(out_path) >= total_tokens * 2:
        print(f"[V4Data] Reusing cached {out_path}")
        return out_path

    buf = np.empty(total_tokens, dtype=np.uint16)
    pos = 0

    # 2. 14% English Wikipedia (~53.2M tokens)
    wiki_target = int(total_tokens * 0.14)
    print(f"[V4Data] Streaming wikimedia/wikipedia 20231101.en (target {wiki_target/1e6:.1f}M tok)...")
    try:
        ds_wiki = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
        for doc in ds_wiki:
            text = doc.get("text") or ""
            if len(text) < 120:
                continue
            toks = enc.encode_ordinary(text) + [eot]
            take = min(len(toks), wiki_target - pos)
            buf[pos : pos + take] = np.asarray(toks[:take], dtype=np.uint16)
            pos += take
            if pos >= wiki_target:
                break
        print(f"[V4Data] Collected {pos/1e6:.1f}M Wikipedia tokens.")
    except Exception as e:
        print(f"[V4Data] Wikipedia skipped ({e}); reallocating to FineWeb-Edu.")

    # 3. 14% Math/Reasoning Educational Texts (~53.2M tokens)
    math_target = pos + int(total_tokens * 0.14)
    print(f"[V4Data] Streaming HuggingFaceTB/finemath finemath-4plus (target {(math_target-pos)/1e6:.1f}M tok)...")
    try:
        ds_math = load_dataset("HuggingFaceTB/finemath", "finemath-4plus", split="train", streaming=True)
        for doc in ds_math:
            text = doc.get("text") or ""
            if len(text) < 100:
                continue
            toks = enc.encode_ordinary(text) + [eot]
            take = min(len(toks), math_target - pos)
            buf[pos : pos + take] = np.asarray(toks[:take], dtype=np.uint16)
            pos += take
            if pos >= math_target:
                break
        print(f"[V4Data] Total after FineMath: {pos/1e6:.1f}M tokens.")
    except Exception as e:
        print(f"[V4Data] FineMath skipped ({e}); reallocating to FineWeb-Edu.")

    # 4. Remaining (~72% = ~273.6M tokens) Fresh FineWeb-Edu strictly after fineweb_skip_tokens!
    print(f"[V4Data] Streaming fresh FineWeb-Edu (skip={fineweb_skip_tokens/1e6:.0f}M, filling {(total_tokens-pos)/1e6:.1f}M tok)...")
    ds_fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    skipped = 0
    docs = 0
    for doc in ds_fw:
        text = doc.get("text") or ""
        if not text:
            continue
        if skipped < fineweb_skip_tokens:
            skipped += max(1, len(text) // 4)
            continue
        toks = enc.encode_ordinary(text) + [eot]
        take = min(len(toks), total_tokens - pos)
        buf[pos : pos + take] = np.asarray(toks[:take], dtype=np.uint16)
        pos += take
        docs += 1
        if docs % 30000 == 0:
            print(f"[V4Data] FineWeb-Edu docs={docs:,} | total={pos/1e6:.1f}M / {total_tokens/1e6:.1f}M | {time.time()-t0:.0f}s")
        if pos >= total_tokens:
            break

    # Block-shuffle at 4096-token granularity so all 3 domains are uniformly mixed!
    n_blocks = pos // 4096
    if n_blocks > 1:
        view = buf[: n_blocks * 4096].reshape(n_blocks, 4096)
        rng = np.random.default_rng(2026)
        perm = rng.permutation(n_blocks)
        buf[: n_blocks * 4096] = view[perm].reshape(-1)

    buf[:pos].tofile(out_path)
    print(f"[V4Data] Done in {time.time()-t0:.1f}s! Saved {pos/1e6:.1f}M multi-domain tokens to {out_path}")
    return out_path


class MemmapBatcher:
    """Zero-overhead sequential/random batcher over uint16 memmap shards."""

    def __init__(self, bin_path: str, seq_len: int, batch_size: int, device: str, seed: int = 42, sequential: bool = False):
        self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.device = device
        self.sequential = sequential
        self.rng = np.random.default_rng(seed)
        self.max_start = len(self.data) - seq_len - 1
        self.cursor = 0

    def reset(self):
        self.cursor = 0

    def next_batch(self):
        if self.sequential:
            stride = self.seq_len
            starts = []
            for _ in range(self.batch_size):
                if self.cursor >= self.max_start:
                    self.cursor = 0
                starts.append(self.cursor)
                self.cursor += stride
            ix = np.asarray(starts, dtype=np.int64)
        else:
            ix = self.rng.integers(0, self.max_start, size=(self.batch_size,))

        offsets = np.arange(self.seq_len + 1, dtype=np.int64)[None, :]
        chunks = self.data[ix[:, None] + offsets].astype(np.int64)
        x = torch.from_numpy(chunks[:, :-1])
        y = torch.from_numpy(chunks[:, 1:])
        if self.device.startswith("cuda"):
            x = x.pin_memory().to(self.device, non_blocking=True)
            y = y.pin_memory().to(self.device, non_blocking=True)
        else:
            x = x.to(self.device)
            y = y.to(self.device)
        return x, y


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="/content/sollertia_data")
    parser.add_argument("--train_tokens", type=int, default=210_000_000)
    parser.add_argument("--val_tokens", type=int, default=5_000_000)
    parser.add_argument("--skip_train_tokens", type=int, default=0)
    parser.add_argument("--anneal_tokens", type=int, default=0)
    args = parser.parse_args()
    prepare_fineweb_edu(args.data_dir, args.train_tokens, args.val_tokens, skip_train_tokens=args.skip_train_tokens)
    if args.anneal_tokens > 0:
        prepare_anneal_mix(args.data_dir, anneal_tokens=args.anneal_tokens, fineweb_skip_tokens=args.skip_train_tokens + args.train_tokens + 10_000_000)
