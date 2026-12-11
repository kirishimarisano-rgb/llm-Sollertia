"""
CPU-RAM Zero-Parameter N-gram Hint Corpus (NanoGPT Speedrun PR #380 style).
- Stores ONLY integer token IDs & counts in compact NumPy hash tables (zero GPU weights).
- Fixed exact per-slot count aggregation within chunks (no intra-chunk overwrite bug!).
- Supports save/load (.npz) for fast laptop inference on 32GB RAM + 4GB Quadro T1000.
"""

import time
import numpy as np


class NgramHintIndex:
    """Fast vectorized NumPy N-gram (2-gram, 3-gram, 4-gram) top-1 next-token hint table."""

    def __init__(self, table_bits: int = 21):
        # 2^21 = 2,097,152 slots per order (~25 MB per order in RAM, ~75 MB total)
        self.table_bits = table_bits
        self.size = 1 << table_bits
        self.mask = np.uint64(self.size - 1)
        self.keys = {}
        self.next_tok = {}
        self.counts = {}
        for n in (2, 3, 4):
            self.keys[n] = np.zeros(self.size, dtype=np.uint32)
            self.next_tok[n] = np.zeros(self.size, dtype=np.uint16)
            self.counts[n] = np.zeros(self.size, dtype=np.uint16)

    @staticmethod
    def _hash_ngrams(arr: np.ndarray, n: int):
        """Compute fast 64-bit hashes for all n-grams ending at position t (predicting t+1)."""
        a = arr.astype(np.uint64)
        if n == 2:
            h = (a[1:-1] * np.uint64(1000003)) ^ (a[:-2] * np.uint64(2654435761))
            nxt = arr[2:]
        elif n == 3:
            h = (
                (a[2:-1] * np.uint64(1000003))
                ^ (a[1:-2] * np.uint64(2654435761))
                ^ (a[:-3] * np.uint64(1597334677))
            )
            nxt = arr[3:]
        elif n == 4:
            h = (
                (a[3:-1] * np.uint64(1000003))
                ^ (a[2:-2] * np.uint64(2654435761))
                ^ (a[1:-3] * np.uint64(1597334677))
                ^ (a[:-4] * np.uint64(3266489917))
            )
            nxt = arr[4:]
        else:
            raise ValueError(n)
        # Mix bits (Murmur-style finalizer)
        h ^= h >> np.uint64(33)
        h *= np.uint64(0xFF51AFD7ED558CCD)
        h ^= h >> np.uint64(33)
        return h, nxt

    @staticmethod
    def _apply_slot_updates(keys_tbl, tok_tbl, cnt_tbl, slots, tags, nxt):
        """
        Exact per-slot aggregation within a chunk:
        1. Collapse duplicate (slot, tag, nxt) events with exact counts m.
        2. Fast vectorized path for non-colliding slots; exact Boyer-Moore majority
           update for any slots that have multiple distinct (tag, nxt) pairs in the chunk.
        """
        if len(slots) == 0:
            return

        # Pack (tag:32, nxt:16) into a single uint64 paired with slot for fast grouping
        # Actually sort by (slot, tag, nxt) using lexsort
        order = np.lexsort((nxt, tags, slots))
        s_s = slots[order]
        t_s = tags[order]
        x_s = nxt[order]

        # Run-length encode identical (slot, tag, nxt) triples
        change = np.empty(len(s_s), dtype=np.bool_)
        change[0] = True
        change[1:] = (s_s[1:] != s_s[:-1]) | (t_s[1:] != t_s[:-1]) | (x_s[1:] != x_s[:-1])
        run_starts = np.flatnonzero(change)
        run_counts = np.diff(np.append(run_starts, len(s_s))).astype(np.int32)

        u_slots = s_s[run_starts]
        u_tags = t_s[run_starts]
        u_nxt = x_s[run_starts]

        # Identify slots appearing only once among unique (slot, tag, nxt) runs (fast vectorized path)
        slot_dup = np.zeros(len(u_slots), dtype=np.bool_)
        if len(u_slots) > 1:
            same_slot = u_slots[1:] == u_slots[:-1]
            slot_dup[1:] |= same_slot
            slot_dup[:-1] |= same_slot

        # 1. Vectorized exact update for non-colliding slots
        single = ~slot_dup
        if single.any():
            sl = u_slots[single]
            tg = u_tags[single]
            nx = u_nxt[single]
            mc = run_counts[single]

            cur_t = keys_tbl[sl]
            cur_x = tok_tbl[sl]
            cur_c = cnt_tbl[sl].astype(np.int32)

            same = (cur_t == tg) & (cur_x == nx)
            if same.any():
                cnt_tbl[sl[same]] = np.minimum(cur_c[same] + mc[same], 65535).astype(np.uint16)

            diff = ~same
            if diff.any():
                sl_d, tg_d, nx_d, mc_d, cc_d = sl[diff], tg[diff], nx[diff], mc[diff], cur_c[diff]
                take = mc_d > cc_d
                if take.any():
                    keys_tbl[sl_d[take]] = tg_d[take]
                    tok_tbl[sl_d[take]] = nx_d[take]
                    cnt_tbl[sl_d[take]] = np.minimum(mc_d[take] - cc_d[take], 65535).astype(np.uint16)
                keep = ~take
                if keep.any():
                    cnt_tbl[sl_d[keep]] = np.maximum(cc_d[keep] - mc_d[keep], 0).astype(np.uint16)
                    zeroed = (cc_d[keep] - mc_d[keep]) == 0
                    if zeroed.any():
                        keys_tbl[sl_d[keep][zeroed]] = 0

        # 2. Exact sequential Boyer-Moore majority update for colliding slots in this chunk
        if slot_dup.any():
            dup_idx = np.flatnonzero(slot_dup)
            for idx in dup_idx:
                sl = int(u_slots[idx])
                tg = int(u_tags[idx])
                nx = int(u_nxt[idx])
                mc = int(run_counts[idx])
                cur_c = int(cnt_tbl[sl])
                if cur_c > 0 and int(keys_tbl[sl]) == tg and int(tok_tbl[sl]) == nx:
                    cnt_tbl[sl] = min(cur_c + mc, 65535)
                elif mc > cur_c:
                    keys_tbl[sl] = tg
                    tok_tbl[sl] = nx
                    cnt_tbl[sl] = min(mc - cur_c, 65535)
                else:
                    rem = cur_c - mc
                    cnt_tbl[sl] = rem
                    if rem == 0:
                        keys_tbl[sl] = 0

    def build_from_tokens(self, tokens: np.ndarray, chunk_size: int = 2_000_000):
        """
        Populate 2/3/4-gram tables with exact per-slot count aggregation & Boyer-Moore
        majority streaming (no intra-chunk overwrite bug!).
        """
        t0 = time.time()
        N = len(tokens)
        for n in (2, 3, 4):
            keys_tbl = self.keys[n]
            tok_tbl = self.next_tok[n]
            cnt_tbl = self.counts[n]

            for start in range(0, N - n, chunk_size):
                end = min(N, start + chunk_size + n)
                chunk = tokens[start:end]
                if len(chunk) <= n:
                    break
                h, nxt = self._hash_ngrams(chunk, n)
                slots = (h & self.mask).astype(np.int64)
                tags = ((h >> np.uint64(32)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
                tags[tags == 0] = 1  # Reserve 0 for empty slot
                self._apply_slot_updates(keys_tbl, tok_tbl, cnt_tbl, slots, tags, nxt)

        occ = {n: round(float((self.keys[n] != 0).mean()) * 100, 1) for n in (2, 3, 4)}
        print(f"[HintIndex] Built from {N/1e6:.1f}M tokens in {time.time()-t0:.1f}s | slot occupancy: {occ}%")
        return self

    def save(self, path: str):
        """Save compact integer hint tables to .npz for instant laptop loading."""
        np.savez(
            path,
            table_bits=np.array([self.table_bits], dtype=np.int32),
            keys_2=self.keys[2], next_2=self.next_tok[2], cnt_2=self.counts[2],
            keys_3=self.keys[3], next_3=self.next_tok[3], cnt_3=self.counts[3],
            keys_4=self.keys[4], next_4=self.next_tok[4], cnt_4=self.counts[4],
        )

    @classmethod
    def load(cls, path: str) -> "NgramHintIndex":
        data = np.load(path)
        obj = cls(table_bits=int(data["table_bits"][0]))
        for n in (2, 3, 4):
            obj.keys[n] = data[f"keys_{n}"]
            obj.next_tok[n] = data[f"next_{n}"]
            obj.counts[n] = data[f"cnt_{n}"]
        return obj

    def query_batch(self, x_np: np.ndarray):
        """
        Query longest matching N-gram (4 -> 3 -> 2) for a batch x_np of shape (B, T) int64/uint16.
        Returns:
          hint_id: (B, T) int64 (0 if no hit)
          hint_len: (B, T) float32 normalized match order (0.0, 0.5, 0.75, 1.0)
          hint_log_cnt: (B, T) float32 log1p(count) / 10.0
        """
        B, T = x_np.shape
        hint_id = np.zeros((B, T), dtype=np.int64)
        hint_len = np.zeros((B, T), dtype=np.float32)
        hint_cnt = np.zeros((B, T), dtype=np.float32)

        a = x_np.astype(np.uint64)
        for n, norm_len in ((2, 0.5), (3, 0.75), (4, 1.0)):
            if T < n:
                continue
            if n == 2:
                h = (a[:, 1:] * np.uint64(1000003)) ^ (a[:, :-1] * np.uint64(2654435761))
                col_start = 1
            elif n == 3:
                h = (
                    (a[:, 2:] * np.uint64(1000003))
                    ^ (a[:, 1:-1] * np.uint64(2654435761))
                    ^ (a[:, :-2] * np.uint64(1597334677))
                )
                col_start = 2
            else:
                h = (
                    (a[:, 3:] * np.uint64(1000003))
                    ^ (a[:, 2:-1] * np.uint64(2654435761))
                    ^ (a[:, 1:-2] * np.uint64(1597334677))
                    ^ (a[:, :-3] * np.uint64(3266489917))
                )
                col_start = 3

            h ^= h >> np.uint64(33)
            h *= np.uint64(0xFF51AFD7ED558CCD)
            h ^= h >> np.uint64(33)

            slots = (h & self.mask).astype(np.int64)
            tags = ((h >> np.uint64(32)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
            tags[tags == 0] = 1

            hit = (self.keys[n][slots] == tags) & (self.counts[n][slots] >= 1)
            if hit.any():
                sub_id = hint_id[:, col_start:]
                sub_len = hint_len[:, col_start:]
                sub_cnt = hint_cnt[:, col_start:]
                sub_id[hit] = self.next_tok[n][slots[hit]]
                sub_len[hit] = norm_len
                sub_cnt[hit] = np.log1p(self.counts[n][slots[hit]].astype(np.float32)) / 10.0

        return hint_id, hint_len, hint_cnt
