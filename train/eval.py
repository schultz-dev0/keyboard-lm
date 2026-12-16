#!/usr/bin/env python3
"""Measure what the thing is actually worth: keystroke savings.

For every word in held-out text, count how many characters the user has to type
with the predictor versus without it. Two strategies, best one wins per word:
  - accept a whole predicted word after the previous word (1 keystroke)
  - accept a dictionary completion once the prefix is >= 3 letters
"""
import argparse, json, os, struct, sys
from bisect import bisect_left

import numpy as np
import torch

from model import WordLM

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")


def load_dict(path):
    with open(path, "rb") as f:
        n = struct.unpack("<I", f.read(4))[0]
        off = struct.unpack(f"<{n}I", f.read(4 * n))
        rank_to_sorted = struct.unpack(f"<{n}H", f.read(2 * n))
        blob = f.read()
    words = []
    for o in off:
        ln = blob[o]
        words.append(blob[o + 1 : o + 1 + ln].decode())
    sorted_to_rank = [0] * n
    for rank, sp in enumerate(rank_to_sorted):
        sorted_to_rank[sp] = rank
    return words, sorted_to_rank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(DATA, "model.pt"))
    ap.add_argument("--stream", default=os.path.join(DATA, "val.bin"))
    ap.add_argument("--limit", type=int, default=200000)
    args = ap.parse_args()

    ck = torch.load(args.model, map_location="cpu", weights_only=False)
    cfg, vocab = ck["cfg"], ck["vocab"]
    ctxn = cfg["ctx"]
    model = WordLM(len(vocab), cfg["emb"], cfg["hid"], cfg["bott"], ctxn)
    model.load_state_dict(ck["state"])
    model.eval()

    words, sorted_to_rank = load_dict(os.path.join(DATA, "dict.bin"))
    toks = np.memmap(args.stream, dtype=np.uint16, mode="r")[: args.limit + ctxn + 1]

    # score every position in one batched forward pass
    ctx = np.stack([toks[i : i + ctxn] for i in range(len(toks) - ctxn)]).astype(np.int64)
    with torch.no_grad():
        logits = model(torch.from_numpy(ctx))
        pred3 = logits.topk(3, dim=1).indices.numpy()
    nxt = toks[ctxn:]

    rank_word = [""] * len(words)
    for sp, rank in enumerate(sorted_to_rank):
        rank_word[rank] = words[sp]

    typed = saved = 0
    hits_next = hits_prefix = 0
    n_words = 0
    MIN_PREFIX = 3

    for i in range(len(nxt)):
        wid = int(nxt[i])
        if wid < 2:            # <unk> / <eos>: nothing to type, nothing to save
            continue
        word = vocab[wid]
        n_words += 1
        typed += len(word) + 1  # word + space

        best = 0
        # strategy 1: the whole word was offered
        if wid in pred3[i]:
            best = len(word) + 1 - 1
            hits_next += 1

        # strategy 2: dictionary completion from a prefix
        for plen in range(MIN_PREFIX, min(len(word), 12)):
            prefix = word[:plen]
            j = bisect_left(words, prefix)
            ranks = []
            k = j
            while k < len(words) and words[k].startswith(prefix) and len(ranks) < 400:
                if words[k] != prefix:
                    ranks.append(sorted_to_rank[k])
                k += 1
            if not ranks:
                continue
            top = sorted(ranks)[:3]
            if any(rank_word[r] == word for r in top):
                best = max(best, len(word) - plen + 1)
                hits_prefix += 1
                break

        saved += best

    print(f"words: {n_words:,}   typed: {typed:,} chars")
    print(f"next-word offers hit {hits_next/n_words*100:.1f}%   prefix-completion hit {hits_prefix/n_words*100:.1f}%")
    print(f"keystroke savings: {saved/typed*100:.1f}%")


if __name__ == "__main__":
    main()
