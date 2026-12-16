#!/usr/bin/env python3
"""Interleave the general corpus with your own writing.

Fine-tuning afterwards at a high learning rate wrecks the general distribution,
so instead we splice personal text into the training stream: 15% of the tokens,
spread evenly. The LM then learns your vocabulary and phrasing without forgetting
how English works.
"""
import argparse, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--general", default=os.path.join(DATA, "train.bin"))
    ap.add_argument("--personal", default=os.path.join(DATA, "personal.bin"))
    ap.add_argument("--out", default=os.path.join(DATA, "train_mix.bin"))
    ap.add_argument("--chunk", type=int, default=1 << 20, help="tokens per splice")
    ap.add_argument("--ratio", type=float, default=0.15)
    args = ap.parse_args()

    g = np.memmap(args.general, dtype=np.uint16, mode="r")
    p = np.memmap(args.personal, dtype=np.uint16, mode="r")

    per = int(args.chunk / args.ratio)  # general tokens per personal chunk
    out = []
    gp = pp = 0
    while gp < len(g):
        out.append(np.array(g[gp : gp + per]))
        gp += per
        if pp < len(p):
            out.append(np.array(p[pp : pp + args.chunk]))
            pp += args.chunk
    mix = np.concatenate(out)
    mix.tofile(args.out)
    print(f"{args.out}: {len(mix)/1e6:.1f}M tokens ({pp/len(mix)*100:.1f}% personal)")


if __name__ == "__main__":
    main()
