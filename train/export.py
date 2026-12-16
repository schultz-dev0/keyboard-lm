#!/usr/bin/env python3
"""Quantise the trained model to int8 and emit C tables for the RP2040.

Layout notes (RP2040 has no FPU, so everything runs in int):
  emb tables   : int8, one scale per table, rescaled into activation units on lookup
  fc1, fc2     : int8 weights, ONE SCALE PER OUTPUT NEURON (exact, because each
                 output has its own accumulator before the shared activation scale)
  fc3          : int8 weights, one scale for the whole layer (logits must be
                 comparable to each other to pick top-3)
"""
import argparse, json, os, struct, sys

import numpy as np
import torch

from model import WordLM

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "firmware")


def q8(x, scale):
    return np.clip(np.round(x / scale), -127, 127).astype(np.int8)


def row_scales(w):
    return np.abs(w).max(axis=1) / 127.0


def calibrate(model, tokens, ctx_len, n=20000, seed=0):
    """Max |activation| at each stage, at the 99.9th percentile."""
    rng = np.random.default_rng(seed)
    n_win = len(tokens) - ctx_len - 1
    starts = rng.integers(0, n_win, size=n)
    ctx = torch.from_numpy(
        np.stack([tokens[s : s + ctx_len] for s in starts]).astype(np.int64)
    )
    with torch.no_grad():
        e = model.emb(ctx).flatten(1)
        h = torch.relu(model.fc1(e))
        b = torch.relu(model.fc2(h))
    out = []
    for name, t in (("emb", e), ("h", h), ("b", b)):
        a = t.numpy().ravel()
        # same convention as the weights: scale = max_abs / 127
        out.append(float(np.percentile(np.abs(a), 99.9) / 127.0))
    return out


def emit_int8(f, name, arr):
    f.write(f"const int8_t {name}[{arr.size}] = {{\n")
    flat = arr.ravel()
    for i in range(0, flat.size, 32):
        f.write(",".join(str(int(v)) for v in flat[i : i + 32]) + ",\n")
    f.write("};\n\n")


def emit_int32(f, name, arr, ctype="int32_t"):
    f.write(f"const {ctype} {name}[{arr.size}] = {{\n")
    flat = arr.ravel()
    for i in range(0, flat.size, 16):
        f.write(",".join(str(int(v)) for v in flat[i : i + 16]) + ",\n")
    f.write("};\n\n")


def emit_int16(f, name, arr, ctype="uint16_t"):
    f.write(f"const {ctype} {name}[{arr.size}] = {{\n")
    for i in range(0, arr.size, 32):
        f.write(",".join(str(int(v)) for v in arr[i : i + 32]) + ",\n")
    f.write("};\n\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(DATA, "model.pt"))
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    ck = torch.load(args.model, map_location="cpu", weights_only=False)
    cfg, vocab = ck["cfg"], ck["vocab"]
    model = WordLM(len(vocab), cfg["emb"], cfg["hid"], cfg["bott"], cfg["ctx"])
    model.load_state_dict(ck["state"])
    model.eval()

    val = np.memmap(os.path.join(DATA, "val.bin"), dtype=np.uint16, mode="r")
    A1, A2, A3 = calibrate(model, val, cfg["ctx"])
    print(f"activation scales: emb {A1:.4f} h {A2:.4f} b {A3:.4f}")

    sd = {k: v.detach().numpy() for k, v in model.state_dict().items()}
    V, E = sd["emb.weight"].shape

    # ---- weights (independent of how the embedding table is stored) ---------
    w1, b1 = sd["fc1.weight"], sd["fc1.bias"]
    s1 = row_scales(w1)
    q_w1 = q8(w1, s1[:, None])
    q_b1 = np.round(b1 / (s1 * A1)).astype(np.int32)
    m1 = np.round(s1 * A1 / A2 * 65536).astype(np.int32)  # Q16

    w2, b2 = sd["fc2.weight"], sd["fc2.bias"]
    s2 = row_scales(w2)
    q_w2 = q8(w2, s2[:, None])
    q_b2 = np.round(b2 / (s2 * A2)).astype(np.int32)
    m2 = np.round(s2 * A2 / A3 * 65536).astype(np.int32)

    w3, b3 = sd["fc3.weight"], sd["fc3.bias"]
    s3 = float(np.abs(w3).max() / 127.0)
    q_w3 = q8(w3, s3)
    q_b3 = np.round(b3 / (s3 * A3)).astype(np.int32)

    # ---- fixed-point simulation: exactly what pred.c does -------------------
    def i8(x):
        return np.clip(x, -127, 127).astype(np.int8)

    st = np.memmap(os.path.join(DATA, "val.bin"), dtype=np.uint16, mode="r")
    CTX = cfg["ctx"]
    ctx_np = np.stack([st[1000 + i : 1000 + i + CTX] for i in range(4000)]).astype(np.int64)
    target = st[1000 + CTX : 1000 + CTX + len(ctx_np)].astype(np.int64)
    with torch.no_grad():
        ref = model(torch.from_numpy(ctx_np)).numpy()

    def quantise_emb(mode):
        """Two ways to spend int8 on the embedding table; we measure both."""
        emb = sd["emb.weight"]
        if mode == "act":       # units of A1: full range for the words that occur
            return q8(emb, A1), 1 << 16
        scale = max(np.abs(emb).max() / 127.0, 1e-8)   # global max, then rescaled
        return q8(emb, scale), int(round(scale / A1 * 65536))

    def sim(q_emb, emb_mul):
        x = i8((q_emb[ctx_np].reshape(len(ctx_np), -1).astype(np.int64) * emb_mul + (1 << 15)) >> 16)
        acc1 = x.astype(np.int64) @ q_w1.T.astype(np.int64) + q_b1.astype(np.int64)
        h = i8(np.maximum(0, (acc1 * m1.astype(np.int64) + (1 << 15)) >> 16))
        acc2 = h.astype(np.int64) @ q_w2.T.astype(np.int64) + q_b2.astype(np.int64)
        b = i8(np.maximum(0, (acc2 * m2.astype(np.int64) + (1 << 15)) >> 16))
        return b.astype(np.int64) @ q_w3.T.astype(np.int64) + q_b3.astype(np.int64)

    def top3_of(logits):
        """Same rule as the device: highest logit first, and on an exact tie the
        *lower* id wins (pred.c compares with a strict >). np.argsort would break
        ties arbitrarily and make the reference disagree with itself."""
        idx = np.arange(logits.shape[1])
        return np.stack([np.lexsort((idx, -row))[:3] for row in logits])

    def quality(logits):
        top3 = top3_of(logits)
        t1 = (top3[:, 0] == target).mean()
        t3 = (top3 == target[:, None]).any(axis=1).mean()
        return t1 * 100, t3 * 100

    f1, f3 = quality(ref)
    print(f"fp32 model          top1 {f1:.2f}%  top3 {f3:.2f}%  (n={len(target)})")

    best = None
    for mode in ("act", "global"):
        q_emb, emb_mul = quantise_emb(mode)
        acc3 = sim(q_emb, emb_mul)
        i1, i3 = quality(acc3)
        print(f"int8, emb={mode:<6}  top1 {i1:.2f}%  top3 {i3:.2f}%   ({i1-f1:+.2f} / {i3-f3:+.2f} vs fp32)")
        if best is None or i1 > best[1]:
            best = (mode, i1, q_emb, emb_mul, acc3, i3)

    mode, i1, q_emb, emb_mul, acc3, i3 = best
    print(f"using emb={mode}")
    if i1 < f1 - 1.0:
        print("WARNING: quantisation is losing real accuracy", file=sys.stderr)
    if mode == "act":
        print(f"embeddings clipped at {float((np.abs(sd['emb.weight']) > 127.0 * A1).mean())*100:.2f}% of the table")

    got_top = top3_of(acc3[:, 2:]) + 2   # never <unk>/<eos>

    # reference for the on-device kernel: the simulated fixed-point top-3
    tdir = os.path.join(HERE, "..", "test")
    os.makedirs(tdir, exist_ok=True)
    with open(os.path.join(tdir, "ref.bin"), "wb") as f:
        f.write(struct.pack("<I", len(ctx_np)))
        for c, t in zip(ctx_np, got_top):
            f.write(struct.pack("<" + "H" * CTX + "HHH", *c, t[0], t[1], t[2]))

    # ---- dictionary ----------------------------------------------------------
    with open(os.path.join(DATA, "dict.bin"), "rb") as f:
        n = struct.unpack("<I", f.read(4))[0]
        offsets = struct.unpack(f"<{n}I", f.read(4 * n))
        rank_to_sorted = struct.unpack(f"<{n}H", f.read(2 * n))
        blob = f.read()
    # blob stores length-prefixed words
    strs = []
    for o in offsets:
        ln = blob[o]
        strs.append(blob[o + 1 : o + 1 + ln].decode())
    assert all(len(s) > 0 for s in strs)

    sorted_to_rank = [0] * n
    for rank, sorted_pos in enumerate(rank_to_sorted):
        sorted_to_rank[sorted_pos] = rank

    # There are TWO independent orderings and they must not be confused:
    #   * the model vocabulary, ordered by general frequency (vocab.json)
    #   * the completion dictionary, ordered by frequency with personal words
    #     weighted 4x, so e.g. "pytorch" outranks "pythons"
    # A dictionary rank is therefore not a vocabulary id. Translate explicitly.
    word_to_vocab = {w: i for i, w in enumerate(vocab)}
    sorted_to_vocab = [word_to_vocab.get(w, 0) for w in strs]      # 0 == <unk>
    pos_of = {w: i for i, w in enumerate(strs)}
    vocab_to_sorted = [pos_of.get(vocab[v], 0xFFFF) for v in range(V)]

    missing = [vocab[v] for v in range(2, V) if vocab_to_sorted[v] == 0xFFFF]
    if missing:
        print(f"WARNING: {len(missing)} vocab words absent from the dictionary, "
              f"e.g. {missing[:5]}", file=sys.stderr)
    assert len(sorted_to_vocab) == n and len(vocab_to_sorted) == V

    # ---- next-letter tables ----------------------------------------------------
    # The firmware turns "what word comes next" into "which key comes next" by
    # summing word probabilities over dictionary ranges (the dictionary is
    # sorted, so every prefix is a contiguous range). Two kinds of word:
    #   vocab words   : probability straight from the network's softmax
    #   other words   : P(<unk>) spread by a Zipf weight 1/(rank+1)
    # Both become range sums: cumulative arrays make any prefix O(log n).
    ZIPF = 1 << 20

    def zipf(rank):
        return int(round(ZIPF / (rank + 1)))

    def junk(w):  # tokeniser leftovers like "s" from "1990s"
        return len(w) == 1 and w not in ("a", "i")

    cum_nv = [0]
    for pos in range(n):
        nonvocab = sorted_to_vocab[pos] == 0
        cum_nv.append(cum_nv[-1] + (zipf(sorted_to_rank[pos]) if nonvocab else 0))
    vs = sorted(
        (vocab_to_sorted[v], v)
        for v in range(2, V)
        if vocab_to_sorted[v] != 0xFFFF and not junk(vocab[v])
    )
    vs_pos = [p for p, _ in vs]
    vs_id = [v for _, v in vs]
    cumz_vs = [0]
    for p in vs_pos:
        cumz_vs.append(cumz_vs[-1] + zipf(sorted_to_rank[p]))
    assert cum_nv[-1] < 2**32 and cumz_vs[-1] < 2**32
    # softmax in base 2: exponent (1/256 bit) = (max_logit - acc) * LOGIT_Q8 >> 16
    logit_q8 = int(round(s3 * A3 * np.log2(np.e) * 256 * 65536))
    exp2_q15 = [int(round(32768 * 2 ** (-i / 256))) for i in range(256)]
    print(f"letter tables: {len(vs)} vocab words in prefix order, logit_q8={logit_q8}")

    new_off, chars = [], bytearray()
    for s in strs:
        new_off.append(len(chars))
        chars += s.encode() + b"\x00"
    offsets = new_off

    os.makedirs(args.out, exist_ok=True)
    hdr = os.path.join(args.out, "pred_model.h")
    with open(hdr, "w") as f:
        f.write(
            "// generated by train/export.py - do not edit\n#pragma once\n#include <stdint.h>\n\n"
            f"#define PRED_VOCAB {V}\n#define PRED_EMB {E}\n#define PRED_CTX {cfg['ctx']}\n#define PRED_HID {len(s1)}\n"
            f"#define PRED_BOTT {len(s2)}\n#define PRED_DICT {n}\n"
            "#define PRED_UNK 0\n#define PRED_EOS 1\n\n"
            "extern const int8_t  pred_emb[PRED_VOCAB * PRED_EMB];\n"
            "extern const int32_t pred_emb_mul;\n"
            "extern const int8_t  pred_w1[PRED_HID * PRED_CTX * PRED_EMB];\n"
            "extern const int32_t pred_b1[PRED_HID];\n"
            "extern const int32_t pred_m1[PRED_HID];\n"
            "extern const int8_t  pred_w2[PRED_BOTT * PRED_HID];\n"
            "extern const int32_t pred_b2[PRED_BOTT];\n"
            "extern const int32_t pred_m2[PRED_BOTT];\n"
            "extern const int8_t  pred_w3[PRED_VOCAB * PRED_BOTT];\n"
            "extern const int32_t pred_b3[PRED_VOCAB];\n\n"
            "extern const uint32_t pred_dict_off[PRED_DICT];\n"
            "extern const uint16_t pred_dict_sorted_to_rank[PRED_DICT];\n"
            "extern const uint16_t pred_dict_sorted_to_vocab[PRED_DICT];\n"
            "extern const uint16_t pred_vocab_to_sorted[PRED_VOCAB];\n"
            "extern const char     pred_dict_blob[];\n\n"
            f"#define PRED_VS_N {len(vs)}\n"
            f"#define PRED_ZIPF_ONE {ZIPF}\n"
            f"#define PRED_LOGIT_Q8 {logit_q8}\n"
            "extern const uint16_t pred_vs_pos[PRED_VS_N];\n"
            "extern const uint16_t pred_vs_id[PRED_VS_N];\n"
            "extern const uint32_t pred_cumz_vs[PRED_VS_N + 1];\n"
            "extern const uint32_t pred_cum_nv[PRED_DICT + 1];\n"
            "extern const uint16_t pred_exp2_q15[256];\n"
        )
    with open(os.path.join(args.out, "pred_model.c"), "w") as f:
        f.write('// generated by train/export.py - do not edit\n#include "pred_model.h"\n\n')
        emit_int8(f, "pred_emb", q_emb)
        f.write(f"const int32_t pred_emb_mul = {emb_mul};\n\n")
        emit_int8(f, "pred_w1", q_w1)
        emit_int32(f, "pred_b1", q_b1)
        emit_int32(f, "pred_m1", m1)
        emit_int8(f, "pred_w2", q_w2)
        emit_int32(f, "pred_b2", q_b2)
        emit_int32(f, "pred_m2", m2)
        emit_int8(f, "pred_w3", q_w3)
        emit_int32(f, "pred_b3", q_b3)
        emit_int32(f, "pred_dict_off", np.array(offsets, dtype=np.int64), ctype="uint32_t")
        emit_int16(f, "pred_dict_sorted_to_rank", np.array(sorted_to_rank, dtype=np.uint16))
        emit_int16(f, "pred_dict_sorted_to_vocab", np.array(sorted_to_vocab, dtype=np.uint16))
        emit_int16(f, "pred_vocab_to_sorted", np.array(vocab_to_sorted, dtype=np.uint16))
        emit_int16(f, "pred_vs_pos", np.array(vs_pos, dtype=np.uint16))
        emit_int16(f, "pred_vs_id", np.array(vs_id, dtype=np.uint16))
        emit_int32(f, "pred_cumz_vs", np.array(cumz_vs, dtype=np.int64), ctype="uint32_t")
        emit_int32(f, "pred_cum_nv", np.array(cum_nv, dtype=np.int64), ctype="uint32_t")
        emit_int16(f, "pred_exp2_q15", np.array(exp2_q15, dtype=np.uint16))
        f.write("const char pred_dict_blob[] = {\n")
        f.write(",".join(str(b) for b in chars) + ",\n};\n")
    print(f"wrote {hdr} and pred_model.c")

    params = V * E + len(s1) * cfg['ctx'] * E + len(s2) * len(s1) + V * len(s2)
    print(f"model params: {params:,}  int8 flash: {params/1024:.0f} KB")
    print(f"dict: {n} words, blob {len(chars)/1024:.0f} KB")

    json.dump(
        {
            "vocab": V, "emb": E, "hid": len(s1), "bott": len(s2), "dict": n,
            "params": params, "A1": float(A1), "A2": float(A2), "A3": float(A3),
            "scale_emb": float(1.0), "emb_mul": int(emb_mul), "scale_w3": float(s3),
        },
        open(os.path.join(args.out, "pred_model.json"), "w"), indent=2,
    )


if __name__ == "__main__":
    main()
