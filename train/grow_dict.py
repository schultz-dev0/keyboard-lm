#!/usr/bin/env python3
"""Make sure every word the model can predict is also in the dictionary.

prepare.py drops length-1 tokens from the completion dictionary to keep junk
out, which also throws away "a" and "i" -- two of the most likely words in
English. A word the network predicts but cannot map back to text is dead weight:
word_for_rank() has nothing to return and the suggestion is silently skipped.

Rather than re-tokenise 87M tokens, this adds just the missing vocabulary words
to the existing dict.bin. They are placed at the top of the rank order, which is
where they belong by frequency anyway and which only affects how completions of
the same prefix are ordered among themselves.
"""
import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")


def read_dict(path):
    with open(path, "rb") as f:
        n = struct.unpack("<I", f.read(4))[0]
        offsets = struct.unpack(f"<{n}I", f.read(4 * n))
        rank_to_sorted = struct.unpack(f"<{n}H", f.read(2 * n))
        blob = f.read()
    words = [blob[o + 1 : o + 1 + blob[o]].decode() for o in offsets]
    dict_words = [""] * n
    for rank, pos in enumerate(rank_to_sorted):
        dict_words[rank] = words[pos]
    return dict_words


def write_dict(path, dict_words):
    order = sorted(range(len(dict_words)), key=lambda i: dict_words[i])
    blob = bytearray()
    offsets = []
    for idx in order:
        w = dict_words[idx].encode()
        offsets.append(len(blob))
        blob += bytes([len(w)]) + w
    rank_to_sorted = [0] * len(dict_words)
    for pos, idx in enumerate(order):
        rank_to_sorted[idx] = pos
    with open(path, "wb") as f:
        f.write(struct.pack("<I", len(dict_words)))
        f.write(struct.pack(f"<{len(dict_words)}I", *offsets))
        f.write(struct.pack(f"<{len(dict_words)}H", *rank_to_sorted))
        f.write(blob)


def main():
    vocab = json.load(open(os.path.join(DATA, "vocab.json")))
    path = os.path.join(DATA, "dict.bin")
    dict_words = read_dict(path)
    have = set(dict_words)

    # keep vocab order (most frequent first) and skip <unk>/<eos>
    missing = [w for w in vocab[2:] if w not in have]
    if not missing:
        print("dictionary already covers the whole vocabulary")
        return

    print(f"adding {len(missing)} missing words: {missing[:10]}")
    write_dict(path, missing + dict_words)

    check = set(read_dict(path))
    still = [w for w in vocab[2:] if w not in check]
    print(f"dictionary now {len(dict_words) + len(missing)} words, "
          f"{len(still)} vocab words still missing")
    if still:
        print("FAILED", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
