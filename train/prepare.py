#!/usr/bin/env python3
"""Build the word vocabulary, the completion dictionary and the token streams.

Outputs into data/:
  vocab.json   4096 words (id 0..4095) used by the neural LM, ordered by frequency
  dict.bin     the completion dictionary: words sorted alphabetically + frequency rank
  train.bin    uint16 token ids for LM training (context 2 -> next word)
  val.bin      uint16 token ids for validation
  meta.json    sizes/counts for the exporter
"""
import argparse, json, os, re, struct, sys
from collections import Counter

WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")
SENT_END = re.compile(r"[.!?]+")

SPECIALS = ["<unk>", "<eos>"]  # ids 0 and 1


def clean(text: str) -> str:
    # wikitext tokenisation artefacts
    text = text.replace("@-@", "-").replace("@.@", ".").replace("@,@", ",")
    text = text.lower()
    return text


def iter_texts(parquet_paths):
    import pyarrow.parquet as pq
    for path in parquet_paths:
        table = pq.read_table(path, columns=["text"])
        for chunk in table.to_batches(max_chunksize=8192):
            for t in chunk.column(0).to_pylist():
                if not t:
                    continue
                # drop headings and empty lines, keep prose
                lines = [ln for ln in t.split("\n") if ln.strip() and not ln.lstrip().startswith("=")]
                if lines:
                    yield " ".join(lines)


def iter_personal(paths):
    for path in paths:
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                txt = f.read()
        except OSError:
            continue
        if txt.strip():
            yield txt


def tokens_from(text: str):
    """Split into word tokens, inserting <eos> at sentence boundaries."""
    text = clean(text)
    out = []
    pos = 0
    for m in SENT_END.finditer(text):
        out.extend(WORD_RE.findall(text[pos:m.start()]))
        out.append("<eos>")
        pos = m.end()
    out.extend(WORD_RE.findall(text[pos:]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(os.path.dirname(__file__), "..", "data"))
    ap.add_argument("--vocab-size", type=int, default=4096)
    ap.add_argument("--dict-size", type=int, default=30000)
    ap.add_argument("--personal", nargs="+", metavar="DIR", default=[],
                    help="folders of your own .md/.txt writing to personalise the dictionary")
    args = ap.parse_args()

    data = args.data
    parquets = sorted(
        os.path.join(data, f) for f in os.listdir(data) if f.startswith("train-") and f.endswith(".parquet")
    )
    if not parquets:
        sys.exit("no train-*.parquet found")
    val_parquet = os.path.join(data, "wiki-valid.parquet")

    personal_paths = []
    if args.personal:
        roots = [os.path.expanduser(r) for r in args.personal]
        skip = ("/vial-qmk/", "/node_modules/", "/.git/", "/lib/", "/venv/", "/tvenv/")
        for root in roots:
            for dirpath, dirnames, filenames in os.walk(root):
                if any(s in dirpath + "/" for s in skip):
                    dirnames[:] = []
                    continue
                for fn in filenames:
                    if fn.endswith((".md", ".txt")) and "keyboard-lm" not in dirpath and "sofle-llm" not in dirpath:
                        personal_paths.append(os.path.join(dirpath, fn))
        print(f"personal files: {len(personal_paths)}", file=sys.stderr)

    # ---- pass 1: count words -------------------------------------------------
    counts = Counter()
    n_tokens = 0
    for text in iter_texts(parquets):
        toks = tokens_from(text)
        counts.update(toks)
        n_tokens += len(toks)
    print(f"corpus: {n_tokens/1e6:.1f}M tokens, {len(counts)} distinct", file=sys.stderr)

    personal_counts = Counter()
    if personal_paths:
        for text in iter_personal(personal_paths):
            personal_counts.update(tokens_from(text))
        print(f"personal: {sum(personal_counts.values())/1e6:.2f}M tokens", file=sys.stderr)

    # ---- vocab for the LM ----------------------------------------------------
    ranked = [w for w, _ in counts.most_common() if w not in SPECIALS]
    vocab = SPECIALS + ranked[: args.vocab_size - len(SPECIALS)]
    word_to_id = {w: i for i, w in enumerate(vocab)}
    print(f"vocab: {len(vocab)}", file=sys.stderr)

    # ---- completion dictionary ----------------------------------------------
    merged = counts + Counter({w: c * 4 for w, c in personal_counts.items()})  # personal words rank higher
    # single letters are kept when they are real words: "a" and "i" are two of the
    # most likely predictions, and a vocabulary word missing here can never be shown
    ranked_all = [w for w, _ in merged.most_common() if w not in SPECIALS and (len(w) > 1 or w in ("a", "i"))]
    dict_words = ranked_all[: args.dict_size]
    rank_of = {w: i for i, w in enumerate(dict_words)}
    print(f"dictionary: {len(dict_words)}", file=sys.stderr)

    os.makedirs(data, exist_ok=True)
    with open(os.path.join(data, "vocab.json"), "w") as f:
        json.dump(vocab, f)

    # dict.bin: sorted words, then rank table (rank -> index in sorted order)
    order = sorted(range(len(dict_words)), key=lambda i: dict_words[i])
    blob = bytearray()
    offsets = []
    for idx in order:
        w = dict_words[idx].encode()
        offsets.append(len(blob))
        blob += bytes([len(w)]) + w
    # rank -> index (into sorted order)
    rank_to_sorted = [0] * len(dict_words)
    for sorted_pos, idx in enumerate(order):
        rank_to_sorted[idx] = sorted_pos
    with open(os.path.join(data, "dict.bin"), "wb") as f:
        f.write(struct.pack("<I", len(dict_words)))
        f.write(struct.pack(f"<{len(dict_words)}I", *offsets))
        f.write(struct.pack(f"<{len(dict_words)}H", *rank_to_sorted))
        f.write(blob)
    print(f"dict.bin: {(len(blob) + len(dict_words)*6 + 4)/1024:.0f} KB", file=sys.stderr)

    # ---- token streams -------------------------------------------------------
    def write_stream(path, texts, limit=None):
        unk = 0
        n = 0
        with open(path, "wb") as f:
            buf = []
            for text in texts:
                for t in tokens_from(text):
                    tid = word_to_id.get(t, 0)
                    if tid == 0:
                        unk += 1
                    buf.append(tid)
                    n += 1
                    if len(buf) >= 1 << 20:
                        f.write(struct.pack(f"<{len(buf)}H", *buf))
                        buf.clear()
                    if limit and n >= limit:
                        break
                if limit and n >= limit:
                    break
            if buf:
                f.write(struct.pack(f"<{len(buf)}H", *buf))
        print(f"{os.path.basename(path)}: {n/1e6:.1f}M tokens, unk {unk/n*100:.2f}%", file=sys.stderr)

    write_stream(os.path.join(data, "train.bin"), iter_texts(parquets))
    if os.path.exists(val_parquet):
        write_stream(os.path.join(data, "val.bin"), iter_texts([val_parquet]))
    if personal_paths:
        write_stream(os.path.join(data, "personal.bin"), iter_personal(personal_paths))

    json.dump(
        {"vocab_size": len(vocab), "dict_size": len(dict_words), "train_tokens": n_tokens},
        open(os.path.join(data, "meta.json"), "w"),
        indent=2,
    )


if __name__ == "__main__":
    main()
