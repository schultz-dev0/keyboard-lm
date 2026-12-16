#!/usr/bin/env bash
# Fetch everything that is not in this repo: the vendor QMK tree, Python
# environments and the training corpus. Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")"

QMK_REPO=https://github.com/MechboardsLTD/vial-qmk.git
QMK_PIN=1bf4f3183a8d05ef2ff1010a61740071bfa69139   # branch r2g, tested

if [ ! -d vial-qmk ]; then
    git clone --branch r2g "$QMK_REPO" vial-qmk
    git -C vial-qmk checkout "$QMK_PIN"
    git -C vial-qmk submodule update --init --recursive --depth 1
    git -C vial-qmk apply ../patches/vial-qmk-build-id.patch
fi

# qmk CLI (firmware build)
[ -x venv/bin/qmk ] || { python3 -m venv venv && venv/bin/pip install -q qmk; }

# training stack, CPU-only torch
if [ ! -x tvenv/bin/python ]; then
    python3 -m venv tvenv
    tvenv/bin/pip install -q --index-url https://download.pytorch.org/whl/cpu torch
    tvenv/bin/pip install -q -r train/requirements.txt
fi

# wikitext-103 (raw), ~330 MB
HF=https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1
mkdir -p data
for f in train-00000-of-00002 train-00001-of-00002; do
    [ -f data/$f.parquet ] || curl -fL -o data/$f.parquet "$HF/$f.parquet"
done
[ -f data/wiki-valid.parquet ] || curl -fL -o data/wiki-valid.parquet "$HF/validation-00000-of-00001.parquet"

echo "setup done. next: see README, 'Train your own'."
