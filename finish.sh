#!/usr/bin/env bash
# One shot from checkpoint to flashable firmware, with the checks that matter.
#   ./finish.sh data/model3.pt
set -euo pipefail
cd "$(dirname "$0")"

ROOT="$(pwd)"
MODEL="${1:-data/model3.pt}"
[ -f "$MODEL" ] || { echo "no such checkpoint: $MODEL"; exit 1; }
case "$MODEL" in /*) ;; *) MODEL="$ROOT/$MODEL";; esac
PY="$ROOT/tvenv/bin/python"
mkdir -p build
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$(( $(nproc) / 2 > 0 ? $(nproc) / 2 : 1 ))}"

# arm-none-eabi-gcc from PATH, or from nixpkgs when it is not installed
arm() {
    if command -v arm-none-eabi-gcc >/dev/null; then "$@"
    else nix --extra-experimental-features "nix-command flakes" shell nixpkgs#gcc-arm-embedded -c "$@"; fi
}

echo "== export =="
(cd train && "$PY" export.py --model "$MODEL" 2>&1 | grep -v "Warning\|pynvml")

echo
echo "== kernel vs reference =="
gcc -O2 -Wall -o build/pred_test test/pred_test.c firmware/pred.c firmware/pred_model.c -Ifirmware
(cd test && ../build/pred_test ref)

echo
echo "== keystroke savings =="
(cd train && "$PY" eval.py --model "$MODEL" 2>&1 | grep -v "Warning\|pynvml")

echo
echo "== firmware =="
./make_keymap.sh >/dev/null
arm ./build.sh compile -kb mechboards/sofle/r2g -km pred > build/qmk.log 2>&1
grep -iE " error" build/qmk.log && exit 1 || true
arm arm-none-eabi-size -A vial-qmk/.build/mechboards_sofle_r2g_pred.elf | awk '
    $1==".text"||$1==".rodata"||$1==".data" {flash+=$2; printf "%-10s %8.1f KB\n", $1, $2/1024}
    $1==".bss"                              {ram+=$2;  printf "%-10s %8.1f KB\n", $1, $2/1024}
    $1 ~ /^\.(m|p|c1_m|c1_p)stack$/          {ram+=$2}
    END {printf "flash total %6.1f KB of 2048 KB (%.0f%%)\n", flash/1024, flash/1024/2048*100
         printf "static RAM  %6.1f KB of 264 KB (the heap takes the rest)\n", ram/1024}'

echo
echo "ready: vial-qmk/mechboards_sofle_r2g_pred.uf2"
