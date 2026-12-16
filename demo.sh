#!/usr/bin/env bash
# Host demo: the exact firmware kernel, compiled for this machine.
# Type a sentence, press enter, see what the keyboard would suggest.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
gcc -O2 -o build/pred_demo test/pred_test.c firmware/pred.c firmware/pred_model.c -Ifirmware
echo "typing demo - the same code that runs on the RP2040"
echo
exec ./build/pred_demo
