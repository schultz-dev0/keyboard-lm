#!/usr/bin/env bash
# Assemble the "pred" keymap inside the QMK tree: vendor keymap + our sources.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
KB="$ROOT/vial-qmk/keyboards/mechboards/sofle/r2g"
SRC="$ROOT/firmware"
DST="$KB/keymaps/pred"

mkdir -p "$DST"
cp "$KB/keymaps/vial/keymap.c" "$DST/keymap.c"
cp "$KB/keymaps/vial/config.h" "$DST/config.h"
cat >> "$DST/config.h" <<'EOF'

/* predictor: master -> slave channel for the next-key lights */
#define SPLIT_TRANSACTION_IDS_USER PRED_SYNC
EOF

# same Vial UID and layout as the vendor keymap, plus our custom keycodes, so
# the keymap already stored in EEPROM stays valid
python3 - "$KB/keymaps/vial/vial.json" "$DST/vial.json" <<'PY'
import json, sys
src, dst = sys.argv[1], sys.argv[2]
d = json.load(open(src))
d["customKeycodes"] = [
    {"name": "Pred Accept", "title": "Accept", "shortName": "PAc"},
    {"name": "Pred Next",   "title": "Next",   "shortName": "PNx"},
    {"name": "Pred Toggle", "title": "Toggle", "shortName": "PTg"},
    {"name": "Pred Lights", "title": "Lights on/off", "shortName": "PLt"},
    {"name": "Pred Colour", "title": "Hint colour (Shift: back)", "shortName": "PCol"},
    {"name": "Pred Bright", "title": "Hint brightness", "shortName": "PBri"},
    {"name": "Pred Keys", "title": "How many keys light", "shortName": "PKey"},
]
json.dump(d, open(dst, "w"), indent=2)
PY

for f in pred.h pred.c pred_ui.h pred_ui.c pred_qmk.c pred_model.h pred_model.c; do
    ln -sf "$SRC/$f" "$DST/$f"
done

cat > "$DST/rules.mk" <<'EOF'
ENCODER_MAP_ENABLE = yes
VIA_ENABLE = yes
VIAL_ENABLE = yes
VIALRGB_ENABLE = yes

SRC += pred.c pred_ui.c pred_qmk.c pred_model.c
EOF

echo "keymap ready: $DST"
ls "$DST"
