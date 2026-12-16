#!/usr/bin/env bash
# Build helper: keeps QMK_HOME/PATH inside the nix shell so arm-gcc is visible.
set -euo pipefail
cd "$(dirname "$0")/vial-qmk"
export QMK_HOME=$PWD
export PATH=$PWD/../venv/bin:$PATH
# Vial wipes the layout stored in EEPROM whenever the firmware's BUILD_ID
# changes, and upstream picks a random one per build. Put the id of the build on
# your board in .vial_build_id (see vial-qmk/.build/obj_*/src/version.h) and
# rebuilds keep your layout. Only safe while the EEPROM layout (layers,
# macro/tap-dance/combo counts) stays the same; delete the file if those change.
ID_FILE="$PWD/../.vial_build_id"
case " $* " in *" -km pred "*) [ -f "$ID_FILE" ] && export VIAL_BUILD_ID="$(cat "$ID_FILE")" ;; esac
exec qmk "${@:-compile -kb mechboards/sofle/r2g -km vial}"
