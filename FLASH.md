# Flashing

## 1. Build

```sh
./finish.sh data/model3.pt
```

The UF2 lands at `vial-qmk/mechboards_sofle_r2g_pred.uf2`.

## 2. Back up what is on the board now

**Your layout.** Vial → *File → Save saved layout*. The first flash of a new
firmware resets the stored keymap (see step 5), so you need this file.

**The firmware.** The vendor firmware for this board is
`MechboardsLTD/vial-qmk`, branch `r2g`, keymap `vial`. Build it once so you have
a known-good image to go back to:

```sh
./build.sh compile -kb mechboards/sofle/r2g -km vial
cp vial-qmk/mechboards_sofle_r2g_vial.uf2 ~/sofle-vendor.uf2
```

## 3. Flash each half

Flash both halves: each one runs its own copy, and the half without the cable
needs it to light its own keys.

1. Unplug USB, then unplug the TRRS cable between the halves. Always remove USB
   first: plugging TRRS in or out while powered can short a pin.
2. Hold the **top-outer key** of the half (top-left on the left half, top-right
   on the right), or the silver button underneath, and plug in USB.
3. A drive called `RPI-RP2` appears. **Copy** the UF2 onto it. Some file managers
   move the file when you drag it, so use copy and paste. The drive disappears
   and the half reboots.
4. Repeat for the other half.
5. Unplug USB, reconnect TRRS, plug USB into the half you normally use.

The RP2040 bootloader is in mask ROM, so a bad flash can always be undone.

## 4. First boot

The half with the cable runs the model and shows the panel:

```
L0                  64
  states           1
  kingdom          2
  nations          3

cap             38/0.6
```

The footer shows milliseconds per word / the longest single slice of work in
ms. Keep the second number under about a millisecond, or fast taps can be
missed.

## 5. Vial

Vial stamps every build with a `BUILD_ID` and wipes the stored keymap when it
changes. Upstream picks a random id per compile, so after the **first** flash
load your layout back: *File → Load saved layout*.

To keep the layout across your own rebuilds, pin the id. Write the one from the
build on your board to `.vial_build_id`:

```sh
grep BUILD_ID vial-qmk/.build/obj_mechboards_sofle_r2g_pred/src/version.h
echo 0x00XXXXXX > .vial_build_id
```

`build.sh` passes it on for every `-km pred` build. Delete the file if you
change anything that moves the EEPROM layout (layer count, macro/tap-dance/
combo counts).

Then assign the keys under *Custom* (see the README). If Vial asks to unlock,
hold the two top-left keys together.

## 6. Going back

Flash the vendor UF2 from step 2 the same way, then reload your layout.
