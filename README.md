# keyboard-lm

A word-level language model running **inside the keyboard**. No host software,
no daemon, no cloud: prediction happens on the RP2040 in a Mechboards Sofle Pro
R2G, and the result shows up on the keyboard itself.

- **Next-key lights.** After every keystroke the keys you are most likely to
  press next light up, brighter for more likely. When the word looks finished,
  the space bar lights instead.
- **Suggestions on the LCD.** Three completions of the word you are typing, or
  the three most likely next words at a word boundary. One key accepts the
  highlighted one and types the rest.

```
in the united   ->  S bright, K dim        (states / kingdom)
th              ->  E bright, I and R dim  (the / this / three)
we have to      ->  B, S, D                (be / see / do)
```

Measured on held-out text (wikitext-103 validation, 145k words, no overlap with
training):

```
next-word suggestion contains the right word   29.3%
prefix completion contains the right word      52.5%
keystrokes saved                                49.5%
```

That is the ceiling with perfect play: you accept every suggestion that is
correct. In practice you only accept when it reads right, so you save less.

## Why this shape

The RP2040 is a Cortex-M0+ at 133 MHz: no FPU, no DSP, 264 KB SRAM, 2 MB flash.
That rules out a transformer of any interesting size, so this is the
architecture phone keyboards used before transformers:

| part | why |
|---|---|
| 30k-word dictionary, sorted, binary search | prefix completion is exact and costs no compute |
| 729k-param MLP over the last 3 words (int8) | next-word prediction |
| 4096-word output vocabulary | keeps the output layer at 96x4096 MACs |

Everything is integer. Weights int8, activations int8, accumulation int32,
per-output-neuron weight scales, and a Q16 re-quantisation between layers so a
fixed-point multiply never needs more than int64.

Budget on the real board definition:

```
code (QMK + Vial + fonts + display + predictor)    77 KB
model (729,088 int8 weights + scales)             731 KB
dictionary + next-key tables                      587 KB
                                         flash   1398 KB of 2048 KB  (68%)

static RAM (bss + stacks)                          125 KB of 264 KB
```

## How the lights work

The model gives a probability for each of its 4096 words. The next-key lights
need the probability of each **letter** instead: P(next letter is `e`) is the
total probability of every word that starts with what you have typed so far
followed by `e`.

The dictionary is sorted, so the words sharing a prefix form one contiguous
range, and so do the words for each next letter. With a cumulative sum over the
dictionary, the mass of any range is two lookups. Words the network does not
know share the probability of `<unk>`, spread by a Zipf weight on their
frequency rank. So the whole 30k-word dictionary takes part, not just the 4096
words the network can output.

Probabilities come from an integer softmax: `2^-(max - logit)` from a 256-entry
table, in base 2 so the exponent splits into a table index and a shift.

The half with the USB cable does all of this. It knows the whole keymap, so it
looks up which LED sits under which letter, including letters behind tap
dances and mod-taps, and sends the other half its share over the split link.

## Model quality

| | top-1 | top-3 |
|---|---|---|
| fp32 (PyTorch) | 27.62% | 44.50% |
| int8 (this firmware) | 27.60% | 44.32% |

Quantisation costs 0.02 points. Validation perplexity 69.9.

int8 agrees with fp32 on only ~88% of positions, yet accuracy is unchanged:
nearly all disagreements are exact ties between near-synonymous words ("the"
vs "a"), where either answer is fine. Judging quantisation by agreement rather
than accuracy would condemn a perfectly good model.

## Keys

Seven custom keycodes appear in Vial under *Custom*. Assign the ones you want:

| key | does |
|---|---|
| Pred Accept | insert the highlighted suggestion |
| Pred Next | move the highlight to the next suggestion |
| Pred Toggle | predictor on/off |
| Pred Lights | next-key lights on/off |
| Pred Colour | auto, red, orange, yellow, green, cyan, blue, purple, pink (Shift: backwards). *auto* is the complement of your RGB effect's hue |
| Pred Bright | 100 / 75 / 50 / 25 % |
| Pred Keys | light the top 3, 2 or 1 keys |

Light settings are stored in EEPROM and survive unplugging. The LCD flashes the
new value when you change one.

## How it behaves

**It never stalls the keyboard.** A forward pass takes tens of milliseconds on
the M0+, and a full-screen LCD flush around 17 ms. Spending either in one go
inside the main loop drops quick key taps. So inference is a resumable job that
runs in slices of well under a millisecond between matrix scans, and the panel
redraws one changed strip at a time. The panel footer shows the time per word
and the longest single slice, measured on the board.

**It reads what the computer receives.** Instead of decoding key events, the
firmware wraps the USB report path and watches the keyboard reports on their
way out. Letters produced by tap dances, combos, macros and mod-taps are seen
exactly as typed. Arrows, Tab and Ctrl/Alt/GUI shortcuts reset the context,
since the cursor has gone somewhere it cannot follow.

**Context is three words**, reset to `<eos>` at boot and advanced on every
space. Sentence-ending punctuation pushes `<eos>` too, which is what lets the
accept key capitalise the first word of a sentence.

**Accepting does the minimum.** Mid-word, only the missing tail is typed
(`wor` + accept -> `ld`). At a word boundary the whole word plus its trailing
space goes out, and the next space you press is absorbed rather than counted
twice.

**Two orderings, on purpose.** The model's vocabulary is ordered by general
frequency. The completion dictionary is ordered by frequency with your own
writing (if you train with `--personal`) weighted 4x, so your jargon completes
first. The firmware translates between the two through explicit tables instead
of assuming the indexes agree.

## Layout

```
setup.sh            fetch vial-qmk, python envs and wikitext-103
train/prepare.py    corpus -> vocab, dictionary, token streams
train/mix.py        splice your own writing into the training stream
train/model.py      the network
train/train.py      training (CPU is fine)
train/export.py     int8 quantisation, C tables, fixed-point reference
train/grow_dict.py  make sure every word the model knows can be shown
train/eval.py       keystroke-savings measurement
firmware/pred.c     inference job, dictionary, next-key probabilities
                    (no QMK deps, host-testable)
firmware/pred_qmk.c USB report capture, keycodes, lights, split sync
firmware/pred_ui.c  the LCD panel
test/pred_test.c    host build of the exact firmware kernel
make_keymap.sh      assemble the `pred` keymap inside the QMK tree
finish.sh           checkpoint -> verified, flashable UF2
patches/            the one change to vendor QMK (pinnable BUILD_ID)
```

`firmware/pred.c` compiles on the host as well as the target, so
`build/pred_test ref` diffs it against an independent fixed-point simulation
written in numpy inside `export.py`. They agree bit-for-bit on all 4000
contexts checked, including integer ties.

## Train your own and build

No trained model is shipped: the dictionary and weights are built from whatever
text you train on, so you make your own. About 15 minutes on a desktop CPU.

```sh
./setup.sh                      # vial-qmk, venvs, wikitext-103

cd train
../tvenv/bin/python prepare.py                         # wikitext only
../tvenv/bin/python prepare.py --personal ~/notes      # or: plus your own writing
../tvenv/bin/python mix.py                             # 15% personal text in the stream
../tvenv/bin/python train.py --ctx 3 --steps 100000 \
    --train-stream ../data/train_mix.bin --out ../data/model3.pt
cd ..

./finish.sh data/model3.pt      # export, verify, measure, build; prints the budget
./demo.sh                       # try the predictor on your computer
```

Without `--personal`, skip `mix.py` and train on `../data/train.bin`.

You need `arm-none-eabi-gcc` on PATH. If it isn't installed, `finish.sh` runs it
from nixpkgs.

Mixing personal text into the stream matters more than fine-tuning on it
afterwards: an 8k-step fine-tune at 3e-3 drove perplexity from 76 to 454, while
a 15% blend improved it to 70.

**Privacy:** with `--personal`, the generated `firmware/pred_model.c` contains
words from your files. It is gitignored. Don't publish it, or a UF2 built from
it, unless you're fine with that word list being public.

## Flashing

See `FLASH.md`. In short: hold the top-outer key of a half while plugging in
USB, copy the UF2 onto the `RPI-RP2` drive, then do the other half. The RP2040
bootloader is in mask ROM, so a bad flash can always be undone.

## Limitations

- Word-level next-word prediction is 2010-era LM quality. It is good at "of
  the", "there is no", "we have to", bad at anything surprising. The dictionary
  completion does most of the visible work, and it can only finish words it has
  seen.
- The tokeniser leaves single letters behind (`1990s` -> `s`), so 24 of the
  4096 vocabulary slots are junk. They are never suggested or lit, and are kept
  only so typed text maps back to the right id.
- It only knows text typed on this keyboard since boot. It cannot see what is
  already on screen, and backspacing into a previous word loses the context.
- If the accept key fires while a non-text field is focused, the characters go
  there too. Pred Toggle is the escape hatch.
- Written for the Sofle Pro R2G (RP2040, ST7789 LCD, per-key RGB). The kernel
  is portable; the glue in `pred_qmk.c` and `pred_ui.c` is board-specific.

## License

GPL-2.0-or-later, the same as QMK, which this firmware links against.
