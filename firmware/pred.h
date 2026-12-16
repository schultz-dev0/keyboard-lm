/* pred.h - tiny word-level language model for the Sofle Pro R2G.
 *
 * Deliberately free of QMK headers so the exact same code can be compiled on
 * the host (see test/pred_test.c) and diffed against the training reference.
 */
#pragma once

#include <stdint.h>
#include <stdbool.h>

#define PRED_SUGG_MAX    3
#define PRED_WORD_MAX    24 /* longest word we accept; suggestions are clamped to this */
#define PRED_DISPLAY_MAX 12 /* longest suggestion that fits between the panel edges */

/* Next-key hint: one brightness level (0..15) per letter a..z, plus one for
 * "the word is complete here" (the space bar). Only the few most likely keys
 * are non-zero. */
#define PRED_HINT_END 26
#define PRED_HINT_N   27

typedef struct {
    char    word[PRED_SUGG_MAX][PRED_WORD_MAX + 1];
    uint8_t count;
    uint8_t selected;
} pred_sugg_t;

extern pred_sugg_t pred_sugg;
extern uint8_t     pred_hint[PRED_HINT_N];
/* bumped every time pred_sugg or pred_hint changes */
extern uint32_t    pred_gen;

void pred_reset(void);

/* Feed what was typed. Letters (and an apostrophe inside a word) build the
 * current word; every other text character goes through pred_delimiter(). */
void pred_type_letter(char c);
void pred_backspace(void);
void pred_delimiter(char c);
/* The cursor moved or text changed in a way we cannot follow (arrows, Tab,
 * shortcuts): forget the word in progress and the context. */
void pred_lost_track(void);

/* Inference runs as a resumable job so the keyboard never stalls. Call
 * pred_service() from the main loop: each call does a bounded slice of work
 * (well under a millisecond on the RP2040) and returns true while more
 * remains. */
bool pred_service(void);
bool pred_busy(void);

/* Cycle the highlighted suggestion. */
void pred_select_next(void);

/* Text to inject for suggestion i. Returns false when there is nothing to
 * insert. *capitalise is set when the insertion starts a sentence. */
bool pred_accept(uint8_t i, char *out, int out_len, bool *capitalise);

/* Diagnostics. */
uint32_t pred_evals(void);

/* Host-side test hooks. */
void        pred_debug_top3(const uint16_t *ids, uint16_t out[3]);
uint16_t    pred_debug_lookup(const char *w);
const char *pred_debug_word(uint16_t rank);
int         pred_debug_sorted_pos(const char *w);
