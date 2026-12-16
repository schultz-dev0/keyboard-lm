/* pred_test.c - host build of the exact firmware kernel.
 *
 *   ./pred_test ref          compare against the numpy reference from export.py
 *   ./pred_test "the cat"    what the keyboard would suggest and light after that text
 *   ./pred_test              interactive
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "pred.h"
#include "pred_model.h"

static int    slices;
static double slice_max_us, total_us;

/* The keyboard runs one slice per main-loop pass; here we drain the job after
 * every character, i.e. a typist slow enough for the model to keep up. */
static void settle(void) {
    for (;;) {
        struct timespec a, b;
        clock_gettime(CLOCK_MONOTONIC, &a);
        bool more = pred_service();
        clock_gettime(CLOCK_MONOTONIC, &b);
        double us = (b.tv_sec - a.tv_sec) * 1e6 + (b.tv_nsec - a.tv_nsec) / 1e3;
        total_us += us;
        if (us > slice_max_us) slice_max_us = us;
        slices++;
        if (!more) break;
    }
}

static void feed(const char *text) {
    for (const char *p = text; *p && *p != '\n'; p++) {
        char c = *p;
        if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
        if ((c >= 'a' && c <= 'z') || (c == '\'' && 1))
            pred_type_letter(c);
        else if (c == '\b')
            pred_backspace();
        else
            pred_delimiter(c);
        settle();
    }
}

static void show(const char *label) {
    printf("%-34s ->", label);
    for (int i = 0; i < 3; i++) printf(" %-13s", i < pred_sugg.count ? pred_sugg.word[i] : "");
    printf(" keys:");
    for (int c = 0; c < PRED_HINT_N; c++)
        if (pred_hint[c]) printf(" %s%d", c == PRED_HINT_END ? "SPC" : (char[]){(char)('a' + c), 0}, pred_hint[c]);
    printf("\n");
}

int main(int argc, char **argv) {
    if (argc >= 2 && !strcmp(argv[1], "ref")) {
        FILE *f = fopen("ref.bin", "rb");
        if (!f) {
            fprintf(stderr, "no ref.bin (run train/export.py first)\n");
            return 2;
        }
        uint32_t n;
        if (fread(&n, 4, 1, f) != 1) return 2;
        int bad1 = 0, bad3 = 0;
        for (uint32_t i = 0; i < n; i++) {
            uint16_t v[PRED_CTX + 3];
            if (fread(v, 2, PRED_CTX + 3, f) != PRED_CTX + 3) return 2;
            uint16_t *want = v + PRED_CTX;
            uint16_t  got[3];
            pred_debug_top3(v, got);
            if (got[0] != want[0]) bad1++;
            if (got[0] != want[0] || got[1] != want[1] || got[2] != want[2]) {
                if (bad3 < 5) printf("mismatch got=%u,%u,%u want=%u,%u,%u\n", got[0], got[1], got[2], want[0], want[1], want[2]);
                bad3++;
            }
        }
        printf("%u contexts: top1 misses %d (%.3f%%), top3 mismatches %d (%.3f%%)\n", n, bad1, 100.0 * bad1 / n, bad3, 100.0 * bad3 / n);
        return bad3 ? 1 : 0;
    }

    if (argc >= 3 && !strcmp(argv[1], "look")) {
        for (int i = 2; i < argc; i++)
            printf("%-12s lookup=%-5u sortedpos=%-5d word(lookup)=%s\n", argv[i], pred_debug_lookup(argv[i]), pred_debug_sorted_pos(argv[i]), pred_debug_word(pred_debug_lookup(argv[i])));
        return 0;
    }

    pred_reset();
    settle();

    if (argc == 1) { /* interactive: type, watch what the keyboard would offer */
        char line[512];
        printf("type text; empty line quits\n> ");
        while (fgets(line, sizeof line, stdin)) {
            if (line[0] == '\n') break;
            feed(line);
            show("");
            printf("> ");
        }
        return 0;
    }

    for (int a = 1; a < argc; a++) {
        pred_reset();
        settle();
        feed(argv[a]);
        show(argv[a]);
    }
    fprintf(stderr, "slices: %d, longest %.0f us, model total %.0f us per evaluation (host)\n", slices, slice_max_us,
            total_us / (pred_evals() ? pred_evals() : 1));
    return 0;
}
