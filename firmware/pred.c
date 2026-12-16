/* pred.c - int8 word-level LM inference + prefix dictionary for RP2040.
 *
 * Everything is integer: no FPU on the Cortex-M0+. See train/export.py for how
 * the scales were produced. No QMK headers on purpose, so this file also
 * compiles on the host and can be diffed against the training-side reference.
 *
 * Two outputs, both refreshed after every keystroke:
 *   pred_sugg   up to three words: completions of the word being typed, or the
 *               most likely next words at a word boundary
 *   pred_hint   brightness per key: which letter (or the space bar) is most
 *               likely to come next
 */
#include "pred.h"
#include "pred_model.h"

#include <string.h>

pred_sugg_t pred_sugg;
uint8_t     pred_hint[PRED_HINT_N];
uint32_t    pred_gen;

static char     cur_word[PRED_WORD_MAX + 1];
static uint8_t  cur_len;
static uint16_t ctx[PRED_CTX]; /* oldest .. most recent word id */
static bool     sentence_end;
/* true right after a whole predicted word was inserted: that already provided
 * the trailing space, so a real space pressed next must not re-add the word to
 * the context. */
static bool space_absorbed;

/* ------------------------------------------------------------- model state */

static int8_t   act_in[PRED_CTX * PRED_EMB];
static int8_t   act_h[PRED_HID];
static int8_t   act_b[PRED_BOTT];
static int32_t  logit[PRED_VOCAB];
static uint16_t prob[PRED_VOCAB];    /* unnormalised softmax, Q15, by vocab id */
static uint32_t cumv[PRED_VS_N + 1]; /* prob summed in dictionary order */
static uint16_t top3[PRED_SUGG_MAX];
static bool     model_valid;         /* prob/top3 describe the current ctx */

static uint32_t evals;

/* ------------------------------------------------------------------ matvec */

static inline int32_t dot8(const int8_t *w, const int8_t *x, int n) {
    int32_t acc = 0;
    for (int i = 0; i < n; i += 4) {
        acc += (int32_t)w[i] * x[i] + (int32_t)w[i + 1] * x[i + 1] + (int32_t)w[i + 2] * x[i + 2] + (int32_t)w[i + 3] * x[i + 3];
    }
    return acc;
}

static inline int8_t clamp8(int32_t v) { return v > 127 ? 127 : (v < -127 ? -127 : (int8_t)v); }

/* acc is in units of weight_scale * in_act_scale; requant returns activation
 * units with a fused ReLU, rounding to nearest. */
static inline int8_t requant(int32_t acc, int32_t mul_q16) {
    int32_t v = (int32_t)(((int64_t)acc * mul_q16 + (1 << 15)) >> 16);
    if (v < 0) return 0;
    if (v > 127) return 127;
    return (int8_t)v;
}

/* --------------------------------------------------------------- dictionary */

static const char *dict_at(int i) { return pred_dict_blob + pred_dict_off[i]; }

static int dict_lower_bound_in(const char *key, int lo, int hi) {
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (strcmp(dict_at(mid), key) < 0)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

static int dict_lower_bound(const char *key) { return dict_lower_bound_in(key, 0, PRED_DICT); }

/* Model vocabulary id for a word, PRED_UNK when the model does not know it.
 * The dictionary is ordered by personalised frequency and the vocabulary by
 * general frequency, so this goes through an explicit table rather than
 * assuming the two orders agree. */
static uint16_t dict_lookup(const char *word) {
    int i = dict_lower_bound(word);
    if (i >= PRED_DICT || strcmp(dict_at(i), word) != 0) return PRED_UNK;
    return pred_dict_sorted_to_vocab[i];
}

static const char *word_for_rank(uint16_t rank) {
    if (rank >= PRED_VOCAB) return "";
    uint16_t pos = pred_vocab_to_sorted[rank];
    if (pos == 0xFFFF) return ""; /* in the model's vocabulary but not in the dictionary */
    return dict_at(pos);
}

/* first index k with pred_vs_pos[k] >= pos: vocab words in dictionary order */
static int vs_lower(int pos) {
    int lo = 0, hi = PRED_VS_N;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (pred_vs_pos[mid] < pos)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

/* ------------------------------------------------- model as a resumable job */

/* Slice sizes keep every pred_service() call around half a millisecond, so the
 * matrix keeps scanning while a prediction is in flight. */
#define SLICE_FC1  32
#define SLICE_FC2  24
#define SLICE_FC3  64
#define SLICE_PROB 512

enum { J_IDLE, J_EMBED, J_FC1, J_FC2, J_FC3, J_TOP, J_PROB, J_CUM };

static uint8_t  job = J_IDLE;
static int      job_i;
static uint16_t job_ctx[PRED_CTX];
static int32_t  job_max;

static void refresh(void);

static void job_restart(void) {
    memcpy(job_ctx, ctx, sizeof ctx);
    job         = J_EMBED;
    model_valid = false;
}

static void job_step(void) {
    switch (job) {
        case J_EMBED:
            for (int k = 0; k < PRED_CTX; k++) {
                const int8_t *e = pred_emb + (size_t)job_ctx[k] * PRED_EMB;
                for (int i = 0; i < PRED_EMB; i++) act_in[k * PRED_EMB + i] = clamp8(((int32_t)e[i] * pred_emb_mul + (1 << 15)) >> 16);
            }
            job   = J_FC1;
            job_i = 0;
            break;

        case J_FC1: {
            int end = job_i + SLICE_FC1 > PRED_HID ? PRED_HID : job_i + SLICE_FC1;
            for (int o = job_i; o < end; o++) {
                int32_t acc = pred_b1[o] + dot8(pred_w1 + (size_t)o * PRED_CTX * PRED_EMB, act_in, PRED_CTX * PRED_EMB);
                act_h[o]    = requant(acc, pred_m1[o]);
            }
            job_i = end;
            if (job_i == PRED_HID) job = J_FC2, job_i = 0;
            break;
        }

        case J_FC2: {
            int end = job_i + SLICE_FC2 > PRED_BOTT ? PRED_BOTT : job_i + SLICE_FC2;
            for (int o = job_i; o < end; o++) {
                int32_t acc = pred_b2[o] + dot8(pred_w2 + (size_t)o * PRED_HID, act_h, PRED_HID);
                act_b[o]    = requant(acc, pred_m2[o]);
            }
            job_i = end;
            if (job_i == PRED_BOTT) job = J_FC3, job_i = 0;
            break;
        }

        case J_FC3: {
            int end = job_i + SLICE_FC3 > PRED_VOCAB ? PRED_VOCAB : job_i + SLICE_FC3;
            for (int v = job_i; v < end; v++) logit[v] = pred_b3[v] + dot8(pred_w3 + (size_t)v * PRED_BOTT, act_b, PRED_BOTT);
            job_i = end;
            if (job_i == PRED_VOCAB) job = J_TOP;
            break;
        }

        case J_TOP: {
            /* top-3 over the vocabulary; ids 0/1 are <unk>/<eos> and never
             * suggested. Strict > so the lower id wins an exact tie, which is
             * the rule export.py's reference uses too. */
            int32_t  b0 = INT32_MIN, b1 = INT32_MIN, b2 = INT32_MIN;
            uint16_t w0 = 0, w1 = 0, w2 = 0;
            for (int v = 2; v < PRED_VOCAB; v++) {
                int32_t acc = logit[v];
                if (acc > b0) {
                    b2 = b1, w2 = w1;
                    b1 = b0, w1 = w0;
                    b0 = acc, w0 = (uint16_t)v;
                } else if (acc > b1) {
                    b2 = b1, w2 = w1;
                    b1 = acc, w1 = (uint16_t)v;
                } else if (acc > b2) {
                    b2 = acc, w2 = (uint16_t)v;
                }
            }
            top3[0] = w0, top3[1] = w1, top3[2] = w2;
            job_max = b0 > logit[PRED_UNK] ? b0 : logit[PRED_UNK];
            if (logit[PRED_EOS] > job_max) job_max = logit[PRED_EOS];
            job   = J_PROB;
            job_i = 0;
            break;
        }

        case J_PROB: {
            /* softmax numerator in base 2: prob = 2^-(max - logit) in Q15 */
            int end = job_i + SLICE_PROB > PRED_VOCAB ? PRED_VOCAB : job_i + SLICE_PROB;
            for (int v = job_i; v < end; v++) {
                int64_t e2 = ((int64_t)(job_max - logit[v]) * PRED_LOGIT_Q8) >> 16; /* 1/256 bit */
                prob[v]    = e2 >= (16 << 8) ? 0 : (uint16_t)(pred_exp2_q15[e2 & 255] >> (e2 >> 8));
            }
            job_i = end;
            if (job_i == PRED_VOCAB) job = J_CUM;
            break;
        }

        case J_CUM:
            cumv[0] = 0;
            for (int k = 0; k < PRED_VS_N; k++) cumv[k + 1] = cumv[k] + prob[pred_vs_id[k]];
            job         = J_IDLE;
            model_valid = memcmp(job_ctx, ctx, sizeof ctx) == 0;
            evals++;
            refresh();
            break;

        default:
            job = J_IDLE;
            break;
    }
}

bool pred_busy(void) { return job != J_IDLE; }

bool pred_service(void) {
    if (job == J_IDLE) return false;
    job_step();
    return job != J_IDLE;
}

/* ------------------------------------------------------- word probabilities */

/* All scores share one unit so vocab and non-vocab words compare directly:
 *   model ready : P(w | context) * Z * NV_TOTAL
 *                   vocab word     prob[w] * NV_TOTAL
 *                   other word     prob[<unk>] * zipf(w)
 *   still running: unigram, zipf(w) for every word
 */
#define NV_TOTAL ((uint64_t)pred_cum_nv[PRED_DICT])

static uint64_t vocab_mass(int k1, int k2) {
    if (k2 <= k1) return 0;
    if (model_valid) return (uint64_t)(cumv[k2] - cumv[k1]) * NV_TOTAL;
    return pred_cumz_vs[k2] - pred_cumz_vs[k1];
}

static uint64_t other_mass(int p1, int p2) {
    if (p2 <= p1) return 0;
    uint64_t m = pred_cum_nv[p2] - pred_cum_nv[p1];
    return model_valid ? m * prob[PRED_UNK] : m;
}

static uint64_t mass(int p1, int p2) { return vocab_mass(vs_lower(p1), vs_lower(p2)) + other_mass(p1, p2); }

/* -------------------------------------------------------------- suggestions */

/* The corpus leaves single letters behind ("1990s" -> "s"). They are kept in
 * the dictionary because typed text has to map back to the right id, but only
 * the two real single-letter words are ever worth showing. */
static bool suggestable(const char *w) {
    size_t n = strlen(w);
    if (n == 0 || n > PRED_DISPLAY_MAX) return false;
    if (n == 1) return w[0] == 'a' || w[0] == 'i';
    return true;
}

static void set_sugg(uint8_t i, const char *w) {
    size_t n = strlen(w);
    if (n > PRED_WORD_MAX) n = PRED_WORD_MAX;
    memcpy(pred_sugg.word[i], w, n);
    pred_sugg.word[i][n] = '\0';
}

static void suggestions_clear(void) {
    pred_sugg.count    = 0;
    pred_sugg.selected = 0;
}

typedef struct {
    uint64_t score[PRED_SUGG_MAX];
    int      pos[PRED_SUGG_MAX];
} best3_t;

static void best3_offer(best3_t *b, uint64_t s, int pos) {
    if (s == 0 || s <= b->score[PRED_SUGG_MAX - 1]) return;
    if (!suggestable(dict_at(pos))) return; /* only checked for real contenders */
    int k = PRED_SUGG_MAX - 1;
    while (k > 0 && s > b->score[k - 1]) {
        b->score[k] = b->score[k - 1];
        b->pos[k]   = b->pos[k - 1];
        k--;
    }
    b->score[k] = s;
    b->pos[k]   = pos;
}

/* Completions of the word in progress, ranked by P(word | context). */
static void complete_prefix(int lo, int hi, int klo, int khi, bool exact) {
    best3_t b;
    memset(&b, 0, sizeof b);

    for (int k = klo; k < khi; k++) {
        int pos = pred_vs_pos[k];
        if (exact && pos == lo) continue; /* the word itself */
        uint64_t s = model_valid ? (uint64_t)prob[pred_vs_id[k]] * NV_TOTAL : pred_cumz_vs[k + 1] - pred_cumz_vs[k];
        best3_offer(&b, s, pos);
    }
    /* Words outside the model's vocabulary. Only scanned when the range is
     * small; for a short prefix the vocabulary words dominate anyway. */
    if (hi - lo <= 600) {
        for (int pos = lo; pos < hi; pos++) {
            if (pred_dict_sorted_to_vocab[pos] != PRED_UNK) continue;
            if (exact && pos == lo) continue;
            best3_offer(&b, other_mass(pos, pos + 1), pos);
        }
    }
    for (int k = 0; k < PRED_SUGG_MAX && b.score[k]; k++) set_sugg(pred_sugg.count++, dict_at(b.pos[k]));
}

static void predict_next(void) {
    for (int k = 0; k < PRED_SUGG_MAX; k++) {
        const char *w = word_for_rank(top3[k]);
        if (!suggestable(w)) continue;
        bool dup = false;
        for (int j = 0; j < pred_sugg.count; j++)
            if (!strcmp(pred_sugg.word[j], w)) dup = true;
        if (!dup) set_sugg(pred_sugg.count++, w);
    }
}

/* Next-key hint: P(next letter) is the total probability of the words that
 * continue the prefix with that letter. The dictionary is sorted, so each
 * letter's words form one contiguous range and its mass is a range sum. */
static void hint_letters(int lo, int hi, bool exact) {
    uint64_t bucket[PRED_HINT_N] = {0};
    char     key[PRED_WORD_MAX + 2];
    memcpy(key, cur_word, cur_len);
    key[cur_len + 1] = '\0';

    int bound[27];
    for (int c = 0; c < 26; c++) {
        key[cur_len] = (char)('a' + c);
        bound[c]     = dict_lower_bound_in(key, lo, hi);
    }
    bound[26] = hi;
    for (int c = 0; c < 26; c++) bucket[c] = mass(bound[c], bound[c + 1]);
    if (exact) bucket[PRED_HINT_END] = mass(lo, lo + 1);

    /* keep the three most likely keys, scaled to the best one */
    int top[3] = {-1, -1, -1};
    for (int c = 0; c < PRED_HINT_N; c++) {
        for (int k = 0; k < 3; k++) {
            if (bucket[c] && (top[k] < 0 || bucket[c] > bucket[top[k]])) {
                for (int m = 2; m > k; m--) top[m] = top[m - 1];
                top[k] = c;
                break;
            }
        }
    }
    if (top[0] < 0) return;
    uint64_t best = bucket[top[0]];
    for (int k = 0; k < 3 && top[k] >= 0; k++) {
        uint64_t b = bucket[top[k]];
        if (b * 12 < best) break; /* under 1/12 of the leader: noise */
        uint8_t lvl = (uint8_t)(b * 15 / best);
        pred_hint[top[k]] = lvl < 4 ? 4 : lvl;
    }
}

static void refresh(void) {
    suggestions_clear();
    memset(pred_hint, 0, sizeof pred_hint);

    if (cur_len == 0) {
        /* word boundary: only the model knows anything useful here */
        if (model_valid) {
            predict_next();
            hint_letters(0, PRED_DICT, false);
        }
    } else {
        int  lo    = dict_lower_bound(cur_word);
        char succ[PRED_WORD_MAX + 1];
        memcpy(succ, cur_word, cur_len + 1);
        succ[cur_len - 1]++; /* first string past every word with this prefix */
        int  hi    = dict_lower_bound_in(succ, lo, PRED_DICT);
        bool exact = lo < hi && strcmp(dict_at(lo), cur_word) == 0;
        complete_prefix(lo, hi, vs_lower(lo), vs_lower(hi), exact);
        hint_letters(lo, hi, exact);
    }
    pred_gen++;
}

/* -------------------------------------------------------------------- input */

static void push_ctx(uint16_t id) {
    for (int i = 0; i < PRED_CTX - 1; i++) ctx[i] = ctx[i + 1];
    ctx[PRED_CTX - 1] = id;
}

void pred_reset(void) {
    cur_len     = 0;
    cur_word[0] = '\0';
    for (int i = 0; i < PRED_CTX; i++) ctx[i] = PRED_EOS;
    sentence_end   = true;
    space_absorbed = false;
    job_restart();
    refresh();
}

void pred_lost_track(void) {
    if (cur_len == 0 && ctx[PRED_CTX - 1] == PRED_EOS && ctx[0] == PRED_EOS) return;
    cur_len     = 0;
    cur_word[0] = '\0';
    for (int i = 0; i < PRED_CTX; i++) ctx[i] = PRED_EOS;
    sentence_end   = false; /* we do not know, so never auto-capitalise */
    space_absorbed = false;
    job_restart();
    refresh();
}

void pred_type_letter(char c) {
    if (c == '\'' && cur_len == 0) { /* an opening quote, not "don't" */
        pred_delimiter(c);
        return;
    }
    space_absorbed = false;
    if (cur_len < PRED_WORD_MAX) {
        cur_word[cur_len++] = c;
        cur_word[cur_len]   = '\0';
    }
    refresh();
}

void pred_backspace(void) {
    if (cur_len > 0) {
        cur_word[--cur_len] = '\0';
        refresh();
    } else {
        /* deleting into the previous word: we no longer know where we are */
        suggestions_clear();
        memset(pred_hint, 0, sizeof pred_hint);
        pred_gen++;
    }
}

void pred_delimiter(char c) {
    if (cur_len == 0 && space_absorbed) {
        space_absorbed = false;
        if (c == ' ') return; /* already accounted for; suggestions still right */
    }

    bool closes  = (c == '.' || c == '!' || c == '?');
    bool changed = false;

    /* A finished word is the only thing that carries context. A separator
     * pressed with no word in progress ("world. " -> the trailing space) must
     * not push a second copy, or the context reads "world world". */
    if (cur_len > 0) {
        push_ctx(dict_lookup(cur_word));
        cur_len      = 0;
        cur_word[0]  = '\0';
        sentence_end = false; /* a word followed by a space is mid-sentence */
        changed      = true;
    }

    if (closes) {
        if (ctx[PRED_CTX - 1] != PRED_EOS) push_ctx(PRED_EOS);
        sentence_end = true; /* survives the space that follows the period */
        changed      = true;
    } else if (c != ' ') {
        sentence_end = false;
    }

    if (changed) {
        job_restart();
        refresh();
    }
}

void pred_select_next(void) {
    if (pred_sugg.count) {
        pred_sugg.selected = (pred_sugg.selected + 1) % pred_sugg.count;
        pred_gen++;
    }
}

bool pred_accept(uint8_t i, char *out, int out_len, bool *capitalise) {
    if (i >= pred_sugg.count || out_len < 2) return false;
    char w[PRED_WORD_MAX + 1];
    strcpy(w, pred_sugg.word[i]);

    if (cur_len > 0) {
        /* finishing a word: only the missing tail goes to the host */
        const char *tail = w + cur_len;
        if ((int)strlen(tail) + 1 > out_len) return false;
        strcpy(out, tail);
        *capitalise = false;
        size_t n    = strlen(w);
        memcpy(cur_word, w, n + 1);
        cur_len = (uint8_t)n;
        refresh(); /* the word is complete now: the hint points at space */
        return true;
    }

    /* inserting a whole predicted word: the word plus the space after it */
    int n = (int)strlen(w);
    if (n + 2 > out_len) return false;
    *capitalise = sentence_end;
    strcpy(out, w);
    out[n]     = ' ';
    out[n + 1] = '\0';

    push_ctx(dict_lookup(w));
    sentence_end   = false;
    space_absorbed = true;
    job_restart();
    refresh();
    return true;
}

uint32_t pred_evals(void) { return evals; }

/* ------------------------------------------------------- host-side test hooks */

void pred_debug_top3(const uint16_t *ids, uint16_t out[3]) {
    memcpy(job_ctx, ids, sizeof job_ctx);
    job = J_EMBED;
    while (job != J_IDLE) job_step();
    memcpy(out, top3, sizeof top3);
}

uint16_t    pred_debug_lookup(const char *w) { return dict_lookup(w); }
const char *pred_debug_word(uint16_t rank) { return word_for_rank(rank); }
int         pred_debug_sorted_pos(const char *w) { return dict_lower_bound(w); }
