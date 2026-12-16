/* pred_qmk.c - glue between QMK and the predictor.
 *
 * Input: instead of guessing characters from key events, we watch the USB
 * keyboard reports on their way to the host. That sees exactly what the
 * computer receives, including letters produced by tap dances, combos, macros
 * and mod-taps, which never reach process_record_user() as plain keycodes.
 *
 * Output: suggestions on the master's LCD, and a light on the keys most likely
 * to be pressed next. The master knows the whole keymap, so it computes a level
 * for every LED and sends the other half its share over the split link.
 *
 * Custom keycodes are exposed to Vial so keys are assigned in the Vial UI.
 */
#include QMK_KEYBOARD_H
#include <stdio.h>
#include <string.h>
#include "host.h"
#include "host_driver.h"
#include "transactions.h"
#include "split_util.h"
#include "dynamic_keymap.h"
#include "pred.h"
#include "pred_ui.h"

enum pred_keycodes {
    PRED_ACCEPT = QK_KB_0,
    PRED_NEXT,
    PRED_TOGGLE,
    PRED_LIGHTS,
    PRED_COLOUR,
    PRED_BRIGHT,
    PRED_KEYS,
};

/* Light settings, kept in the EEPROM user dword. All-zero is the default, so a
 * board whose EEPROM was just reset behaves sensibly with no migration. */
typedef union {
    uint32_t raw;
    struct {
        bool    lights_off : 1;
        uint8_t colour : 4; /* index into colours[], 0 = follow the RGB effect */
        uint8_t bright : 2; /* index into brights[] */
        uint8_t keys : 2;   /* light 3, 2 or 1 keys */
    };
} pred_cfg_t;

static pred_cfg_t cfg;

typedef struct {
    const char *name;
    uint8_t     hue;
} colour_t;

static const colour_t colours[] = {
    {"auto", 0}, {"red", 0}, {"orange", 21}, {"yellow", 43}, {"green", 85},
    {"cyan", 128}, {"blue", 170}, {"purple", 191}, {"pink", 224},
};
#define N_COLOURS (sizeof colours / sizeof colours[0])
static const uint8_t brights[4] = {100, 75, 50, 25};

static bool pred_on = true;
#define lights_on (!cfg.lights_off)
/* send_string() goes through the same report path; never feed it back in */
static bool injecting = false;

/* ------------------------------------------------------------------ timing */

/* RP2040 free-running microsecond timer (TIMERAWL) */
static inline uint32_t now_us(void) { return *(volatile uint32_t *)0x40054028; }

static uint32_t job_us, eval_us, slice_us, slice_max_us;

uint32_t pred_eval_us(void) { return eval_us; }
uint32_t pred_slice_max_us(void) { return slice_max_us; }

/* ------------------------------------------------- capture from USB reports */

#define RING 32
static uint8_t ring_kc[RING], ring_mod[RING];
static uint8_t ring_head, ring_tail;

static void ring_push(uint8_t kc, uint8_t mods) {
    uint8_t next = (uint8_t)((ring_head + 1) % RING);
    if (next == ring_tail) return; /* full: drop, the predictor will resync */
    ring_kc[ring_head]  = kc;
    ring_mod[ring_head] = mods;
    ring_head           = next;
}

static host_driver_t  hooked;
static host_driver_t *host_orig;
static uint8_t        prev_keys[KEYBOARD_REPORT_KEYS];

static void hook_send_keyboard(report_keyboard_t *r) {
    host_orig->send_keyboard(r);
    if (!injecting) {
        for (int i = 0; i < KEYBOARD_REPORT_KEYS; i++) {
            uint8_t k = r->keys[i];
            if (!k) continue;
            bool held = false;
            for (int j = 0; j < KEYBOARD_REPORT_KEYS; j++)
                if (prev_keys[j] == k) held = true;
            if (!held) ring_push(k, r->mods);
        }
    }
    memcpy(prev_keys, r->keys, sizeof prev_keys);
}

#ifdef NKRO_ENABLE
static uint8_t prev_bits[NKRO_REPORT_BITS];

static void hook_send_nkro(report_nkro_t *r) {
    host_orig->send_nkro(r);
    if (!injecting) {
        for (int i = 0; i < NKRO_REPORT_BITS; i++) {
            uint8_t fresh = r->bits[i] & (uint8_t)~prev_bits[i];
            for (int b = 0; b < 8; b++)
                if (fresh & (1 << b)) ring_push((uint8_t)(i * 8 + b), r->mods);
        }
    }
    memcpy(prev_bits, r->bits, sizeof prev_bits);
}
#endif

/* protocol_post_init() installs the USB driver after keyboard_post_init_user()
 * has already run, so we wrap it lazily from the main loop. */
static void hook_install(void) {
    host_driver_t *d = host_get_driver();
    if (!d || d == &hooked) return;
    host_orig            = d;
    hooked               = *d;
    hooked.send_keyboard = hook_send_keyboard;
#ifdef NKRO_ENABLE
    hooked.send_nkro = hook_send_nkro;
#endif
    host_set_driver(&hooked);
}

#define SHIFTS (MOD_BIT(KC_LSFT) | MOD_BIT(KC_RSFT))

static void feed(uint8_t kc, uint8_t mods) {
    bool shift = mods & SHIFTS;
    if (mods & ~SHIFTS) { /* Ctrl/Alt/GUI: a shortcut, the text changed in ways we can't see */
        pred_lost_track();
        return;
    }
    if (kc >= KC_A && kc <= KC_Z) {
        pred_type_letter((char)('a' + (kc - KC_A)));
        return;
    }
    switch (kc) {
        case KC_SPC: pred_delimiter(' '); return;
        case KC_ENT:
        case KC_KP_ENTER: pred_delimiter('\n'); return;
        case KC_BSPC: pred_backspace(); return;
        case KC_DOT: pred_delimiter(shift ? '>' : '.'); return;
        case KC_SLSH: pred_delimiter(shift ? '?' : '/'); return;
        case KC_1: pred_delimiter(shift ? '!' : '1'); return;
        case KC_QUOT:
            if (shift)
                pred_delimiter('"');
            else
                pred_type_letter('\''); /* "don't"; an opening quote is handled inside */
            return;
        case KC_TAB:
        case KC_LEFT:
        case KC_RIGHT:
        case KC_UP:
        case KC_DOWN:
        case KC_HOME:
        case KC_END:
        case KC_PGUP:
        case KC_PGDN:
        case KC_DEL: pred_lost_track(); return;
        default: break;
    }
    if ((kc >= KC_1 && kc <= KC_0) || (kc >= KC_MINS && kc <= KC_SLSH)) pred_delimiter(',');
    /* everything else (Esc, F-keys, media) does not touch the text */
}

static void drain(void) {
    while (ring_tail != ring_head) {
        uint8_t kc = ring_kc[ring_tail], mods = ring_mod[ring_tail];
        ring_tail  = (uint8_t)((ring_tail + 1) % RING);
        if (pred_on) feed(kc, mods);
    }
}

/* ------------------------------------------------------------------ lights */

static uint32_t lights_seen_gen = UINT32_MAX;

static const uint8_t split_count[2] = RGB_MATRIX_SPLIT;
static uint8_t       led_level[RGB_MATRIX_LED_COUNT]; /* 0..15 */
static bool          sync_dirty;
/* what the indicators actually use; on the slave these come from the master */
static uint8_t       show_hue, show_bright = 100;

static uint8_t hint_hue(void) {
    /* "auto": the complement of the running effect, so the hint stands out */
    return cfg.colour ? colours[cfg.colour].hue : (uint8_t)(rgb_matrix_get_hue() + 128);
}

/* The letter a key actually types when tapped: unwraps mod-taps, layer-taps
 * and Vial tap dances (your home-row S/D/K/L are tap dances). */
static uint16_t tap_keycode(uint16_t kc) {
    if (IS_QK_MOD_TAP(kc)) return QK_MOD_TAP_GET_TAP_KEYCODE(kc);
    if (IS_QK_LAYER_TAP(kc)) return QK_LAYER_TAP_GET_TAP_KEYCODE(kc);
#ifdef VIAL_TAP_DANCE_ENABLE
    if (IS_QK_TAP_DANCE(kc)) {
        vial_tap_dance_entry_t td;
        if (dynamic_keymap_get_tap_dance(QK_TAP_DANCE_GET_INDEX(kc), &td) == 0) return td.on_tap;
    }
#endif
    return kc;
}

static void lights_compute(void) {
    uint8_t next[RGB_MATRIX_LED_COUNT];
    memset(next, 0, sizeof next);

    /* pred_hint lights up to three keys; keep the strongest 3 - cfg.keys */
    uint8_t hint[PRED_HINT_N];
    memcpy(hint, pred_hint, sizeof hint);
    for (uint8_t keep = 3 - cfg.keys;;) {
        uint8_t n = 0;
        for (int c = 0; c < PRED_HINT_N; c++)
            if (hint[c]) n++;
        if (n <= keep) break;
        int weakest = -1;
        for (int c = 0; c < PRED_HINT_N; c++)
            if (hint[c] && (weakest < 0 || hint[c] < hint[weakest])) weakest = c;
        hint[weakest] = 0;
    }

    if (pred_on && lights_on) {
        for (uint8_t r = 0; r < MATRIX_ROWS; r++) {
            for (uint8_t c = 0; c < MATRIX_COLS; c++) {
                uint8_t led = g_led_config.matrix_co[r][c];
                if (led == NO_LED || led >= RGB_MATRIX_LED_COUNT) continue;
                keypos_t k  = {.row = r, .col = c};
                uint16_t kc = tap_keycode(keymap_key_to_keycode(layer_switch_get_layer(k), k));
                if (kc >= KC_A && kc <= KC_Z)
                    next[led] = hint[kc - KC_A];
                else if (kc == KC_SPC)
                    next[led] = hint[PRED_HINT_END];
            }
        }
    }
    if (memcmp(next, led_level, sizeof next)) {
        memcpy(led_level, next, sizeof next);
        sync_dirty = true;
    }
}

/* LEDs [first, first+n) belong to the half that is NOT running this code */
static void other_half(uint8_t *first, uint8_t *n) {
    if (is_keyboard_left()) {
        *first = split_count[0];
        *n     = split_count[1];
    } else {
        *first = 0;
        *n     = split_count[0];
    }
}

#define SYNC_MAX_LEDS 48
typedef struct {
    uint8_t nib[SYNC_MAX_LEDS / 2];
    uint8_t hue;
    uint8_t bright; /* percent */
} pred_sync_t;
_Static_assert(sizeof(pred_sync_t) <= RPC_M2S_BUFFER_SIZE, "sync message too large");

static void sync_send(void) {
    pred_sync_t m;
    uint8_t     first, n;
    memset(&m, 0, sizeof m);
    other_half(&first, &n);
    m.hue    = show_hue;
    m.bright = show_bright;
    for (uint8_t i = 0; i < n && i < SYNC_MAX_LEDS; i++) m.nib[i / 2] |= (uint8_t)((led_level[first + i] & 15) << ((i & 1) * 4));
    if (transaction_rpc_send(PRED_SYNC, sizeof m, &m)) sync_dirty = false;
}

/* runs on the slave: our own LEDs are the master's "other half" */
static void sync_recv(uint8_t in_len, const void *in, uint8_t out_len, void *out) {
    const pred_sync_t *m = (const pred_sync_t *)in;
    uint8_t            first = is_keyboard_left() ? 0 : split_count[0];
    uint8_t            n     = is_keyboard_left() ? split_count[0] : split_count[1];
    for (uint8_t i = 0; i < n && i < SYNC_MAX_LEDS; i++) led_level[first + i] = (m->nib[i / 2] >> ((i & 1) * 4)) & 15;
    show_hue    = m->hue;
    show_bright = m->bright;
}

bool rgb_matrix_indicators_advanced_user(uint8_t led_min, uint8_t led_max) {
    for (uint8_t i = led_min; i < led_max && i < RGB_MATRIX_LED_COUNT; i++) {
        uint8_t lvl = led_level[i];
        if (!lvl) continue;
        uint8_t v = (uint8_t)((uint32_t)RGB_MATRIX_MAXIMUM_BRIGHTNESS * lvl * show_bright / (15 * 100));
        rgb_t   c = hsv_to_rgb((hsv_t){show_hue, 255, v});
        rgb_matrix_set_color(i, c.r, c.g, c.b);
    }
    return false;
}

/* ------------------------------------------------------------------- keys */

static void cfg_changed(const char *what) {
    eeconfig_update_user(cfg.raw);
    pred_ui_toast(what);
    lights_seen_gen = UINT32_MAX; /* recompute and resend right away */
}

static void accept_selected(void) {
    char out[PRED_WORD_MAX + 4];
    bool capitalise = false;
    if (!pred_accept(pred_sugg.selected, out, sizeof out, &capitalise)) return;
    if (capitalise && out[0] >= 'a' && out[0] <= 'z') out[0] -= ('a' - 'A');
    injecting = true;
    send_string(out);
    injecting = false;
}

bool process_record_user(uint16_t keycode, keyrecord_t *record) {
    if (keycode < PRED_ACCEPT || keycode > PRED_KEYS) return true;
    if (!record->event.pressed) return false;

    switch (keycode) {
        case PRED_ACCEPT:
            drain(); /* a tap dance resolved by this very press is still queued */
            if (pred_on) accept_selected();
            break;
        case PRED_NEXT:
            pred_select_next();
            break;
        case PRED_TOGGLE:
            pred_on = !pred_on;
            pred_reset();
            break;
        case PRED_LIGHTS:
            cfg.lights_off = !cfg.lights_off;
            cfg_changed(cfg.lights_off ? "lights off" : "lights on");
            break;
        case PRED_COLOUR: { /* Shift goes backwards */
            bool back  = get_mods() & MOD_MASK_SHIFT;
            cfg.colour = (uint8_t)((cfg.colour + (back ? N_COLOURS - 1 : 1)) % N_COLOURS);
            cfg_changed(colours[cfg.colour].name);
            break;
        }
        case PRED_BRIGHT: {
            static char msg[12];
            cfg.bright = (uint8_t)((cfg.bright + 1) % 4);
            snprintf(msg, sizeof msg, "%u%%", brights[cfg.bright]);
            cfg_changed(msg);
            break;
        }
        case PRED_KEYS: {
            static char msg[12];
            cfg.keys = (uint8_t)((cfg.keys + 1) % 3);
            snprintf(msg, sizeof msg, "%u key%s", 3 - cfg.keys, cfg.keys == 2 ? "" : "s");
            cfg_changed(msg);
            break;
        }
    }
    return false;
}

/* -------------------------------------------------------------- main loop */

static uint32_t lights_timer, sync_timer;

void housekeeping_task_user(void) {
    if (!is_keyboard_master()) return;

    hook_install();
    drain();

    /* one bounded slice of inference per pass */
    if (pred_on && pred_busy()) {
        if (job_us == 0) slice_us = 0;
        uint32_t t0   = now_us();
        bool     more = pred_service();
        uint32_t dt   = now_us() - t0;
        job_us += dt;
        if (dt > slice_us) slice_us = dt;
        if (!more) {
            eval_us      = job_us;
            slice_max_us = slice_us;
            job_us       = 0;
        }
    }

    /* recompute key levels when the hint changes, and twice a second anyway
     * (layer changes, keymap edits in Vial) */
    if (pred_gen != lights_seen_gen || timer_elapsed32(lights_timer) > 500) {
        lights_seen_gen = pred_gen;
        lights_timer    = timer_read32();
        lights_compute();
        uint8_t h = hint_hue(), b = brights[cfg.bright];
        if (h != show_hue || b != show_bright) {
            show_hue    = h;
            show_bright = b;
            sync_dirty  = true;
        }
    }
    if (is_transport_connected() && ((sync_dirty && timer_elapsed32(sync_timer) > 15) || timer_elapsed32(sync_timer) > 1000)) {
        sync_timer = timer_read32();
        sync_send();
    }
}

void keyboard_post_init_user(void) {
    transaction_register_rpc(PRED_SYNC, sync_recv);
    cfg.raw = eeconfig_read_user();
    if (cfg.colour >= N_COLOURS) cfg.colour = 0;
    if (cfg.keys > 2) cfg.keys = 0;
    pred_reset();
}

/* ------------------------------------------------------------------ panel */

static uint32_t pred_ui_callback(uint32_t trigger_time, void *cb_arg) {
    pred_ui_task();
    return 20;
}

/* Take over the master half's panel. Returning true leaves the vendor UI alone.
 * display_init_kb() stops right here when we return false, so it never
 * schedules its own refresh timer: ours drives the panel. */
bool display_init_user(void) {
    if (!is_keyboard_master()) return true;
    pred_ui_init();
    defer_exec(20, pred_ui_callback, NULL);
    return false;
}

bool display_task_user(void) { return !is_keyboard_master(); }
