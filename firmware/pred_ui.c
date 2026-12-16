/* pred_ui.c - the prediction panel on the master half's ST7789.
 *
 * The panel is split into slots (header, three suggestions, footer) and each
 * pass redraws at most ONE slot whose content changed, flushing only that strip
 * over SPI. A full-screen flush is 64 KB and blocks the main loop for ~17 ms,
 * long enough to miss a quick keypress; a single slot is a few KB.
 */
#include QMK_KEYBOARD_H
#include <stdio.h>
#include "qp.h"
#include "painter/generic/qp_surface.h"
#include "pred.h"
#include "pred_ui.h"

#define LCD_W 135
#define LCD_H 240

extern painter_device_t      lcd;
extern painter_device_t      surface;
extern painter_font_handle_t pixellari_18;

uint32_t pred_eval_us(void);
uint32_t pred_slice_max_us(void);

enum { SLOT_HEAD, SLOT_S0, SLOT_S1, SLOT_S2, SLOT_FOOT, SLOT_N };

static const uint8_t slot_y[SLOT_N] = {0, 66, 94, 122, 212};
static const uint8_t slot_h[SLOT_N] = {28, 28, 28, 28, 28};

static uint32_t drawn[SLOT_N];

#define TOAST_MS 1500
static const char *toast_msg;
static uint32_t    toast_at;

static bool toast_live(void) { return toast_msg && timer_elapsed32(toast_at) < TOAST_MS; }

void pred_ui_toast(const char *msg) {
    toast_msg = msg;
    toast_at  = timer_read32();
}
static bool     all_dirty = true;

static uint32_t fnv(uint32_t h, uint32_t v) { return (h ^ v) * 16777619u; }

static uint32_t fnv_str(uint32_t h, const char *s) {
    while (*s) h = fnv(h, (uint8_t)*s++);
    return h;
}

static uint32_t slot_hash(int s) {
    uint32_t h = 2166136261u;
    h          = fnv(h, rgb_matrix_get_hue());
    switch (s) {
        case SLOT_HEAD:
            if (toast_live()) {
                h = fnv_str(fnv(h, toast_at), toast_msg);
                break;
            }
            h = fnv(h, get_highest_layer(layer_state));
            h = fnv(h, get_current_wpm());
            break;
        case SLOT_FOOT:
            h = fnv(h, host_keyboard_led_state().caps_lock);
            h = fnv(h, pred_eval_us() / 100);
            h = fnv(h, pred_slice_max_us() / 100);
            break;
        default: {
            int i = s - SLOT_S0;
            h     = fnv(h, i < pred_sugg.count);
            h     = fnv(h, i == pred_sugg.selected);
            if (i < pred_sugg.count) h = fnv_str(h, pred_sugg.word[i]);
            break;
        }
    }
    return h;
}

static void text(uint16_t x, uint16_t y, const char *s, uint8_t v) { qp_drawtext_recolor(surface, x, y, pixellari_18, s, 0, 0, v, 0, 0, 0); }

static void slot_draw(int s) {
    uint16_t y = slot_y[s];
    qp_rect(surface, 0, y, LCD_W - 1, y + slot_h[s] - 1, 0, 0, 0, true);
    char buf[24];

    switch (s) {
        case SLOT_HEAD:
            if (toast_live()) {
                text((LCD_W - qp_textwidth(pixellari_18, toast_msg)) / 2, y + 6, toast_msg, 255);
                break;
            }
            snprintf(buf, sizeof buf, "L%d", get_highest_layer(layer_state));
            text(6, y + 6, buf, 140);
            snprintf(buf, sizeof buf, "%d", get_current_wpm());
            text(LCD_W - 6 - qp_textwidth(pixellari_18, buf), y + 6, buf, 140);
            break;

        case SLOT_FOOT: {
            led_t leds = host_keyboard_led_state();
            text(6, y + 4, leds.caps_lock ? "CAP" : "cap", leds.caps_lock ? 220 : 60);
            /* model time per word, and the longest single stall it caused */
            unsigned e = (unsigned)(pred_eval_us() / 1000), m = (unsigned)(pred_slice_max_us() / 100);
            snprintf(buf, sizeof buf, "%u/%u.%u", e, m / 10, m % 10);
            text(LCD_W - 6 - qp_textwidth(pixellari_18, buf), y + 4, buf, 60);
            break;
        }

        default: {
            int  i   = s - SLOT_S0;
            if (i >= pred_sugg.count) break;
            bool    sel = (i == pred_sugg.selected);
            uint8_t hue = rgb_matrix_get_hue();
            if (sel) {
                qp_rect(surface, 0, y, LCD_W - 1, y + slot_h[s] - 1, hue, 170, 190, true);
                qp_drawtext_recolor(surface, 8, y + 4, pixellari_18, pred_sugg.word[i], 0, 0, 0, hue, 170, 190);
            } else {
                text(8, y + 4, pred_sugg.word[i], 220);
            }
            char n[2] = {(char)('1' + i), 0};
            if (sel)
                qp_drawtext_recolor(surface, LCD_W - 14, y + 4, pixellari_18, n, 0, 0, 0, hue, 170, 190);
            else
                text(LCD_W - 14, y + 4, n, 90);
            break;
        }
    }
}

void pred_ui_dirty(void) { all_dirty = true; }

void pred_ui_init(void) {
    qp_rect(surface, 0, 0, LCD_W - 1, LCD_H - 1, 0, 0, 0, true);
    for (int s = 0; s < SLOT_N; s++) {
        slot_draw(s);
        drawn[s] = slot_hash(s);
    }
    qp_surface_draw(surface, lcd, 52, 40, true);
    all_dirty = false;
}

void pred_ui_task(void) {
    if (all_dirty) {
        pred_ui_init();
        return;
    }
    for (int s = 0; s < SLOT_N; s++) {
        uint32_t h = slot_hash(s);
        if (h == drawn[s]) continue;
        slot_draw(s);
        drawn[s] = h;
        qp_surface_draw(surface, lcd, 52, 40, false); /* only the dirty strip */
        return;                                      /* one slot per pass */
    }
}
