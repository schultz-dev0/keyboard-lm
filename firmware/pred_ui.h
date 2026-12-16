/* pred_ui.h - suggestion panel for the master half's ST7789. */
#pragma once
#include <stdbool.h>

void pred_ui_init(void);
void pred_ui_task(void);
void pred_ui_dirty(void);
/* show a short message in the header for a moment (setting changes) */
void pred_ui_toast(const char *msg);
