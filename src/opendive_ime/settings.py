"""Compact GNOME-style GTK4 + libadwaita settings window for openDive Voice IME."""

from __future__ import annotations

import json
import logging
import sys
import threading
from typing import Any, Callable

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")
gi.require_version("Adw", "1")
gi.require_version("Pango", "1.0")
gi.require_version("PangoCairo", "1.0")
from gi.repository import Adw, Gdk, Gio, GLib, Gtk, Pango, PangoCairo  # noqa: E402

import cairo  # noqa: E402

from opendive_ime.config import (  # noqa: E402
    DEFAULT_CORRECTION_PROMPT,
    ImeConfig,
    load_config,
    state_dir,
    write_autostart,
)
from opendive_ime.hotkey import (  # noqa: E402
    ime_command_prefix,
    is_valid_accelerator,
    normalize_accelerator,
    pretty_accelerator,
    register_ime_hotkeys,
)
from opendive_ime.ibus_inline import (  # noqa: E402
    ensure_engine_registered,
    ensure_gnome_input_source,
    engine_registered,
    install_component,
)
from opendive_ime.models_download import (  # noqa: E402
    download_recommended_models,
    model_status,
)
from opendive_ime.translations import tr  # noqa: E402
from opendive_ime.theme import (  # noqa: E402
    GNOME_ACCENT_LABELS,
    GNOME_ACCENTS,
    parse_hex_color,
    resolve_palette,
    rgb_to_hex,
)

logger = logging.getLogger(__name__)

APP_ID = "org.opendive.ImeSettings"
IME_BUS_NAME = "org.opendive.Ime"
IME_OBJECT_PATH = "/org/opendive/Ime"
IME_IFACE = "org.opendive.Ime"

DEVICES = ["NPU", "GPU", "CPU"]
BACKENDS = ["auto", "backend_csc", "backend_llm", "backend_rules"]
BACKEND_VALUES = ["auto", "csc", "llm", "rules"]
BACKEND_SHORT = {"auto": "auto", "csc": "backend_csc", "llm": "backend_llm", "rules": "backend_rules"}
MODE_LABEL_KEYS = ["mode_capsule", "mode_inline"]
MODE_VALUES = ["capsule", "inline"]
ASR_LANG_LABEL_KEYS = ["auto", "lang_zh", "lang_en"]
ASR_LANG_VALUES = ["auto", "zh", "en"]
SCHEME_LABEL_KEYS = ["theme_auto", "theme_light", "theme_dark"]
SCHEME_VALUES = ["auto", "light", "dark"]
ACCENT_COLOR_KEYS = [f"color_{name}" for name, _label in GNOME_ACCENT_LABELS]
ACCENT_VALUE_KEYS = [name for name, _label in GNOME_ACCENT_LABELS]

_MODIFIER_KEYVALS = {
    "Shift_L", "Shift_R", "Control_L", "Control_R", "Alt_L", "Alt_R",
    "Super_L", "Super_R", "Meta_L", "Meta_R", "ISO_Level3_Shift",
    "ISO_Level5_Shift", "Caps_Lock", "Num_Lock", "Scroll_Lock", "Hyper_L", "Hyper_R",
}


def _spin(title: str, value: float, lower: float, upper: float, step: float, digits: int) -> Any:
    adj = Gtk.Adjustment(value=float(value), lower=float(lower), upper=float(upper), step_increment=float(step), page_increment=float(step) * 5)
    row = Adw.SpinRow.new(adj, float(step), int(digits))
    row.set_title(title)
    return row


def _icon_btn(icon: str, cb: Callable[..., None], tip: str) -> Any:
    btn = Gtk.Button.new_from_icon_name(icon)
    btn.set_tooltip_text(tip)
    btn.set_valign(Gtk.Align.CENTER)
    btn.add_css_class("flat")
    btn.connect("clicked", cb)
    return btn


def _text_btn(label: str, cb: Callable[..., None]) -> Any:
    btn = Gtk.Button(label=label)
    btn.set_valign(Gtk.Align.CENTER)
    btn.add_css_class("flat")
    btn.connect("clicked", cb)
    return btn


class SettingsWindow(Adw.ApplicationWindow):
    def __init__(self, app: Adw.Application) -> None:
        super().__init__(application=app)
        self.set_title("openDive IME")
        self.set_default_size(580, 820)
        self.set_size_request(500, 520)
        self.cfg = load_config()
        self._lang = self.cfg.ui_language
        self.set_title(self._t("app_title"))
        self._download_busy = False
        self._preview_accent = self.cfg.accent_color
        self._preview_scheme = self.cfg.color_scheme
        self._engine_registered = False
        self._build_ui()
        self._populate()
        GLib.timeout_add(250, self._refresh_status)
        GLib.timeout_add(400, self._refresh_ibus_status)

    def _t(self, text: str) -> str:
        return tr(self._lang, text)

    def _retranslate(self) -> None:
        self._build_ui()
        self._populate()
        self._refresh_status()
        self._refresh_ibus_status()

    # ------------------------------------------------------------------- UI
    def _build_ui(self) -> None:
        self.set_title(self._t("app_title"))
        overlay = Adw.ToastOverlay()
        self.set_content(overlay)
        self._overlay = overlay
        toolbar = Adw.ToolbarView()
        overlay.set_child(toolbar)

        header = Adw.HeaderBar()
        header.set_title_widget(Adw.WindowTitle(title=self._t("app_title"), subtitle=self._t("app_subtitle")))
        save_btn = Gtk.Button(label=self._t("btn_save"))
        save_btn.add_css_class("suggested-action")
        save_btn.connect("clicked", self._on_save)
        header.pack_end(save_btn)
        header.pack_start(_text_btn(self._t("btn_defaults"), self._on_reset_defaults))
        toolbar.add_top_bar(header)

        page = Adw.PreferencesPage()
        toolbar.set_content(page)

        # --- 快捷键 ---
        g = Adw.PreferencesGroup(title=self._t("group_shortcuts"))
        page.add(g)
        self.row_voice_key = self._hotkey_row(self._t("row_voice_input"), "voice")
        self.row_ocr_key = self._hotkey_row(self._t("row_ocr"), "ocr")
        g.add(self.row_voice_key)
        g.add(self.row_ocr_key)

        # --- 输入模式 ---
        g = Adw.PreferencesGroup(title=self._t("group_input"))
        page.add(g)
        self.row_mode = Adw.ComboRow()
        self.row_mode.set_title(self._t("row_mode"))
        self.row_mode.set_model(Gtk.StringList.new([self._t(k) for k in MODE_LABEL_KEYS]))
        self.row_mode.connect("notify::selected", lambda *_: self._sync_mode_widgets())
        g.add(self.row_mode)
        self.sw_inline_auto = self._switch(self._t("row_inline_auto"))
        self.sw_inline_auto.set_tooltip_text(self._t("row_inline_auto_tip"))
        g.add(self.sw_inline_auto)
        self.row_ibus = Adw.ActionRow()
        self.row_ibus.set_title(self._t("row_ibus"))
        self.row_ibus.set_subtitle(self._t("checking"))
        self.row_ibus.add_suffix(_text_btn(self._t("btn_install_reload"), self._on_install_ibus))
        g.add(self.row_ibus)

        # --- 外观 ---
        g = Adw.PreferencesGroup(title=self._t("group_appearance"))
        page.add(g)
        self.row_accent = Adw.ComboRow()
        self.row_accent.set_title(self._t("row_accent"))
        self.row_accent.set_model(Gtk.StringList.new([self._t("accent_follow_gnome")] + [self._t(k) for k in ACCENT_COLOR_KEYS] + [self._t("accent_custom")]))
        self.row_accent.connect("notify::selected", self._on_accent_changed)
        g.add(self.row_accent)
        self.row_custom_color = Adw.ActionRow()
        self.row_custom_color.set_title(self._t("row_custom_color"))
        self._color_dialog = Gtk.ColorDialog.new()
        self._color_dialog.set_with_alpha(False)
        self.btn_custom_color = Gtk.ColorDialogButton.new(self._color_dialog)
        self.btn_custom_color.set_valign(Gtk.Align.CENTER)
        self.btn_custom_color.connect("notify::rgba", self._on_custom_color_changed)
        self.row_custom_color.add_suffix(self.btn_custom_color)
        g.add(self.row_custom_color)
        self.row_scheme = Adw.ComboRow()
        self.row_scheme.set_title(self._t("row_theme"))
        self.row_scheme.set_model(Gtk.StringList.new([self._t(k) for k in SCHEME_LABEL_KEYS]))
        self.row_scheme.connect("notify::selected", self._on_accent_changed)
        g.add(self.row_scheme)
        self.preview = Gtk.DrawingArea()
        self.preview.set_content_width(340)
        self.preview.set_content_height(54)
        self.preview.set_draw_func(self._draw_preview)
        self.preview.set_margin_top(6)
        self.preview.set_margin_bottom(6)
        g.add(self.preview)

        # --- 模型 ---
        g = Adw.PreferencesGroup(title=self._t("group_models"))
        page.add(g)
        self.row_asr_dir = self._dir_row(self._t("row_asr_dir"), self._t("dlg_choose_asr_dir"))
        self.row_corr_dir = self._dir_row(self._t("row_corr_dir"), self._t("dlg_choose_corr_dir"))
        self.row_ocr_dir = self._dir_row(self._t("row_ocr_dir"), self._t("dlg_choose_ocr_dir"))
        g.add(self.row_asr_dir)
        self.row_asr_lang = Adw.ComboRow()
        self.row_asr_lang.set_title(self._t("row_asr_lang"))
        self.row_asr_lang.set_model(Gtk.StringList.new([self._t(k) for k in ASR_LANG_LABEL_KEYS]))
        g.add(self.row_asr_lang)
        g.add(self.row_corr_dir)
        g.add(self.row_ocr_dir)

        self.row_device = Adw.ComboRow()
        self.row_device.set_title(self._t("row_device"))
        self.row_device.set_model(Gtk.StringList.new(DEVICES))
        g.add(self.row_device)

        self.row_unload = _spin(self._t("row_unload"), self.cfg.model_idle_unload_s, 0, 600, 5, 0)
        self.row_unload.set_tooltip_text(self._t("tip_unload"))
        g.add(self.row_unload)
        self.row_download = Adw.ActionRow()
        self.row_download.set_title(self._t("row_download"))
        self.row_download.set_subtitle("")
        self.row_download.add_suffix(_text_btn(self._t("btn_download"), self._on_download_models))
        g.add(self.row_download)

        # --- 选项 ---
        g = Adw.PreferencesGroup(title=self._t("group_options"))
        page.add(g)
        self.sw_correct = self._switch(self._t("sw_correct"))
        self.sw_auto_punct = self._switch(self._t("sw_auto_punctuation"))
        self.sw_strip_final_punct = self._switch(self._t("sw_strip_final_punct"))
        self.sw_terminal = self._switch(self._t("sw_terminal"))
        self.sw_restore = self._switch(self._t("sw_restore_clipboard"))
        self.sw_enter = self._switch(self._t("sw_enter"))
        self.sw_autostart = self._switch(self._t("sw_autostart"))
        for row in (self.sw_correct, self.sw_auto_punct, self.sw_strip_final_punct, self.sw_terminal, self.sw_restore, self.sw_enter, self.sw_autostart):
            g.add(row)
        self.sw_show_tray = self._switch(self._t("sw_show_tray"))
        g.add(self.sw_show_tray)
        self.row_lang = Adw.ComboRow()
        self.row_lang.set_title(self._t("row_ui_language"))
        self.row_lang.set_model(Gtk.StringList.new([self._t("lang_zh"), "English"]))
        g.add(self.row_lang)
        self.row_silence = _spin(self._t("row_silence"), self.cfg.auto_stop_silence_s, 0.4, 3.5, 0.1, 1)
        g.add(self.row_silence)
        self.row_dot = _spin(self._t("row_dot_linger"), self.cfg.dot_linger_s, 0, 30, 0.5, 1)
        self.row_dot.set_tooltip_text(self._t("tip_dot_linger"))
        g.add(self.row_dot)
        row_pos = Adw.ActionRow()
        row_pos.set_title(self._t("row_capsule_pos"))
        row_pos.add_suffix(_text_btn(self._t("btn_reset"), self._on_reset_position))
        g.add(row_pos)

        # --- 高级（折叠） ---
        g = Adw.PreferencesGroup()
        page.add(g)
        self.exp_adv = Adw.ExpanderRow()
        self.exp_adv.set_title(self._t("group_advanced"))
        g.add(self.exp_adv)

        self.row_backend = Adw.ComboRow()
        self.row_backend.set_title(self._t("row_backend"))
        self.row_backend.set_model(Gtk.StringList.new([self._t(k) for k in BACKENDS]))
        self.exp_adv.add_row(self.row_backend)

        self.row_threshold = _spin(self._t("row_threshold"), self.cfg.correction_threshold, 0.3, 0.95, 0.05, 2)
        self.exp_adv.add_row(self.row_threshold)
        self.row_llm_model = self._file_row(self._t("row_gguf_model"), self._t("dlg_choose_gguf"))
        self.row_llm_server = self._file_row(self._t("row_llama_server"), self._t("dlg_choose_llama"))
        self.exp_adv.add_row(self.row_llm_model)
        self.exp_adv.add_row(self.row_llm_server)
        self.row_collapse = _spin(self._t("row_result_hold"), self.cfg.collapse_delay_s, 0.5, 8.0, 0.1, 1)
        self.exp_adv.add_row(self.row_collapse)
        self.row_max_record = _spin(self._t("row_max_record"), self.cfg.max_record_s, 5, 300, 1, 0)
        self.exp_adv.add_row(self.row_max_record)
        self.sw_space = self._switch(self._t("sw_append_space"))
        self.exp_adv.add_row(self.sw_space)

        # --- 词典 ---
        g = Adw.PreferencesGroup(title=self._t("group_dictionary"))
        page.add(g)
        self.tv_dict = self._make_textview(72)
        g.add(self.tv_dict)

        # --- 状态 ---
        g = Adw.PreferencesGroup(title=self._t("group_status"))
        page.add(g)
        self.row_st_asr = Adw.ActionRow()
        self.row_st_asr.set_title(self._t("speech"))
        self.row_st_corr = Adw.ActionRow()
        self.row_st_corr.set_title(self._t("correction"))
        self.row_st_ocr = Adw.ActionRow()
        self.row_st_ocr.set_title(self._t("ocr"))
        self.row_st_inline = Adw.ActionRow()
        self.row_st_inline.set_title(self._t("inline"))
        for row in (self.row_st_asr, self.row_st_corr, self.row_st_ocr, self.row_st_inline):
            row.set_subtitle(self._t("state_unloaded"))
            g.add(row)

    def _switch(self, title: str) -> Any:
        row = Adw.SwitchRow()
        row.set_title(title)
        return row

    def _dir_row(self, title: str, dialog_title: str) -> Any:
        row = Adw.EntryRow()
        row.set_title(title)
        row.set_show_apply_button(False)
        row.add_suffix(_icon_btn("folder-open-symbolic", lambda *_: self._choose_folder(row, dialog_title), self._t("dlg_choose_folder")))
        return row

    def _file_row(self, title: str, dialog_title: str) -> Any:
        row = Adw.EntryRow()
        row.set_title(title)
        row.set_show_apply_button(False)
        row.add_suffix(_icon_btn("document-open-symbolic", lambda *_: self._choose_file(row, dialog_title), self._t("dlg_choose_file")))
        return row

    def _hotkey_row(self, title: str, which: str) -> Any:
        row = Adw.ActionRow()
        row.set_title(title)
        row.add_suffix(_text_btn(self._t("btn_change"), lambda *_: self._capture_hotkey(which)))
        row.add_suffix(_text_btn(self._t("btn_clear"), lambda *_: self._clear_hotkey(which)))
        return row

    def _make_textview(self, height: int) -> Any:
        sw = Gtk.ScrolledWindow()
        sw.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        sw.set_min_content_height(height)
        sw.set_margin_top(6)
        sw.set_margin_bottom(6)
        sw.set_margin_start(6)
        sw.set_margin_end(6)
        tv = Gtk.TextView()
        tv.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        tv.set_left_margin(8)
        tv.set_right_margin(8)
        tv.set_top_margin(6)
        tv.set_bottom_margin(6)
        tv.add_css_class("view")
        sw.set_child(tv)
        frame = Gtk.Frame()
        frame.add_css_class("view")
        frame.set_child(sw)
        return frame

    def _tv(self, frame: Any) -> Any:
        try:
            return frame.get_child().get_child()
        except Exception:
            return None

    # ----------------------------------------------------------- appearance
    def _sync_mode_widgets(self) -> None:
        inline = int(self.row_mode.get_selected()) == 1
        self.sw_inline_auto.set_sensitive(inline)
        self.row_ibus.set_sensitive(inline)

    def _on_accent_changed(self, *_args: Any) -> None:
        idx = int(self.row_accent.get_selected())
        if idx == 0:
            self._preview_accent = "system"
        elif 1 <= idx <= len(GNOME_ACCENT_LABELS):
            self._preview_accent = GNOME_ACCENT_LABELS[idx - 1][0]
        else:
            self._preview_accent = self._rgba_to_hex(self.btn_custom_color.get_rgba())
        self._preview_scheme = SCHEME_VALUES[max(0, min(2, int(self.row_scheme.get_selected())))]
        self.row_custom_color.set_visible(idx == len(ACCENT_COLOR_KEYS) + 1)
        self.preview.queue_draw()

    def _on_custom_color_changed(self, *_args: Any) -> None:
        if int(self.row_accent.get_selected()) == len(ACCENT_COLOR_KEYS) + 1:
            self._preview_accent = self._rgba_to_hex(self.btn_custom_color.get_rgba())
            self.preview.queue_draw()

    @staticmethod
    def _rgba_to_hex(rgba: Any) -> str:
        return rgb_to_hex((float(rgba.red), float(rgba.green), float(rgba.blue)))

    @staticmethod
    def _rounded(cr: Any, x: float, y: float, w: float, h: float, r: float) -> None:
        import math as _m

        r = max(0.0, min(r, w / 2.0, h / 2.0))
        cr.new_sub_path()
        cr.arc(x + w - r, y + r, r, -_m.pi / 2, 0)
        cr.arc(x + w - r, y + h - r, r, 0, _m.pi / 2)
        cr.arc(x + r, y + h - r, r, _m.pi / 2, _m.pi)
        cr.arc(x + r, y + r, r, _m.pi, 3 * _m.pi / 2)
        cr.close_path()

    def _draw_preview(self, _area: Any, cr: Any, width: int, height: int) -> None:
        import math as _m

        cr.set_operator(cairo.OPERATOR_SOURCE)
        cr.set_source_rgba(0, 0, 0, 0)
        cr.paint()
        cr.set_operator(cairo.OPERATOR_OVER)
        pal = resolve_palette(self._preview_accent, self._preview_scheme)
        accent = pal["accent"]
        dark = bool(pal.get("dark", True))
        w, h = 116.0, 26.0
        x, y = (width - w) / 2.0, (height - h) / 2.0
        r = h / 2.0
        # accent glow + soft shadow (matches the live capsule listening pill)
        cr.set_source_rgba(accent[0], accent[1], accent[2], 0.10)
        self._rounded(cr, x - 2.0, y - 2.0, w + 4.0, h + 4.0, r + 2.0)
        cr.fill()
        for grow, dy, alpha in ((3.0, 4.0, 0.10), (2.0, 2.5, 0.13), (1.0, 1.0, 0.16)):
            cr.set_source_rgba(0, 0, 0, alpha * (0.85 if dark else 0.55))
            self._rounded(cr, x - grow, y - grow + dy, w + 2 * grow, h + 2 * grow, r + grow)
            cr.fill()
        sf = pal["surface"]
        grad = cairo.LinearGradient(0, y, 0, y + h)
        if dark:
            grad.add_color_stop_rgba(0.0, sf[0] + 0.035, sf[1] + 0.035, sf[2] + 0.04, sf[3])
            grad.add_color_stop_rgba(1.0, max(0.0, sf[0] - 0.02), max(0.0, sf[1] - 0.02), max(0.0, sf[2] - 0.02), sf[3])
        else:
            grad.add_color_stop_rgba(0.0, 1.0, 1.0, 1.0, sf[3])
            grad.add_color_stop_rgba(1.0, sf[0] - 0.02, sf[1] - 0.02, sf[2] - 0.02, sf[3])
        self._rounded(cr, x, y, w, h, r)
        cr.set_source(grad)
        cr.fill_preserve()
        cr.set_line_width(1.0)
        cr.set_source_rgba(*pal["border"])
        cr.stroke()
        cy = y + h / 2.0
        # mic icon (no text hint)
        ix = x + 18.0
        cr.set_source_rgba(accent[0], accent[1], accent[2], 1.0)
        self._rounded(cr, ix - 2.7, cy - 6.4, 5.4, 8.2, 2.7)
        cr.fill()
        cr.set_line_width(1.5)
        cr.set_line_cap(cairo.LINE_CAP_ROUND)
        cr.new_sub_path()
        cr.arc(ix, cy - 2.0, 4.4, 0.10 * _m.pi, 0.90 * _m.pi)
        cr.stroke()
        cr.move_to(ix, cy + 2.4)
        cr.line_to(ix, cy + 5.4)
        cr.stroke()
        cr.move_to(ix - 2.6, cy + 5.4)
        cr.line_to(ix + 2.6, cy + 5.4)
        cr.stroke()
        # live waveform bars
        bars_left = x + 39.5
        cr.set_source_rgba(accent[0], accent[1], accent[2], 0.95)
        for i in range(6):
            pat = 0.42 + 0.58 * abs(_m.sin(1.1 + i * 0.85))
            bh = 2.6 + 11.2 * 0.55 * pat
            bx = bars_left + i * 4.6
            self._rounded(cr, bx, cy - bh / 2.0, 2.6, bh, 1.3)
            cr.fill()
        # stop button
        btn_cx = x + w - 20.0
        cr.set_source_rgba(accent[0], accent[1], accent[2], 0.96)
        cr.arc(btn_cx, cy, 9.0, 0, 2 * _m.pi)
        cr.fill()
        cr.set_source_rgba(1.0, 1.0, 1.0, 0.97)
        self._rounded(cr, btn_cx - 3.2, cy - 3.2, 6.4, 6.4, 1.7)
        cr.fill()

    # ----------------------------------------------------------- models
    def _model_missing_labels(self) -> list[str]:
        st = model_status(self.cfg)
        labels: list[str] = []
        if not st["asr"]["ready"]:
            labels.append(self._t("speech"))
        if not st["corrector"]["ready"]:
            labels.append(self._t("correction"))
        if not st["ocr"]["ready"]:
            labels.append(self._t("ocr"))
        return labels

    def _update_download_row(self) -> None:
        if self._download_busy:
            return
        missing = self._model_missing_labels()
        if not missing:
            self.row_download.set_subtitle(self._t("dl_models_ready"))
        else:
            sep = ", " if self._lang == "en" else "、"
            self.row_download.set_subtitle(
                self._t("dl_missing_prefix") + sep.join(missing) + " · " + self._t("dl_click_download")
            )
        try:
            from opendive_ime.config import user_models_dir

            self.row_download.set_tooltip_text(self._t("dl_install_dir") + str(user_models_dir()))
        except Exception:
            pass

    def _set_download_progress(self, msg: str) -> bool:
        try:
            self.row_download.set_subtitle(msg[:64])
        except Exception:
            pass
        return False

    def _on_download_models(self, *_args: Any) -> None:
        if self._download_busy:
            return
        self._download_busy = True
        lang = self._lang
        self.row_download.set_subtitle(self._t("dl_downloading"))

        def progress(subdir: str, name: str, done: int, total: int) -> None:
            if total > 0:
                pct = int(done * 100 / total)
                if total >= 5 * 1024 * 1024:
                    msg = tr(lang, "dl_progress_mb_tpl", name=name, pct=pct, done=done // 1048576, total=total // 1048576)
                else:
                    msg = tr(lang, "dl_prepare_tpl", name=name)
            else:
                msg = tr(lang, "dl_downloading_file_tpl", name=name)
            GLib.idle_add(self._set_download_progress, msg)

        def run() -> None:
            try:
                res = download_recommended_models(progress=progress)
            except Exception as exc:  # noqa: BLE001
                GLib.idle_add(self._on_download_finished, None, str(exc))
            else:
                GLib.idle_add(self._on_download_finished, res, None)

        threading.Thread(target=run, name="opendive-ime-download-models", daemon=True).start()

    def _on_download_finished(self, res: dict[str, Any] | None, err: str | None) -> bool:
        self._download_busy = False
        if err or not res:
            self.row_download.set_subtitle(self._t("dl_failed_prefix") + (err or "")[:40])
            self._toast(self._t("dl_failed_toast_prefix") + (err or ""))
            return False
        # Persist only the downloaded model paths, keeping any other unsaved edits for later Save.
        try:
            disk = load_config()
            disk.asr_model_dir = res["asr"]
            disk.correction_model_dir = res["corrector"]
            disk.ocr_model_dir = res["ocr"]
            disk.save()
        except Exception as exc:
            logger.warning("Saving downloaded model paths failed: %s", exc)
        self.cfg.asr_model_dir = res["asr"]
        self.cfg.correction_model_dir = res["corrector"]
        self.cfg.ocr_model_dir = res["ocr"]
        try:
            self.row_asr_dir.set_text(res["asr"])
            self.row_corr_dir.set_text(res["corrector"])
            self.row_ocr_dir.set_text(res["ocr"])
        except Exception:
            pass
        self._update_download_row()
        self._reload_running_ime()
        self._toast(self._t("dl_done"))
        GLib.timeout_add(600, self._refresh_status)
        return False

    # ------------------------------------------------------------- IBus
    def _refresh_ibus_status(self) -> bool:
        try:
            self._engine_registered = bool(engine_registered())
        except Exception:
            self._engine_registered = False
        if self._engine_registered:
            self.row_ibus.set_subtitle(self._t("ibus_registered"))
        else:
            self.row_ibus.set_subtitle(self._t("ibus_not_registered"))
        return False

    def _on_install_ibus(self, *_args: Any) -> None:
        try:
            install_component(force=True)
            added = ensure_gnome_input_source(True)
            ok = ensure_engine_registered(restart_if_missing=True)
            self._engine_registered = bool(ok)
            if ok:
                self.row_ibus.set_subtitle(self._t("ibus_registered"))
                self._toast(self._t("ibus_registered_ok") + (self._t("ibus_added_source") if added else ""))
            else:
                self.row_ibus.set_subtitle(self._t("reg_failed"))
                self._toast(self._t("ibus_reg_failed"))
        except Exception as exc:
            self._toast(self._t("ibus_reg_error_tpl", exc=exc)[:60])

    # -------------------------------------------------------------- populate
    def _populate(self) -> None:
        c = self.cfg
        self.row_lang.set_selected(1 if c.ui_language == "en" else 0)
        self.sw_show_tray.set_active(bool(c.show_tray))
        self.row_asr_lang.set_selected(ASR_LANG_VALUES.index(c.asr_language) if c.asr_language in ASR_LANG_VALUES else 0)
        self.row_voice_key.set_subtitle(pretty_accelerator(c.hotkey))
        self.row_ocr_key.set_subtitle(pretty_accelerator(c.ocr_hotkey))
        self.row_mode.set_selected(MODE_VALUES.index(c.input_mode) if c.input_mode in MODE_VALUES else 1)
        self.sw_inline_auto.set_active(bool(c.inline_auto_switch))
        acc = (c.accent_color or "system").strip()
        if acc.lower() in ("", "system", "gnome", "auto"):
            self.row_accent.set_selected(0)
            self.btn_custom_color.set_rgba(Gdk.RGBA(red=0.208, green=0.518, blue=0.894, alpha=1.0))
        elif acc in GNOME_ACCENTS:
            self.row_accent.set_selected(1 + ACCENT_VALUE_KEYS.index(acc))
            rgb = parse_hex_color(GNOME_ACCENTS[acc]) or (0.208, 0.518, 0.894)
            self.btn_custom_color.set_rgba(Gdk.RGBA(red=rgb[0], green=rgb[1], blue=rgb[2], alpha=1.0))
        else:
            rgb = parse_hex_color(acc) or (0.208, 0.518, 0.894)
            self.row_accent.set_selected(len(ACCENT_COLOR_KEYS) + 1)
            self.btn_custom_color.set_rgba(Gdk.RGBA(red=rgb[0], green=rgb[1], blue=rgb[2], alpha=1.0))
        self.row_scheme.set_selected(SCHEME_VALUES.index(c.color_scheme) if c.color_scheme in SCHEME_VALUES else 0)
        self._preview_accent = acc
        self._preview_scheme = c.color_scheme
        self.row_custom_color.set_visible(int(self.row_accent.get_selected()) == len(ACCENT_COLOR_KEYS) + 1)
        self._sync_mode_widgets()
        self.row_asr_dir.set_text(str(c.resolved_asr_model_dir()))
        self.row_corr_dir.set_text(str(c.resolved_corrector_model_dir()))
        self.row_ocr_dir.set_text(str(c.resolved_ocr_model_dir()))
        self.row_device.set_selected(DEVICES.index(c.asr_device) if c.asr_device in DEVICES else 0)
        self.row_unload.set_value(float(c.model_idle_unload_s))
        self.sw_correct.set_active(bool(c.correction_enabled))
        self.sw_auto_punct.set_active(bool(c.auto_punctuation))
        self.sw_strip_final_punct.set_active(bool(c.strip_final_punctuation))
        self.sw_terminal.set_active(bool(c.terminal_auto_paste))
        self.sw_restore.set_active(bool(c.restore_clipboard))
        self.sw_enter.set_active(bool(c.press_enter))
        self.sw_autostart.set_active(bool(c.autostart))
        self.row_silence.set_value(float(c.auto_stop_silence_s))
        self.row_dot.set_value(float(c.dot_linger_s))
        self.row_backend.set_selected(BACKEND_VALUES.index(c.correction_backend) if c.correction_backend in BACKEND_VALUES else 0)
        self.row_threshold.set_value(float(c.correction_threshold))
        self.row_llm_model.set_text(str(c.correction_llm_model or ""))
        self.row_llm_server.set_text(str(c.correction_llm_server or ""))
        self.row_collapse.set_value(float(c.collapse_delay_s))
        self.row_max_record.set_value(float(c.max_record_s))
        self.sw_space.set_active(bool(c.append_space))
        tv = self._tv(self.tv_dict)
        if tv is not None:
            tv.get_buffer().set_text(c.correction_dictionary or "")
        self._update_download_row()

    def _collect(self) -> ImeConfig:
        c = ImeConfig.from_dict(self.cfg.to_dict())
        c.hotkey = normalize_accelerator(self.cfg.hotkey)
        c.ocr_hotkey = normalize_accelerator(self.cfg.ocr_hotkey)
        c.input_mode = MODE_VALUES[max(0, min(1, int(self.row_mode.get_selected())))]
        c.inline_auto_switch = bool(self.sw_inline_auto.get_active())
        c.ui_language = "en" if int(self.row_lang.get_selected()) == 1 else "zh"
        c.show_tray = bool(self.sw_show_tray.get_active())
        c.asr_language = ASR_LANG_VALUES[max(0, min(2, int(self.row_asr_lang.get_selected())))]
        acc_idx = int(self.row_accent.get_selected())
        if acc_idx == 0:
            c.accent_color = "system"
        elif 1 <= acc_idx <= len(ACCENT_VALUE_KEYS):
            c.accent_color = ACCENT_VALUE_KEYS[acc_idx - 1]
        else:
            c.accent_color = self._rgba_to_hex(self.btn_custom_color.get_rgba())
        c.color_scheme = SCHEME_VALUES[max(0, min(2, int(self.row_scheme.get_selected())))]
        dev = DEVICES[max(0, min(2, int(self.row_device.get_selected())))]
        c.asr_device = c.correction_device = c.ocr_device = dev
        c.model_idle_unload_s = float(self.row_unload.get_value())
        c.asr_model_dir = (self.row_asr_dir.get_text() or "").strip()
        c.correction_model_dir = (self.row_corr_dir.get_text() or "").strip()
        c.ocr_model_dir = (self.row_ocr_dir.get_text() or "").strip()
        c.correction_enabled = bool(self.sw_correct.get_active())
        c.auto_punctuation = bool(self.sw_auto_punct.get_active())
        c.strip_final_punctuation = bool(self.sw_strip_final_punct.get_active())
        c.terminal_auto_paste = bool(self.sw_terminal.get_active())
        c.restore_clipboard = bool(self.sw_restore.get_active())
        c.press_enter = bool(self.sw_enter.get_active())
        c.autostart = bool(self.sw_autostart.get_active())
        c.auto_stop_silence_s = float(self.row_silence.get_value())
        c.dot_linger_s = float(self.row_dot.get_value())
        c.correction_backend = BACKEND_VALUES[max(0, min(3, int(self.row_backend.get_selected())))]
        c.correction_threshold = float(self.row_threshold.get_value())
        c.correction_llm_model = (self.row_llm_model.get_text() or "").strip()
        c.correction_llm_server = (self.row_llm_server.get_text() or "").strip()
        c.collapse_delay_s = float(self.row_collapse.get_value())
        c.max_record_s = float(self.row_max_record.get_value())
        c.append_space = bool(self.sw_space.get_active())
        tv = self._tv(self.tv_dict)
        if tv is not None:
            buf = tv.get_buffer()
            c.correction_dictionary = buf.get_text(buf.get_start_iter(), buf.get_end_iter(), False).strip()
        if not c.correction_prompt:
            c.correction_prompt = DEFAULT_CORRECTION_PROMPT
        return c.normalize()

    # --------------------------------------------------------------- hotkey
    def _hotkey_target(self, which: str) -> tuple[str, Any]:
        if which == "ocr":
            return "ocr_hotkey", self.row_ocr_key
        return "hotkey", self.row_voice_key

    def _clear_hotkey(self, which: str) -> None:
        attr, row = self._hotkey_target(which)
        setattr(self.cfg, attr, "")
        row.set_subtitle(self._t("hotkey_unset"))

    def _capture_hotkey(self, which: str) -> None:
        attr, row = self._hotkey_target(which)
        win = Gtk.Window(transient_for=self, modal=True, title=self._t("dlg_hotkey_title"))
        win.set_default_size(360, 130)
        win.set_resizable(False)
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        box.set_margin_top(16)
        box.set_margin_bottom(16)
        box.set_margin_start(20)
        box.set_margin_end(20)
        label = Gtk.Label(label=self._t("dlg_hotkey_prompt"))
        label.add_css_class("title-4")
        hint = Gtk.Label(label=self._t("dlg_hotkey_hint"))
        hint.add_css_class("dim-label")
        focus_btn = Gtk.Button(label=self._t("dlg_hotkey_wait"))
        focus_btn.set_halign(Gtk.Align.CENTER)
        box.append(label)
        box.append(hint)
        box.append(focus_btn)
        win.set_child(box)
        focus_btn.connect("clicked", lambda *_: focus_btn.grab_focus())

        def on_key(_controller: Any, keyval: int, _keycode: int, state: Any) -> bool:
            name = Gdk.keyval_name(keyval) or ""
            if name == "Escape":
                win.close()
                return True
            mods = state & (Gdk.ModifierType.CONTROL_MASK | Gdk.ModifierType.ALT_MASK | Gdk.ModifierType.SHIFT_MASK | Gdk.ModifierType.SUPER_MASK)
            if name in ("BackSpace", "Delete") and mods == 0:
                setattr(self.cfg, attr, "")
                row.set_subtitle(self._t("hotkey_unset"))
                win.close()
                return True
            if name in _MODIFIER_KEYVALS or not name:
                return True
            parts: list[str] = []
            if mods & Gdk.ModifierType.CONTROL_MASK:
                parts.append("<Control>")
            if mods & Gdk.ModifierType.ALT_MASK:
                parts.append("<Alt>")
            if mods & Gdk.ModifierType.SHIFT_MASK:
                parts.append("<Shift>")
            if mods & Gdk.ModifierType.SUPER_MASK:
                parts.append("<Super>")
            key = name.lower() if len(name) == 1 else name
            accel = normalize_accelerator("".join(parts) + key)
            if not is_valid_accelerator(accel):
                label.set_text(self._t("dlg_hotkey_need_mod"))
                return True
            setattr(self.cfg, attr, accel)
            row.set_subtitle(pretty_accelerator(accel))
            win.close()
            return True

        ec = Gtk.EventControllerKey.new()
        ec.set_propagation_phase(Gtk.PropagationPhase.CAPTURE)
        ec.connect("key-pressed", on_key)
        win.add_controller(ec)
        win.present()
        GLib.timeout_add(100, lambda: (focus_btn.grab_focus(), False)[1])

    # ------------------------------------------------------------- choosers
    def _choose_folder(self, row: Any, title: str) -> None:
        dlg = Gtk.FileDialog.new()
        dlg.set_title(title)
        dlg.set_modal(True)

        def cb(d: Any, res: Any) -> None:
            try:
                f = d.select_folder_finish(res)
                if f is not None and f.get_path():
                    row.set_text(f.get_path())
            except Exception:
                pass

        dlg.select_folder(self, None, cb)

    def _choose_file(self, row: Any, title: str) -> None:
        dlg = Gtk.FileDialog.new()
        dlg.set_title(title)
        dlg.set_modal(True)

        def cb(d: Any, res: Any) -> None:
            try:
                f = d.open_finish(res)
                if f is not None and f.get_path():
                    row.set_text(f.get_path())
            except Exception:
                pass

        dlg.open(self, None, cb)

    # -------------------------------------------------------------- actions
    def _toast(self, text: str) -> None:
        try:
            self._overlay.add_toast(Adw.Toast.new(text))
        except Exception:
            pass

    def _on_reset_defaults(self, *_args: Any) -> None:
        self.cfg = ImeConfig()
        defaults = self.cfg
        # Keep user's model paths only if default detection found none? Restore true defaults.
        self._populate()
        self._toast(self._t("toast_defaults_restored"))

    def _on_save(self, *_args: Any) -> None:
        cfg = self._collect()
        if cfg.hotkey and not is_valid_accelerator(cfg.hotkey):
            self._toast(self._t("toast_hotkey_invalid"))
            return
        if cfg.ocr_hotkey and not is_valid_accelerator(cfg.ocr_hotkey):
            self._toast(self._t("toast_ocr_hotkey_invalid"))
            return
        try:
            cfg.save()
        except Exception as exc:
            self._toast(self._t("toast_save_failed_tpl", exc=exc)[:60])
            return
        old_lang = self._lang
        self.cfg = cfg
        try:
            write_autostart(cfg.autostart, ime_command_prefix())
        except Exception:
            pass
        regs = register_ime_hotkeys(cfg.hotkey, cfg.ocr_hotkey)
        if any(not r.get("ok") for r in regs.values()):
            self._toast(self._t("toast_hotkey_reg_failed"))
            return
        if cfg.input_mode == "inline":
            try:
                install_component()
                added = ensure_gnome_input_source(True)
                if not engine_registered():
                    ensure_engine_registered(restart_if_missing=True)
                self._refresh_ibus_status()
            except Exception as exc:
                logger.warning("IBus setup on save failed: %s", exc)
        self._reload_running_ime()
        if old_lang != cfg.ui_language:
            self._lang = cfg.ui_language
            self._retranslate()
        else:
            self._update_download_row()
        self._toast(self._t("toast_saved"))
        GLib.timeout_add(500, self._refresh_status)

    def _reload_running_ime(self) -> None:
        try:
            conn = Gio.bus_get_sync(Gio.BusType.SESSION, None)
            conn.call_sync(
                IME_BUS_NAME, IME_OBJECT_PATH, IME_IFACE, "Reload", None, None,
                Gio.DBusCallFlags.NONE, 1500, None,
            )
        except Exception:
            pass

    def _on_reset_position(self, *_args: Any) -> None:
        try:
            conn = Gio.bus_get_sync(Gio.BusType.SESSION, None)
            conn.call_sync(
                IME_BUS_NAME, IME_OBJECT_PATH, IME_IFACE, "ResetPosition", None, None,
                Gio.DBusCallFlags.NONE, 1500, None,
            )
            self._toast(self._t("toast_position_reset"))
        except Exception:
            self._toast(self._t("toast_capsule_not_running"))

    # --------------------------------------------------------------- status
    def _fetch_status(self) -> dict[str, Any] | None:
        try:
            conn = Gio.bus_get_sync(Gio.BusType.SESSION, None)
            res = conn.call_sync(
                IME_BUS_NAME, IME_OBJECT_PATH, IME_IFACE, "Status", None, None,
                Gio.DBusCallFlags.NONE, 1200, None,
            )
            payload = res.unpack()[0] if res is not None else ""
            if isinstance(payload, str) and payload.startswith("{"):
                return json.loads(payload)
        except Exception:
            return None
        return None

    def _state_label(self, state: str, device: str = "") -> str:
        if state == "ready":
            if device and device != "UNINITIALIZED":
                return self._t("state_loaded_tpl", device=device)
            return self._t("state_loaded")
        if state in ("loading", "starting", "warming"):
            return self._t("state_loading")
        if state == "error":
            return self._t("state_unavailable")
        if state == "disabled":
            return self._t("state_off")
        return self._t("state_unloaded")

    def _refresh_status(self) -> bool:
        st = self._fetch_status()
        if not st:
            for row in (self.row_st_asr, self.row_st_corr, self.row_st_ocr, self.row_st_inline):
                row.set_subtitle(self._t("state_not_running"))
            return False
        asr = st.get("asr") or {}
        self.row_st_asr.set_subtitle(self._state_label(str(asr.get("state", "")), str(asr.get("active_device", ""))))
        corr = st.get("corrector") or {}
        active = corr.get("active") or {}
        if not corr.get("enabled", True):
            self.row_st_corr.set_subtitle(self._t("state_off"))
        elif corr.get("selected_backend") == "rules":
            self.row_st_corr.set_subtitle(self._t("backend_rules"))
        else:
            backend_key = BACKEND_SHORT.get(str(corr.get("selected_backend", "")), "")
            backend = self._t(backend_key) if backend_key else str(corr.get("selected_backend", ""))
            label = self._state_label(str(active.get("state", "")), str(active.get("device", "")))
            loaded = self._t("state_loaded")
            self.row_st_corr.set_subtitle(f"{label} · {backend}" if label == loaded else label)
        ocr = st.get("ocr") or {}
        self.row_st_ocr.set_subtitle(self._state_label(str(ocr.get("state", "")), str(ocr.get("device", ""))))
        inline = st.get("inline") or {}
        mode = str(inline.get("mode") or "inline")
        if mode == "capsule":
            self.row_st_inline.set_subtitle(self._t("inline_capsule_mode"))
        elif inline.get("active"):
            self.row_st_inline.set_subtitle(self._t("inline_active"))
        elif inline.get("error"):
            err = str(inline.get("error"))
            self.row_st_inline.set_subtitle(err[:26] + ("…" if len(err) > 26 else ""))
        else:
            self.row_st_inline.set_subtitle(self._t("inline_ready_auto") if inline.get("auto_switch") else self._t("inline_ready_manual"))
        return False


class SettingsApp(Adw.Application):
    def __init__(self) -> None:
        super().__init__(application_id=APP_ID, flags=Gio.ApplicationFlags.DEFAULT_FLAGS)
        self.window: SettingsWindow | None = None

    def do_activate(self) -> None:
        if self.window is None:
            self.window = SettingsWindow(self)
            self.window.connect("close-request", self._on_close)
        self.window.present()

    def _on_close(self, *_args: Any) -> bool:
        self.window = None
        return False


def setup_logging() -> None:
    log_path = state_dir() / "ime-settings.log"
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            handlers=[logging.FileHandler(log_path, encoding="utf-8")],
            force=True,
        )
    except Exception:
        pass


def main() -> None:
    setup_logging()
    Adw.init()
    app = SettingsApp()
    app.run(sys.argv)


if __name__ == "__main__":
    main()
