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

from opendive_ime.audio import list_caption_sources  # noqa: E402
from opendive_ime.config import (  # noqa: E402
    DEFAULT_CORRECTION_PROMPT,
    ImeConfig,
    load_config,
    portable_path,
    state_dir,
    write_autostart,
)
from opendive_ime.fonts import ensure_bundled_fonts  # noqa: E402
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
from opendive_ime.translator import NLLB_TARGETS  # noqa: E402
from opendive_ime.translations import speaker_label, tr  # noqa: E402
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
CAPTION_SOURCE_LABEL_KEYS = ["caption_source_system", "caption_source_app", "caption_source_mic"]
CAPTION_SOURCE_MODES = ["system", "app", "mic"]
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
        ensure_bundled_fonts()
        self.set_title("openDive IME")
        self.set_default_size(900, 820)
        self.set_size_request(500, 520)
        self.cfg = load_config()
        self._lang = self.cfg.ui_language
        self.set_title(self._t("app_title"))
        self._download_busy = False
        self._download_row: Any = None
        self._download_scope = "input"
        self._preview_accent = self.cfg.accent_color
        self._preview_scheme = self.cfg.color_scheme
        self._current_page = "input"
        self._syncing_nav = False
        self._engine_registered = False
        self._caption_sources_cache: dict[str, Any] = {"apps": [], "mics": [], "default_sink": None}
        self._caption_source_entries: list[tuple[str, str, str]] = []
        self._loading_caption_ui = False
        self._build_ui()
        self._populate()
        GLib.timeout_add(50, self._on_preview_tick)
        GLib.timeout_add(250, self._refresh_status)
        GLib.timeout_add(400, self._refresh_ibus_status)

    def _t(self, text: str, **kwargs: Any) -> str:
        return tr(self._lang, text, **kwargs)

    def _retranslate(self) -> None:
        self._build_ui()
        self._populate()
        self._refresh_status()
        self._refresh_ibus_status()

    # ------------------------------------------------------------------- UI
    def _build_ui(self) -> None:
        self.set_title("OpenDive IME")
        overlay = Adw.ToastOverlay()
        self.set_content(overlay)
        self._overlay = overlay
        toolbar = Adw.ToolbarView()
        overlay.set_child(toolbar)

        header = Adw.HeaderBar()
        header.set_title_widget(Adw.WindowTitle(title="OpenDive IME"))
        save_btn = Gtk.Button(label=self._t("btn_save"))
        save_btn.add_css_class("suggested-action")
        save_btn.connect("clicked", self._on_save)
        header.pack_end(save_btn)
        toolbar.add_top_bar(header)

        self.stack = Adw.ViewStack()
        self.stack.set_hexpand(True)
        self.stack.set_vexpand(True)
        self._page_specs = [
            ("input", self._t("page_input"), "audio-input-microphone-symbolic"),
            ("ocr", self._t("page_ocr"), "scanner-symbolic"),
            ("caption", self._t("page_caption"), "media-view-subtitles-symbolic"),
            ("appearance", self._t("page_appearance"), "preferences-desktop-appearance-symbolic"),
        ]
        # Left navigation sidebar with system symbolic icons (no missing icons, no truncated tabs).
        self.sidebar_list = Gtk.ListBox()
        self.sidebar_list.set_selection_mode(Gtk.SelectionMode.SINGLE)
        self.sidebar_list.add_css_class("navigation-sidebar")
        self.sidebar_list.set_valign(Gtk.Align.START)
        self._sidebar_rows: dict[str, Any] = {}
        self._row_pages: dict[Any, str] = {}
        for name, title, icon in self._page_specs:
            row = Gtk.ListBoxRow()
            row_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
            row_box.set_margin_top(9)
            row_box.set_margin_bottom(9)
            row_box.set_margin_start(12)
            row_box.set_margin_end(12)
            img = Gtk.Image.new_from_icon_name(icon)
            img.set_pixel_size(16)
            lbl = Gtk.Label(label=title, xalign=0.0)
            lbl.set_hexpand(True)
            row_box.append(img)
            row_box.append(lbl)
            row.set_child(row_box)
            self.sidebar_list.append(row)
            self._sidebar_rows[name] = row
            self._row_pages[row] = name
        self.sidebar_list.connect("row-activated", self._on_sidebar_row)
        sidebar_inner = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        sidebar_inner.append(self.sidebar_list)
        self.sidebar_scroll = Gtk.ScrolledWindow()
        self.sidebar_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        self.sidebar_scroll.set_size_request(210, -1)
        self.sidebar_scroll.set_vexpand(True)
        self.sidebar_scroll.add_css_class("sidebar")
        self.sidebar_scroll.set_child(sidebar_inner)

        # Top fallback tabs shown automatically when the window becomes narrow.
        self.top_bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=0)
        self.top_bar.add_css_class("linked")
        self.top_bar.set_margin_top(8)
        self.top_bar.set_margin_bottom(8)
        self.top_bar.set_margin_start(12)
        self.top_bar.set_margin_end(12)
        self.top_bar.set_visible(False)
        self._top_buttons: dict[str, Any] = {}
        for name, title, icon in self._page_specs:
            btn = Gtk.ToggleButton()
            btn.set_hexpand(True)
            inner = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
            inner.set_halign(Gtk.Align.CENTER)
            img = Gtk.Image.new_from_icon_name(icon)
            img.set_pixel_size(16)
            lbl = Gtk.Label(label=title)
            inner.append(img)
            inner.append(lbl)
            btn.set_child(inner)
            btn.connect("toggled", self._on_top_toggled, name)
            self.top_bar.append(btn)
            self._top_buttons[name] = btn
        top_wrap = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        top_wrap.append(self.top_bar)
        content_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        content_box.set_hexpand(True)
        content_box.set_vexpand(True)
        content_box.append(top_wrap)
        content_box.append(self.stack)

        main_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL)
        main_box.set_hexpand(True)
        main_box.set_vexpand(True)
        main_box.append(self.sidebar_scroll)
        main_box.append(content_box)
        toolbar.set_content(main_box)

        page_input = Adw.PreferencesPage()
        page_ocr = Adw.PreferencesPage()
        page_caption = Adw.PreferencesPage()
        page_appearance = Adw.PreferencesPage()
        self.stack.add_titled(page_input, "input", self._t("page_input"))
        self.stack.add_titled(page_ocr, "ocr", self._t("page_ocr"))
        self.stack.add_titled(page_caption, "caption", self._t("page_caption"))
        self.stack.add_titled(page_appearance, "appearance", self._t("page_appearance"))
        self.stack.connect("notify::visible-child-name", self._on_stack_page_changed)
        self._select_page(getattr(self, "_current_page", "input"))
        bp = Adw.Breakpoint.new(Adw.BreakpointCondition.parse("max-width: 760px"))
        bp.add_setter(self.sidebar_scroll, "visible", False)
        bp.add_setter(self.top_bar, "visible", True)
        self.add_breakpoint(bp)

        # ================= 输入法 =================
        g = self._pref_group(self._t("group_capsule"), self._reset_appearance)
        page_input.add(g)
        self.preview = Gtk.DrawingArea()
        self.preview.set_content_width(340)
        self.preview.set_content_height(54)
        self.preview.set_draw_func(self._draw_preview)
        self.preview.set_margin_top(6)
        self.preview.set_margin_bottom(6)
        g.add(self.preview)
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

        g = self._pref_group(self._t("group_shortcuts"), self._reset_input_shortcuts)
        page_input.add(g)
        self.row_voice_key = self._hotkey_row(self._t("row_voice_input"), "voice")
        g.add(self.row_voice_key)

        g = self._pref_group(self._t("group_input"), self._reset_input_mode)
        page_input.add(g)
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
        g = self._pref_group(self._t("group_options"), self._reset_input_options)
        page_input.add(g)
        self.sw_correct = self._switch(self._t("sw_correct"))
        self.sw_auto_punct = self._switch(self._t("sw_auto_punctuation"))
        self.sw_strip_final_punct = self._switch(self._t("sw_strip_final_punct"))
        self.sw_terminal = self._switch(self._t("sw_terminal"))
        self.sw_restore = self._switch(self._t("sw_restore_clipboard"))
        self.sw_enter = self._switch(self._t("sw_enter"))
        self.sw_autostart = self._switch(self._t("sw_autostart"))
        for row in (
            self.sw_correct, self.sw_auto_punct, self.sw_strip_final_punct,
            self.sw_terminal, self.sw_restore, self.sw_enter, self.sw_autostart,
        ):
            g.add(row)
        self.row_silence = _spin(self._t("row_silence"), self.cfg.auto_stop_silence_s, 0.3, 30.0, 0.1, 1)
        self.row_silence.set_tooltip_text(self._t("tip_silence"))
        g.add(self.row_silence)
        self.row_dot = _spin(self._t("row_dot_linger"), self.cfg.dot_linger_s, 0, 30, 0.5, 1)
        self.row_dot.set_tooltip_text(self._t("tip_dot_linger"))
        g.add(self.row_dot)
        row_pos = Adw.ActionRow()
        row_pos.set_title(self._t("row_capsule_pos"))
        row_pos.add_suffix(_text_btn(self._t("btn_reset"), self._on_reset_position))
        g.add(row_pos)

        g = Adw.PreferencesGroup()
        page_input.add(g)
        self.exp_adv = Adw.ExpanderRow()
        self.exp_adv.set_title(self._t("group_advanced"))
        self.exp_adv.add_suffix(_icon_btn("view-refresh-symbolic", lambda *_: self._reset_advanced(), self._t("btn_reset_section")))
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
        self.row_max_record = _spin(self._t("row_max_record"), self.cfg.max_record_s, 0, 3600, 10, 0)
        self.row_max_record.set_tooltip_text(self._t("tip_max_record"))
        self.exp_adv.add_row(self.row_max_record)
        self.sw_space = self._switch(self._t("sw_append_space"))
        self.exp_adv.add_row(self.sw_space)

        g = self._pref_group(self._t("group_models"), self._reset_input_models)
        page_input.add(g)
        self.row_asr_dir = self._dir_row(self._t("row_asr_dir"), self._t("dlg_choose_asr_dir"))
        self.row_asr_lang = Adw.ComboRow()
        self.row_asr_lang.set_title(self._t("row_asr_lang"))
        self.row_asr_lang.set_model(Gtk.StringList.new([self._t(k) for k in ASR_LANG_LABEL_KEYS]))
        self.row_asr_device = Adw.ComboRow()
        self.row_asr_device.set_title(self._t("row_asr_device"))
        self.row_asr_device.set_model(Gtk.StringList.new(DEVICES))
        self.row_asr_device.set_tooltip_text(self._t("tip_gpu_restart"))
        self.row_corr_dir = self._dir_row(self._t("row_corr_dir"), self._t("dlg_choose_corr_dir"))
        self.row_corr_device = Adw.ComboRow()
        self.row_corr_device.set_title(self._t("row_corr_device"))
        self.row_corr_device.set_model(Gtk.StringList.new(DEVICES))
        self.row_corr_device.set_tooltip_text(self._t("tip_gpu_restart"))
        self.row_unload = _spin(self._t("row_unload"), self.cfg.model_idle_unload_s, 0, 600, 5, 0)
        self.row_unload.set_tooltip_text(self._t("tip_unload"))
        self.row_download = Adw.ActionRow()
        self.row_download.set_title(self._t("row_download"))
        self.row_download.set_subtitle("")
        self.row_download.add_suffix(_text_btn(self._t("btn_download"), lambda *_: self._on_download_models("input")))
        for row in (
            self.row_asr_dir, self.row_asr_lang, self.row_asr_device, self.row_corr_dir,
            self.row_corr_device, self.row_unload, self.row_download,
        ):
            g.add(row)

        g = self._pref_group(self._t("group_dictionary"), self._reset_dictionary)
        page_input.add(g)
        self.tv_dict = self._make_textview(72)
        g.add(self.tv_dict)

        g = Adw.PreferencesGroup(title=self._t("group_status"))
        page_input.add(g)
        self.row_st_asr = Adw.ActionRow()
        self.row_st_asr.set_title(self._t("speech"))
        self.row_st_corr = Adw.ActionRow()
        self.row_st_corr.set_title(self._t("correction"))
        self.row_st_inline = Adw.ActionRow()
        self.row_st_inline.set_title(self._t("inline"))
        for row in (self.row_st_asr, self.row_st_corr, self.row_st_inline):
            row.set_subtitle(self._t("state_unloaded"))
            g.add(row)

        # ================= OCR =================
        g = Adw.PreferencesGroup(title=self._t("group_preview"))
        page_ocr.add(g)
        self.ocr_preview = Gtk.DrawingArea()
        self.ocr_preview.set_content_width(340)
        self.ocr_preview.set_content_height(54)
        self.ocr_preview.set_draw_func(self._draw_ocr_preview)
        self.ocr_preview.set_margin_top(6)
        self.ocr_preview.set_margin_bottom(6)
        g.add(self.ocr_preview)

        g = self._pref_group(self._t("group_shortcuts"), self._reset_ocr_shortcuts)
        page_ocr.add(g)
        self.row_ocr_key = self._hotkey_row(self._t("row_ocr"), "ocr")
        g.add(self.row_ocr_key)

        g = self._pref_group(self._t("group_models"), self._reset_ocr_models)
        page_ocr.add(g)
        self.row_ocr_dir = self._dir_row(self._t("row_ocr_dir"), self._t("dlg_choose_ocr_dir"))
        self.row_ocr_device = Adw.ComboRow()
        self.row_ocr_device.set_title(self._t("row_ocr_device"))
        self.row_ocr_device.set_model(Gtk.StringList.new(DEVICES))
        self.row_ocr_device.set_tooltip_text(self._t("tip_gpu_restart"))
        self.row_ocr_download = Adw.ActionRow()
        self.row_ocr_download.set_title(self._t("row_download"))
        self.row_ocr_download.set_subtitle("")
        self.row_ocr_download.add_suffix(_text_btn(self._t("btn_download"), lambda *_: self._on_download_models("ocr")))
        for row in (self.row_ocr_dir, self.row_ocr_device, self.row_ocr_download):
            g.add(row)

        g = Adw.PreferencesGroup(title=self._t("group_status"))
        page_ocr.add(g)
        self.row_st_ocr = Adw.ActionRow()
        self.row_st_ocr.set_title(self._t("ocr"))
        self.row_st_ocr.set_subtitle(self._t("state_unloaded"))
        g.add(self.row_st_ocr)

        # ================= 实时字幕 =================
        g = Adw.PreferencesGroup(title=self._t("group_preview"))
        page_caption.add(g)
        self.caption_preview = Gtk.DrawingArea()
        self.caption_preview.set_content_width(380)
        self.caption_preview.set_content_height(124)
        self.caption_preview.set_draw_func(self._draw_caption_preview)
        self.caption_preview.set_margin_top(6)
        self.caption_preview.set_margin_bottom(6)
        g.add(self.caption_preview)

        g = self._pref_group(self._t("group_shortcuts"), self._reset_caption_shortcuts)
        page_caption.add(g)
        self.row_caption_key = self._hotkey_row(self._t("row_live_caption_hotkey"), "caption")
        g.add(self.row_caption_key)

        g = self._pref_group(self._t("group_live_captions"), self._reset_caption_source)
        page_caption.add(g)
        self.row_caption_source_mode = Adw.ComboRow()
        self.row_caption_source_mode.set_title(self._t("row_caption_source"))
        self.row_caption_source_mode.set_model(Gtk.StringList.new([self._t(k) for k in CAPTION_SOURCE_LABEL_KEYS]))
        self.row_caption_source_mode.connect("notify::selected", self._on_caption_source_mode_changed)
        g.add(self.row_caption_source_mode)
        self.row_caption_source = Adw.ComboRow()
        self.row_caption_source.set_title(self._t("row_caption_source_system"))
        self.row_caption_source.add_suffix(
            _icon_btn("view-refresh-symbolic", lambda *_: self._refresh_caption_sources(), self._t("btn_refresh"))
        )
        g.add(self.row_caption_source)

        g = self._pref_group(self._t("group_caption_style"), self._reset_caption_style)
        page_caption.add(g)
        self.row_caption_font = Adw.EntryRow()
        self.row_caption_font.set_title(self._t("row_caption_font"))
        self.row_caption_font.set_show_apply_button(False)
        g.add(self.row_caption_font)
        self.row_caption_size = _spin(self._t("row_caption_font_size"), self.cfg.live_caption_font_size, 12, 96, 1, 0)
        g.add(self.row_caption_size)
        self.sw_caption_bold = self._switch(self._t("sw_caption_bold"))
        g.add(self.sw_caption_bold)
        self.row_caption_color = Adw.ActionRow()
        self.row_caption_color.set_title(self._t("row_caption_color"))
        self._caption_color_dialog = Gtk.ColorDialog.new()
        self._caption_color_dialog.set_with_alpha(False)
        self.btn_caption_color = Gtk.ColorDialogButton.new(self._caption_color_dialog)
        self.btn_caption_color.set_valign(Gtk.Align.CENTER)
        self.row_caption_color.add_suffix(self.btn_caption_color)
        g.add(self.row_caption_color)
        self.row_caption_opacity = _spin(self._t("row_caption_bg_opacity"), self.cfg.live_caption_bg_opacity, 0, 100, 5, 0)
        g.add(self.row_caption_opacity)
        self.row_caption_hold = _spin(self._t("row_caption_hold"), self.cfg.live_caption_hold_s, 0.0, 60.0, 0.5, 1)
        self.row_caption_hold.set_tooltip_text(self._t("tip_caption_hold"))
        g.add(self.row_caption_hold)
        self.row_caption_fade = _spin(self._t("row_caption_fade"), self.cfg.live_caption_fade_s, 0.5, 10.0, 0.5, 1)
        self.row_caption_fade.set_tooltip_text(self._t("tip_caption_fade"))
        g.add(self.row_caption_fade)
        self.row_caption_width = _spin(self._t("row_caption_width"), self.cfg.live_caption_width_px, 240, 1600, 20, 0)
        g.add(self.row_caption_width)
        self.sw_caption_locked = self._switch(self._t("sw_caption_locked"))
        self.sw_caption_locked.set_tooltip_text(self._t("tip_caption_locked"))
        g.add(self.sw_caption_locked)
        for widget, sig in (
            (self.row_caption_font, "changed"),
            (self.row_caption_size, "notify::value"),
            (self.sw_caption_bold, "notify::active"),
            (self.row_caption_opacity, "notify::value"),
        ):
            try:
                widget.connect(sig, lambda *_: self._queue_preview_draws())
            except Exception:
                pass
        try:
            self.btn_caption_color.connect("notify::rgba", lambda *_: self._queue_preview_draws())
        except Exception:
            pass

        g = self._pref_group(self._t("group_caption_speaker"), self._reset_caption_speaker)
        page_caption.add(g)
        self.sw_speaker_diarization = self._switch(self._t("sw_speaker_diarization"))
        self.sw_speaker_diarization.set_tooltip_text(self._t("tip_speaker_diarization"))
        self.row_speaker_max = _spin(self._t("row_speaker_max"), self.cfg.speaker_max_speakers, 2, 16, 1, 0)
        self.row_speaker_interval = _spin(
            self._t("row_speaker_interval"), self.cfg.speaker_recluster_interval_s, 0.0, 300.0, 5.0, 0
        )
        self.row_speaker_interval.set_tooltip_text(self._t("tip_speaker_interval"))
        self.row_speaker_window = _spin(
            self._t("row_speaker_window"), self.cfg.speaker_window_s, 0.0, 3600.0, 30.0, 0
        )
        self.row_speaker_window.set_tooltip_text(self._t("tip_speaker_window"))
        self.sw_speaker_bold = self._switch(self._t("sw_speaker_bold"))
        self.row_speaker_label_size = _spin(
            self._t("row_speaker_label_size"), self.cfg.speaker_label_font_size, 0, 96, 1, 0
        )
        self.row_speaker_label_size.set_tooltip_text(self._t("tip_speaker_label_size"))
        for widget in (self.sw_speaker_bold, self.row_speaker_label_size):
            try:
                widget.connect("notify::active" if widget is self.sw_speaker_bold else "notify::value",
                               lambda *_: self._queue_preview_draws())
            except Exception:
                pass
        self.row_speaker_dir = self._dir_row(self._t("row_speaker_dir"), self._t("dlg_choose_speaker_dir"))
        self.row_st_speaker = Adw.ActionRow()
        self.row_st_speaker.set_title(self._t("row_st_speaker"))
        self.row_st_speaker.set_subtitle(self._t("state_unloaded"))
        for row in (
            self.sw_speaker_diarization, self.row_speaker_max, self.row_speaker_interval,
            self.row_speaker_window, self.sw_speaker_bold, self.row_speaker_label_size,
            self.row_speaker_dir, self.row_st_speaker,
        ):
            g.add(row)

        g = self._pref_group(self._t("group_caption_translation"), self._reset_caption_translation)
        page_caption.add(g)
        self.sw_translation = self._switch(self._t("sw_translation"))
        self.sw_translation.set_tooltip_text(self._t("tip_translation"))
        self.row_translation_target = Adw.ComboRow()
        self.row_translation_target.set_title(self._t("row_translation_target"))
        self.row_translation_target.set_model(
            Gtk.StringList.new([f"{label} ({code})" for code, label in NLLB_TARGETS])
        )
        self.row_translation_device = Adw.ComboRow()
        self.row_translation_device.set_title(self._t("row_translation_device"))
        self.row_translation_device.set_model(Gtk.StringList.new([self._t("device_cpu_int8")]))
        self.row_translation_device.set_selected(0)
        self.row_caption_translation_color = Adw.ActionRow()
        self.row_caption_translation_color.set_title(self._t("row_caption_translation_color"))
        self._caption_translation_color_dialog = Gtk.ColorDialog.new()
        self._caption_translation_color_dialog.set_with_alpha(False)
        self.btn_caption_translation_color = Gtk.ColorDialogButton.new(self._caption_translation_color_dialog)
        self.btn_caption_translation_color.set_valign(Gtk.Align.CENTER)
        self.row_caption_translation_color.add_suffix(self.btn_caption_translation_color)
        try:
            self.btn_caption_translation_color.connect("notify::rgba", lambda *_: self._queue_preview_draws())
        except Exception:
            pass
        self.row_translation_dir = self._dir_row(self._t("row_translation_dir"), self._t("dlg_choose_translation_dir"))
        self.row_st_translation = Adw.ActionRow()
        self.row_st_translation.set_title(self._t("row_st_translation"))
        self.row_st_translation.set_subtitle(self._t("state_unloaded"))
        for row in (
            self.sw_translation, self.row_translation_target, self.row_translation_device,
            self.row_caption_translation_color, self.row_translation_dir, self.row_st_translation,
        ):
            g.add(row)

        g = Adw.PreferencesGroup(title=self._t("group_models"))
        page_caption.add(g)
        self.row_sub_download = Adw.ActionRow()
        self.row_sub_download.set_title(self._t("row_download"))
        self.row_sub_download.set_subtitle("")
        self.row_sub_download.add_suffix(
            _text_btn(self._t("btn_download"), lambda *_: self._on_download_models("subtitle"))
        )
        g.add(self.row_sub_download)

        # ================= 外观 =================
        g = self._pref_group(self._t("group_interface"), self._reset_interface)
        page_appearance.add(g)
        self.sw_show_tray = self._switch(self._t("sw_show_tray"))
        g.add(self.sw_show_tray)
        self.row_tray_icon = Adw.ComboRow()
        self.row_tray_icon.set_title(self._t("row_tray_icon"))
        self.row_tray_icon.set_model(Gtk.StringList.new([self._t("tray_icon_color"), self._t("tray_icon_mono")]))
        g.add(self.row_tray_icon)
        self.row_lang = Adw.ComboRow()
        self.row_lang.set_title(self._t("row_ui_language"))
        self.row_lang.set_model(Gtk.StringList.new([self._t("lang_zh"), "English"]))
        g.add(self.row_lang)
        try:
            self.row_lang.connect("notify::selected", lambda *_: self._queue_preview_draws())
        except Exception:
            pass

    def _pref_group(self, title: str, reset_cb: Any = None) -> Any:
        g = Adw.PreferencesGroup(title=title)
        if reset_cb is not None:
            g.set_header_suffix(
                _icon_btn(
                    "view-refresh-symbolic",
                    lambda *_: reset_cb(),
                    self._t("btn_reset_section"),
                )
            )
        return g

    def _set_hotkey_value(self, which: str, value: str) -> None:
        attr, row = self._hotkey_target(which)
        setattr(self.cfg, attr, value)
        row.set_subtitle(pretty_accelerator(value) if value else self._t("hotkey_unset"))

    def _section_reset_done(self) -> None:
        self._update_download_row()
        self._toast(self._t("toast_section_reset"))

    def _reset_input_shortcuts(self) -> None:
        self._set_hotkey_value("voice", ImeConfig().hotkey)
        self._section_reset_done()

    def _reset_ocr_shortcuts(self) -> None:
        self._set_hotkey_value("ocr", ImeConfig().ocr_hotkey)
        self._section_reset_done()

    def _reset_caption_shortcuts(self) -> None:
        self._set_hotkey_value("caption", ImeConfig().live_caption_hotkey)
        self._section_reset_done()

    def _reset_input_mode(self) -> None:
        c = ImeConfig().normalize()
        self.row_mode.set_selected(MODE_VALUES.index(c.input_mode) if c.input_mode in MODE_VALUES else 1)
        self.sw_inline_auto.set_active(bool(c.inline_auto_switch))
        self._sync_mode_widgets()
        self._section_reset_done()

    def _reset_input_options(self) -> None:
        c = ImeConfig().normalize()
        for sw, val in (
            (self.sw_correct, c.correction_enabled),
            (self.sw_auto_punct, c.auto_punctuation),
            (self.sw_strip_final_punct, c.strip_final_punctuation),
            (self.sw_terminal, c.terminal_auto_paste),
            (self.sw_restore, c.restore_clipboard),
            (self.sw_enter, c.press_enter),
            (self.sw_autostart, c.autostart),
        ):
            sw.set_active(bool(val))
        self.row_silence.set_value(float(c.auto_stop_silence_s))
        self.row_dot.set_value(float(c.dot_linger_s))
        self._section_reset_done()

    def _reset_advanced(self) -> None:
        c = ImeConfig().normalize()
        self.row_backend.set_selected(
            BACKEND_VALUES.index(c.correction_backend) if c.correction_backend in BACKEND_VALUES else 0
        )
        self.row_threshold.set_value(float(c.correction_threshold))
        self.row_llm_model.set_text(str(c.correction_llm_model or ""))
        self.row_llm_server.set_text(str(c.correction_llm_server or ""))
        self.row_collapse.set_value(float(c.collapse_delay_s))
        self.row_max_record.set_value(float(c.max_record_s))
        self.sw_space.set_active(bool(c.append_space))
        self._section_reset_done()

    def _reset_input_models(self) -> None:
        c = ImeConfig().normalize()
        self.row_asr_dir.set_text(portable_path(c.resolved_asr_model_dir()))
        self.row_asr_lang.set_selected(ASR_LANG_VALUES.index(c.asr_language) if c.asr_language in ASR_LANG_VALUES else 0)
        self.row_asr_device.set_selected(DEVICES.index(c.asr_device) if c.asr_device in DEVICES else 0)
        self.row_corr_dir.set_text(portable_path(c.resolved_corrector_model_dir()))
        self.row_corr_device.set_selected(
            DEVICES.index(c.correction_device) if c.correction_device in DEVICES else 0
        )
        self.row_unload.set_value(float(c.model_idle_unload_s))
        self._section_reset_done()

    def _reset_dictionary(self) -> None:
        tv = self._tv(self.tv_dict)
        if tv is not None:
            tv.get_buffer().set_text("")
        self._section_reset_done()

    def _reset_ocr_models(self) -> None:
        c = ImeConfig().normalize()
        self.row_ocr_dir.set_text(portable_path(c.resolved_ocr_model_dir()))
        self.row_ocr_device.set_selected(DEVICES.index(c.ocr_device) if c.ocr_device in DEVICES else 0)
        self._section_reset_done()

    def _reset_caption_source(self) -> None:
        c = ImeConfig().normalize()
        self.cfg.live_caption_source_mode = c.live_caption_source_mode
        self.cfg.live_caption_source_id = c.live_caption_source_id
        self.cfg.live_caption_source_name = c.live_caption_source_name
        self._loading_caption_ui = True
        try:
            self.row_caption_source_mode.set_selected(
                CAPTION_SOURCE_MODES.index(c.live_caption_source_mode)
            )
        finally:
            self._loading_caption_ui = False
        self._populate_caption_source_row()
        self._section_reset_done()

    def _reset_caption_style(self) -> None:
        c = ImeConfig().normalize()
        self.row_caption_font.set_text(str(c.live_caption_font or "Unifont"))
        self.row_caption_size.set_value(float(c.live_caption_font_size))
        self.sw_caption_bold.set_active(bool(c.live_caption_bold))
        rgb = parse_hex_color(c.live_caption_text_color) or (1.0, 1.0, 1.0)
        self.btn_caption_color.set_rgba(Gdk.RGBA(red=rgb[0], green=rgb[1], blue=rgb[2], alpha=1.0))
        self.row_caption_opacity.set_value(float(c.live_caption_bg_opacity))
        self.row_caption_hold.set_value(float(c.live_caption_hold_s))
        self.row_caption_fade.set_value(float(c.live_caption_fade_s))
        self.row_caption_width.set_value(float(c.live_caption_width_px))
        self.sw_caption_locked.set_active(bool(c.live_caption_locked))
        self._queue_preview_draws()
        self._section_reset_done()

    def _reset_caption_speaker(self) -> None:
        c = ImeConfig().normalize()
        self.sw_speaker_diarization.set_active(bool(c.speaker_diarization_enabled))
        self.row_speaker_max.set_value(float(c.speaker_max_speakers))
        self.row_speaker_interval.set_value(float(c.speaker_recluster_interval_s))
        self.row_speaker_window.set_value(float(c.speaker_window_s))
        self.sw_speaker_bold.set_active(bool(c.speaker_label_bold))
        self.row_speaker_label_size.set_value(float(c.speaker_label_font_size))
        self.row_speaker_dir.set_text(portable_path(c.resolved_speaker_model_dir()))
        self._queue_preview_draws()
        self._section_reset_done()

    def _reset_caption_translation(self) -> None:
        c = ImeConfig().normalize()
        self.sw_translation.set_active(bool(c.translation_enabled))
        target_codes = [code for code, _label in NLLB_TARGETS]
        self.row_translation_target.set_selected(
            target_codes.index(c.translation_target_lang) if c.translation_target_lang in target_codes else 0
        )
        self.row_translation_device.set_selected(0)
        rgb = parse_hex_color(c.live_caption_translation_color) or (0.56, 0.80, 0.97)
        self.btn_caption_translation_color.set_rgba(
            Gdk.RGBA(red=rgb[0], green=rgb[1], blue=rgb[2], alpha=1.0)
        )
        self.row_translation_dir.set_text(portable_path(c.resolved_translation_model_dir()))
        self._queue_preview_draws()
        self._section_reset_done()

    def _reset_appearance(self) -> None:
        c = ImeConfig().normalize()
        self.row_accent.set_selected(0)
        self.btn_custom_color.set_rgba(Gdk.RGBA(red=0.208, green=0.518, blue=0.894, alpha=1.0))
        self.row_scheme.set_selected(SCHEME_VALUES.index(c.color_scheme) if c.color_scheme in SCHEME_VALUES else 0)
        self._preview_accent = c.accent_color
        self._preview_scheme = c.color_scheme
        self.row_custom_color.set_visible(False)
        self._queue_preview_draws()
        self._section_reset_done()

    def _reset_interface(self) -> None:
        c = ImeConfig().normalize()
        self.sw_show_tray.set_active(bool(c.show_tray))
        self.row_tray_icon.set_selected(0)
        self.row_lang.set_selected(1 if c.ui_language == "en" else 0)
        self._section_reset_done()

    def _select_page(self, name: str) -> None:
        if name not in self._sidebar_rows:
            name = "input"
        self._current_page = name
        self._syncing_nav = True
        try:
            if self.stack.get_visible_child_name() != name:
                self.stack.set_visible_child_name(name)
            row = self._sidebar_rows.get(name)
            if row is not None:
                self.sidebar_list.select_row(row)
            for n, btn in self._top_buttons.items():
                btn.set_active(n == name)
        finally:
            self._syncing_nav = False

    def _on_sidebar_row(self, _listbox: Any, row: Any) -> None:
        name = self._row_pages.get(row)
        if name:
            self._select_page(name)

    def _on_top_toggled(self, btn: Any, name: str) -> None:
        if getattr(self, "_syncing_nav", False):
            return
        if btn.get_active():
            self._select_page(name)
        else:
            btn.set_active(True)

    def _on_stack_page_changed(self, *_args: Any) -> None:
        name = self.stack.get_visible_child_name()
        if name and name != getattr(self, "_current_page", None):
            self._select_page(name)

    def _queue_preview_draws(self) -> None:
        for name in ("preview", "ocr_preview", "caption_preview"):
            w = getattr(self, name, None)
            if w is not None:
                try:
                    w.queue_draw()
                except Exception:
                    pass

    def _on_preview_tick(self) -> bool:
        for name in ("preview", "ocr_preview"):
            w = getattr(self, name, None)
            if w is not None:
                try:
                    if w.get_mapped():
                        w.queue_draw()
                except Exception:
                    pass
        return True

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
        self._queue_preview_draws()

    def _on_custom_color_changed(self, *_args: Any) -> None:
        if int(self.row_accent.get_selected()) == len(ACCENT_COLOR_KEYS) + 1:
            self._preview_accent = self._rgba_to_hex(self.btn_custom_color.get_rgba())
            self._queue_preview_draws()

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

    def _draw_ocr_preview(self, _area: Any, cr: Any, width: int, height: int) -> None:
        import math as _m
        import time as _time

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
        pulse = 0.5 + 0.5 * _m.sin(_time.monotonic() * 3.2)
        cr.set_source_rgba(accent[0], accent[1], accent[2], 0.07 + 0.05 * pulse)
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
        cr.set_source_rgba(accent[0], accent[1], accent[2], 0.42)
        cr.stroke()
        # OCR scan glyph: image frame + "T" + animated scan line
        cx, cy = x + w / 2.0, y + h / 2.0
        gw, gh = 14.0, 12.0
        gx, gy = cx - gw / 2.0, cy - gh / 2.0
        self._rounded(cr, gx, gy, gw, gh, 2.6)
        cr.set_line_width(1.5)
        cr.set_source_rgba(accent[0], accent[1], accent[2], 0.95)
        cr.stroke()
        cr.save()
        self._rounded(cr, gx + 0.9, gy + 0.9, gw - 1.8, gh - 1.8, 2.0)
        cr.clip()
        cr.set_line_width(1.7)
        cr.set_line_cap(cairo.LINE_CAP_ROUND)
        cr.set_source_rgba(accent[0], accent[1], accent[2], 0.95)
        ty = gy + 3.4
        cr.move_to(cx - 3.7, ty)
        cr.line_to(cx + 3.7, ty)
        cr.stroke()
        cr.move_to(cx, ty)
        cr.line_to(cx, ty + 5.2)
        cr.stroke()
        p = (_time.monotonic() * 1.35) % 1.0
        sy = gy + 1.3 + p * (gh - 2.6)
        grad2 = cairo.LinearGradient(gx, sy, gx + gw, sy)
        grad2.add_color_stop_rgba(0.0, accent[0], accent[1], accent[2], 0.0)
        grad2.add_color_stop_rgba(0.5, accent[0], accent[1], accent[2], 0.95)
        grad2.add_color_stop_rgba(1.0, accent[0], accent[1], accent[2], 0.0)
        cr.set_source(grad2)
        cr.set_line_width(1.7)
        cr.move_to(gx, sy)
        cr.line_to(gx + gw, sy)
        cr.stroke()
        cr.restore()

    def _draw_caption_preview(self, _area: Any, cr: Any, width: int, height: int) -> None:
        cr.set_operator(cairo.OPERATOR_SOURCE)
        cr.set_source_rgba(0, 0, 0, 0)
        cr.paint()
        cr.set_operator(cairo.OPERATOR_OVER)
        try:
            font = (self.row_caption_font.get_text() or "Unifont").strip() or "Unifont"
            size = int(round(self.row_caption_size.get_value()))
            bold = bool(self.sw_caption_bold.get_active())
            bg_opacity = int(round(self.row_caption_opacity.get_value()))
            rgba_txt = self.btn_caption_color.get_rgba()
            text_rgb = (float(rgba_txt.red), float(rgba_txt.green), float(rgba_txt.blue))
            rgba_tr = self.btn_caption_translation_color.get_rgba()
            trans_rgb = (float(rgba_tr.red), float(rgba_tr.green), float(rgba_tr.blue))
            lang = "en" if int(self.row_lang.get_selected()) == 1 else "zh"
        except Exception:
            c = self.cfg
            font = c.live_caption_font or "Unifont"
            size = int(c.live_caption_font_size)
            bold = bool(c.live_caption_bold)
            bg_opacity = int(c.live_caption_bg_opacity)
            text_rgb = parse_hex_color(c.live_caption_text_color) or (1.0, 1.0, 1.0)
            trans_rgb = parse_hex_color(c.live_caption_translation_color) or (0.56, 0.80, 0.97)
            lang = c.ui_language
        box_x, box_y = 8.0, 8.0
        box_w, box_h = float(width) - 16.0, float(height) - 16.0
        cr.rectangle(box_x, box_y, box_w, box_h)
        cr.set_source_rgba(0.04, 0.04, 0.05, max(0.0, min(1.0, bg_opacity / 100.0)))
        cr.fill()
        cr.save()
        cr.rectangle(box_x, box_y, box_w, box_h)
        cr.clip()
        pad = 12.0
        desc = Pango.FontDescription()
        desc.set_family(font)
        desc.set_absolute_size(float(max(10, min(size, 28))) * Pango.SCALE)
        if bold:
            desc.set_weight(Pango.Weight.BOLD)
        speaker = GLib.markup_escape_text(speaker_label(lang, 1))
        sample = "这是字幕样式预览" if lang == "zh" else "Caption style preview"
        layout = PangoCairo.create_layout(cr)
        layout.set_font_description(desc)
        layout.set_width(int(max(60, box_w - 2 * pad)) * Pango.SCALE)
        layout.set_wrap(Pango.WrapMode.WORD_CHAR)
        try:
            sp_bold = bool(self.sw_speaker_bold.get_active())
            sp_size = int(round(self.row_speaker_label_size.get_value()))
        except Exception:
            sp_bold = bool(getattr(self.cfg, "speaker_label_bold", True))
            sp_size = int(getattr(self.cfg, "speaker_label_font_size", 0))
        sp_weight = "bold" if sp_bold else "normal"
        sp_size_attr = f' font_size="{int(round(sp_size * 0.75 * Pango.SCALE))}"' if sp_size > 0 else ""
        layout.set_markup(
            f'<span foreground="#ffb74d" weight="{sp_weight}"{sp_size_attr}>{speaker}:</span> {sample}', -1
        )
        cr.set_source_rgba(text_rgb[0], text_rgb[1], text_rgb[2], 0.98)
        cr.move_to(box_x + pad, box_y + 6.0)
        PangoCairo.show_layout(cr, layout)
        _lw, h1 = layout.get_pixel_size()
        t_sample = "这是字幕翻译预览" if lang == "zh" else "Translation preview"
        layout2 = PangoCairo.create_layout(cr)
        layout2.set_font_description(desc)
        layout2.set_width(int(max(60, box_w - 2 * pad)) * Pango.SCALE)
        layout2.set_wrap(Pango.WrapMode.WORD_CHAR)
        layout2.set_text(t_sample, -1)
        cr.set_source_rgba(trans_rgb[0], trans_rgb[1], trans_rgb[2], 0.98)
        cr.move_to(box_x + pad, box_y + 8.0 + h1 + 2.0)
        PangoCairo.show_layout(cr, layout2)
        cr.restore()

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
        # live animated waveform bars (real-time preview)
        import time as _time
        phase = _time.monotonic()
        level = 0.45 + 0.30 * abs(_m.sin(phase * 1.35))
        bars_left = x + 39.5
        cr.set_source_rgba(accent[0], accent[1], accent[2], 0.95)
        for i in range(6):
            pat = 0.42 + 0.58 * abs(_m.sin(phase * 2.6 + i * 0.85))
            bh = 2.6 + 11.2 * level * pat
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

    # ------------------------------------------------------- live captions
    def _fetch_caption_sources(self) -> None:
        try:
            data = list_caption_sources()
            if isinstance(data, dict):
                self._caption_sources_cache = data
        except Exception as exc:
            logger.debug("List caption sources failed: %s", exc)
            self._caption_sources_cache = {"apps": [], "mics": [], "default_sink": None}

    def _on_caption_source_mode_changed(self, *_args: Any) -> None:
        if self._loading_caption_ui:
            return
        self._populate_caption_source_row()

    def _caption_mode(self) -> str:
        idx = int(self.row_caption_source_mode.get_selected())
        return CAPTION_SOURCE_MODES[max(0, min(len(CAPTION_SOURCE_MODES) - 1, idx))]

    def _populate_caption_source_row(self) -> None:
        mode = self._caption_mode()
        cfg = self.cfg
        entries: list[tuple[str, str, str]] = []
        selected = 0
        if mode == "system":
            self.row_caption_source.set_title(self._t("row_caption_source_system"))
            self.row_caption_source.set_sensitive(False)
            sink = self._caption_sources_cache.get("default_sink") or {}
            label = self._t("caption_source_system")
            if sink.get("label"):
                label = f"{label} — {sink.get('label')}"
            entries = [("", "", label)]
            selected = 0
        else:
            self.row_caption_source.set_sensitive(True)
            self.row_caption_source.set_title(
                self._t("row_caption_source_app" if mode == "app" else "row_caption_source_mic")
            )
            items = (self._caption_sources_cache.get("apps") if mode == "app" else self._caption_sources_cache.get("mics")) or []
            for it in items:
                entries.append((str(it.get("id") or ""), str(it.get("name") or it.get("label") or ""), str(it.get("label") or it.get("name") or "")))
            same_mode = str(cfg.live_caption_source_mode or "system") == mode
            want_id = str(cfg.live_caption_source_id or "") if same_mode else ""
            want_name = str(cfg.live_caption_source_name or "") if same_mode else ""
            if entries:
                found = -1
                if want_id or want_name:
                    for i, (eid, ename, elabel) in enumerate(entries):
                        if (want_id and eid == want_id) or (want_name and (ename == want_name or elabel == want_name)):
                            found = i
                            break
                    if found < 0:
                        shown = want_name or want_id
                        entries.insert(
                            0,
                            (want_id, want_name, self._t("caption_source_missing_tpl", name=shown)),
                        )
                        found = 0
                else:
                    found = 0
                selected = found
            else:
                if want_id or want_name:
                    shown = want_name or want_id
                    entries = [(want_id, want_name, self._t("caption_source_missing_tpl", name=shown))]
                else:
                    entries = [("", "", self._t("caption_source_none"))]
                selected = 0
        self._caption_source_entries = entries
        self._loading_caption_ui = True
        try:
            self.row_caption_source.set_model(Gtk.StringList.new([e[2] for e in entries]))
            self.row_caption_source.set_selected(max(0, min(len(entries) - 1, selected)))
        finally:
            self._loading_caption_ui = False

    def _refresh_caption_sources(self) -> None:
        self._fetch_caption_sources()
        self._populate_caption_source_row()

    # ----------------------------------------------------------- models
    def _model_missing_labels(self, scope: str = "all") -> list[str]:
        st = model_status(self.cfg)
        labels: list[str] = []
        if scope in ("all", "input"):
            if not st["asr"]["ready"]:
                labels.append(self._t("speech"))
            if not st["corrector"]["ready"]:
                labels.append(self._t("correction"))
        if scope in ("all", "ocr"):
            if not st["ocr"]["ready"]:
                labels.append(self._t("ocr"))
        if scope in ("all", "subtitle"):
            if not st.get("speaker", {}).get("ready", True):
                labels.append(self._t("row_st_speaker"))
            if not st.get("translation", {}).get("ready", True):
                labels.append(self._t("row_st_translation"))
        return labels

    def _update_download_row(self) -> None:
        if self._download_busy:
            return
        rows = [
            ("input", getattr(self, "row_download", None)),
            ("ocr", getattr(self, "row_ocr_download", None)),
            ("subtitle", getattr(self, "row_sub_download", None)),
        ]
        sep = ", " if self._lang == "en" else "、"
        for scope, row in rows:
            if row is None:
                continue
            missing = self._model_missing_labels(scope)
            if not missing:
                row.set_subtitle(self._t("dl_models_ready"))
            else:
                row.set_subtitle(
                    self._t("dl_missing_prefix") + sep.join(missing) + " · " + self._t("dl_click_download")
                )
            try:
                from opendive_ime.config import user_models_dir

                row.set_tooltip_text(self._t("dl_install_dir") + str(user_models_dir()))
            except Exception:
                pass

    def _set_download_progress(self, msg: str) -> bool:
        try:
            row = self._download_row or self.row_download
            row.set_subtitle(msg[:64])
        except Exception:
            pass
        return False

    def _on_download_models(self, scope: str = "input", *_args: Any) -> None:
        if self._download_busy:
            return
        self._download_busy = True
        self._download_scope = scope
        self._download_row = {
            "input": getattr(self, "row_download", None),
            "ocr": getattr(self, "row_ocr_download", None),
            "subtitle": getattr(self, "row_sub_download", None),
        }.get(scope, self.row_download)
        lang = self._lang
        self._download_row.set_subtitle(self._t("dl_downloading"))
        include_input = scope == "input"
        include_ocr = scope == "ocr"
        include_sub = scope == "subtitle"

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
                res = download_recommended_models(
                    progress=progress,
                    include_asr=include_input,
                    include_corrector=include_input,
                    include_ocr=include_ocr,
                    include_speaker=include_sub,
                    include_translation=include_sub,
                )
            except Exception as exc:  # noqa: BLE001
                GLib.idle_add(self._on_download_finished, None, str(exc))
            else:
                GLib.idle_add(self._on_download_finished, res, None)

        threading.Thread(target=run, name="opendive-ime-download-models", daemon=True).start()

    def _on_download_finished(self, res: dict[str, Any] | None, err: str | None) -> bool:
        self._download_busy = False
        row = self._download_row or self.row_download
        if err or not res:
            row.set_subtitle(self._t("dl_failed_prefix") + (err or "")[:40])
            self._toast(self._t("dl_failed_toast_prefix") + (err or ""))
            return False
        # Persist only the downloaded model paths, keeping any other unsaved edits for later Save.
        try:
            disk = load_config()
            disk.asr_model_dir = portable_path(res["asr"])
            disk.correction_model_dir = portable_path(res["corrector"])
            disk.ocr_model_dir = portable_path(res["ocr"])
            if res.get("speaker"):
                disk.speaker_model_dir = portable_path(res["speaker"])
            if res.get("translation"):
                disk.translation_model_dir = portable_path(res["translation"])
            disk.save()
        except Exception as exc:
            logger.warning("Saving downloaded model paths failed: %s", exc)
        self.cfg.asr_model_dir = portable_path(res["asr"])
        self.cfg.correction_model_dir = portable_path(res["corrector"])
        self.cfg.ocr_model_dir = portable_path(res["ocr"])
        if res.get("speaker"):
            self.cfg.speaker_model_dir = portable_path(res["speaker"])
        if res.get("translation"):
            self.cfg.translation_model_dir = portable_path(res["translation"])
        try:
            self.row_asr_dir.set_text(portable_path(res["asr"]))
            self.row_corr_dir.set_text(portable_path(res["corrector"]))
            self.row_ocr_dir.set_text(portable_path(res["ocr"]))
            if res.get("speaker"):
                self.row_speaker_dir.set_text(portable_path(res["speaker"]))
            if res.get("translation"):
                self.row_translation_dir.set_text(portable_path(res["translation"]))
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
        self.row_tray_icon.set_selected(1 if c.tray_icon_style == "mono" else 0)
        self.row_asr_lang.set_selected(ASR_LANG_VALUES.index(c.asr_language) if c.asr_language in ASR_LANG_VALUES else 0)
        self.row_voice_key.set_subtitle(pretty_accelerator(c.hotkey))
        self.row_ocr_key.set_subtitle(pretty_accelerator(c.ocr_hotkey))
        self.row_caption_key.set_subtitle(
            pretty_accelerator(c.live_caption_hotkey) if c.live_caption_hotkey else self._t("hotkey_unset")
        )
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
        self._fetch_caption_sources()
        self._loading_caption_ui = True
        try:
            self.row_caption_source_mode.set_selected(
                CAPTION_SOURCE_MODES.index(c.live_caption_source_mode)
                if c.live_caption_source_mode in CAPTION_SOURCE_MODES
                else 0
            )
        finally:
            self._loading_caption_ui = False
        self._populate_caption_source_row()
        self.row_caption_font.set_text(str(c.live_caption_font or "Sans"))
        self.row_caption_size.set_value(float(c.live_caption_font_size))
        self.sw_caption_bold.set_active(bool(c.live_caption_bold))
        cap_rgb = parse_hex_color(c.live_caption_text_color) or (1.0, 1.0, 1.0)
        self.btn_caption_color.set_rgba(Gdk.RGBA(red=cap_rgb[0], green=cap_rgb[1], blue=cap_rgb[2], alpha=1.0))
        self.row_caption_opacity.set_value(float(c.live_caption_bg_opacity))
        self.row_caption_hold.set_value(float(c.live_caption_hold_s))
        self.row_caption_fade.set_value(float(c.live_caption_fade_s))
        self.row_caption_width.set_value(float(c.live_caption_width_px))
        self.sw_caption_locked.set_active(bool(c.live_caption_locked))
        self.sw_speaker_diarization.set_active(bool(c.speaker_diarization_enabled))
        self.row_speaker_max.set_value(float(c.speaker_max_speakers))
        self.row_speaker_interval.set_value(float(c.speaker_recluster_interval_s))
        self.row_speaker_window.set_value(float(c.speaker_window_s))
        self.sw_speaker_bold.set_active(bool(c.speaker_label_bold))
        self.row_speaker_label_size.set_value(float(c.speaker_label_font_size))
        self.sw_translation.set_active(bool(c.translation_enabled))
        self.row_translation_device.set_selected(0)
        target_codes = [code for code, _label in NLLB_TARGETS]
        self.row_translation_target.set_selected(
            target_codes.index(c.translation_target_lang) if c.translation_target_lang in target_codes else 0
        )
        trgb = parse_hex_color(c.live_caption_translation_color) or (0.56, 0.80, 0.97)
        self.btn_caption_translation_color.set_rgba(
            Gdk.RGBA(red=trgb[0], green=trgb[1], blue=trgb[2], alpha=1.0)
        )
        self.row_asr_dir.set_text(portable_path(c.resolved_asr_model_dir()))
        self.row_corr_dir.set_text(portable_path(c.resolved_corrector_model_dir()))
        self.row_ocr_dir.set_text(portable_path(c.resolved_ocr_model_dir()))
        self.row_speaker_dir.set_text(portable_path(c.resolved_speaker_model_dir()))
        self.row_translation_dir.set_text(portable_path(c.resolved_translation_model_dir()))
        self.row_asr_device.set_selected(DEVICES.index(c.asr_device) if c.asr_device in DEVICES else 0)
        self.row_corr_device.set_selected(
            DEVICES.index(c.correction_device) if c.correction_device in DEVICES else 0
        )
        self.row_ocr_device.set_selected(DEVICES.index(c.ocr_device) if c.ocr_device in DEVICES else 0)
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
        c.live_caption_hotkey = normalize_accelerator(self.cfg.live_caption_hotkey)
        c.input_mode = MODE_VALUES[max(0, min(1, int(self.row_mode.get_selected())))]
        c.inline_auto_switch = bool(self.sw_inline_auto.get_active())
        c.ui_language = "en" if int(self.row_lang.get_selected()) == 1 else "zh"
        c.show_tray = bool(self.sw_show_tray.get_active())
        c.tray_icon_style = "mono" if int(self.row_tray_icon.get_selected()) == 1 else "color"
        c.asr_language = ASR_LANG_VALUES[max(0, min(2, int(self.row_asr_lang.get_selected())))]
        acc_idx = int(self.row_accent.get_selected())
        if acc_idx == 0:
            c.accent_color = "system"
        elif 1 <= acc_idx <= len(ACCENT_VALUE_KEYS):
            c.accent_color = ACCENT_VALUE_KEYS[acc_idx - 1]
        else:
            c.accent_color = self._rgba_to_hex(self.btn_custom_color.get_rgba())
        c.color_scheme = SCHEME_VALUES[max(0, min(2, int(self.row_scheme.get_selected())))]
        c.live_caption_source_mode = self._caption_mode()
        if c.live_caption_source_mode == "system":
            c.live_caption_source_id = ""
            c.live_caption_source_name = ""
        else:
            idx = int(self.row_caption_source.get_selected())
            if 0 <= idx < len(self._caption_source_entries):
                eid, ename, _label = self._caption_source_entries[idx]
                c.live_caption_source_id = eid
                c.live_caption_source_name = ename
        c.live_caption_font = (self.row_caption_font.get_text() or "Sans").strip() or "Sans"
        c.live_caption_font_size = int(round(self.row_caption_size.get_value()))
        c.live_caption_bold = bool(self.sw_caption_bold.get_active())
        c.live_caption_text_color = self._rgba_to_hex(self.btn_caption_color.get_rgba())
        c.live_caption_bg_opacity = int(round(self.row_caption_opacity.get_value()))
        c.live_caption_hold_s = float(self.row_caption_hold.get_value())
        c.live_caption_fade_s = float(self.row_caption_fade.get_value())
        c.live_caption_width_px = int(round(self.row_caption_width.get_value()))
        c.live_caption_locked = bool(self.sw_caption_locked.get_active())
        c.speaker_diarization_enabled = bool(self.sw_speaker_diarization.get_active())
        c.speaker_max_speakers = int(round(self.row_speaker_max.get_value()))
        c.speaker_recluster_interval_s = float(self.row_speaker_interval.get_value())
        c.speaker_window_s = float(self.row_speaker_window.get_value())
        c.speaker_label_bold = bool(self.sw_speaker_bold.get_active())
        c.speaker_label_font_size = int(round(self.row_speaker_label_size.get_value()))
        c.translation_enabled = bool(self.sw_translation.get_active())
        c.translation_device = "CPU"
        target_codes = [code for code, _label in NLLB_TARGETS]
        c.translation_target_lang = target_codes[
            max(0, min(len(target_codes) - 1, int(self.row_translation_target.get_selected())))
        ]
        c.live_caption_translation_color = self._rgba_to_hex(self.btn_caption_translation_color.get_rgba())
        c.asr_device = DEVICES[max(0, min(2, int(self.row_asr_device.get_selected())))]
        c.correction_device = DEVICES[max(0, min(2, int(self.row_corr_device.get_selected())))]
        c.ocr_device = DEVICES[max(0, min(2, int(self.row_ocr_device.get_selected())))]
        c.model_idle_unload_s = float(self.row_unload.get_value())
        c.asr_model_dir = portable_path((self.row_asr_dir.get_text() or "").strip())
        c.correction_model_dir = portable_path((self.row_corr_dir.get_text() or "").strip())
        c.ocr_model_dir = portable_path((self.row_ocr_dir.get_text() or "").strip())
        c.speaker_model_dir = portable_path((self.row_speaker_dir.get_text() or "").strip())
        c.translation_model_dir = portable_path((self.row_translation_dir.get_text() or "").strip())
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
        if which == "caption":
            return "live_caption_hotkey", self.row_caption_key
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
        if cfg.live_caption_hotkey and not is_valid_accelerator(cfg.live_caption_hotkey):
            self._toast(self._t("toast_caption_hotkey_invalid"))
            return
        gpu_changed = any(
            getattr(cfg, key) == "GPU" and getattr(self.cfg, key) != "GPU"
            for key in ("asr_device", "correction_device", "ocr_device")
        )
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
        regs = register_ime_hotkeys(cfg.hotkey, cfg.ocr_hotkey, cfg.live_caption_hotkey)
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
        if gpu_changed:
            self._toast(self._t("toast_gpu_restart_required"))
        else:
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
            for row in (
                self.row_st_asr, self.row_st_corr, self.row_st_ocr, self.row_st_inline,
                self.row_st_speaker, self.row_st_translation,
            ):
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
        speaker = st.get("speaker") or {}
        if not self.cfg.speaker_diarization_enabled:
            self.row_st_speaker.set_subtitle(self._t("state_off"))
        else:
            spk_label = self._state_label(str(speaker.get("state", "")), str(speaker.get("device", "")))
            if speaker.get("error") and speaker.get("state") == "error":
                spk_label = str(speaker.get("error"))[:26]
            self.row_st_speaker.set_subtitle(spk_label)
        transl = st.get("translation") or {}
        if not self.cfg.translation_enabled:
            self.row_st_translation.set_subtitle(self._t("state_off"))
        else:
            tr_label = self._state_label(str(transl.get("state", "")), str(transl.get("device", "")))
            if transl.get("error") and transl.get("state") == "error":
                tr_label = str(transl.get("error"))[:26]
            self.row_st_translation.set_subtitle(tr_label)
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
