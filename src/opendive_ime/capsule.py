"""GNOME-style 26px voice IME capsule (XWayland floating pill, collapses to a 10px ball).

The capsule is a tiny transparent GTK3 X11 window (proven to position/raise itself on
GNOME Wayland via XWayland), drawn directly with Cairo/Pango for minimal footprint and
60 fps-free idle (zero timers when collapsed). A session D-Bus service
`org.opendive.Ime` exposes Toggle/Start/Stop/Status/Reload/ShowSettings/Quit so the
configurable GNOME hotkey and CLI can drive it in a few milliseconds.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
import threading
import time
import warnings
from pathlib import Path
from typing import Any

# XWayland is required for window.move(), always-on-top, transparency and drag on GNOME Wayland.
os.environ.setdefault("GDK_BACKEND", "x11")

import cairo
import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
gi.require_version("Pango", "1.0")
gi.require_version("PangoCairo", "1.0")
gi.require_version("Gio", "2.0")
from gi.repository import Gdk, Gio, GLib, Gtk, Pango, PangoCairo  # noqa: E402

from opendive_ime.config import (  # noqa: E402
    ImeConfig,
    cache_root,
    config_path,
    load_config,
    load_window_state,
    save_window_state,
    state_dir,
    write_autostart,
)
from opendive_ime.controller import ImeController  # noqa: E402
from opendive_ime.hotkey import (  # noqa: E402
    ime_command_prefix,
    launch_detached,
    register_ime_hotkeys,
)
from opendive_ime.ibus_inline import (  # noqa: E402
    InlineIbusClient,
    engine_registered,
    ensure_engine_registered,
    install_component,
)
from opendive_ime.theme import resolve_palette  # noqa: E402
from opendive_ime.translations import tr  # noqa: E402

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore", category=DeprecationWarning, message=".*register_object.*")

BUS_NAME = "org.opendive.Ime"
OBJECT_PATH = "/org/opendive/Ime"
IFACE_NAME = "org.opendive.Ime"
INTROSPECTION_XML = """
<node>
  <interface name="org.opendive.Ime">
    <method name="Toggle"><arg type="s" direction="out"/></method>
    <method name="Start"><arg type="s" direction="out"/></method>
    <method name="Stop"><arg type="s" direction="out"/></method>
    <method name="Cancel"><arg type="s" direction="out"/></method>
    <method name="Ocr"><arg type="s" direction="out"/></method>
    <method name="ToggleLiveCaptions"><arg type="s" direction="out"/></method>
    <method name="ToggleCaptionRecording"><arg type="s" direction="out"/></method>
    <method name="Status"><arg type="s" direction="out"/></method>
    <method name="Reload"><arg type="s" direction="out"/></method>
    <method name="ShowSettings"><arg type="s" direction="out"/></method>
    <method name="ResetPosition"><arg type="s" direction="out"/></method>
    <method name="Quit"><arg type="s" direction="out"/></method>
  </interface>
</node>
"""

PROCESSING_STATES = ("transcribing", "correcting", "injecting", "copying", "ocr")
ACTIVE_VISUAL_STATES = ("listening",) + PROCESSING_STATES

WIN_W = 320
WIN_H = 44
CAP_H = 26
BALL_D = 10.0
BALL_R = BALL_D / 2.0
BALL_CY = 22.0
CAP_CY_OFFSET = 8.0  # expanded capsule center sits 8px higher so its bottom aligns with the dot bottom

# Adwaita-ish palette
ACCENT = (0.208, 0.518, 0.894)      # GNOME blue #3584e4
RED = (0.878, 0.106, 0.141)         # #e01b24
AMBER = (0.961, 0.761, 0.067)       # #f5c211
GREEN = (0.180, 0.761, 0.494)       # #2ec27e
TEXT = (0.965, 0.965, 0.973, 0.96)
TEXT_DIM = (0.82, 0.82, 0.85, 0.92)
SURFACE = (0.125, 0.125, 0.133, 0.94)
SURFACE_BORDER = (1.0, 1.0, 1.0, 0.14)
ERROR_TEXT = (1.0, 0.62, 0.56, 0.98)


def _ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def _rounded_rect(cr: Any, x: float, y: float, w: float, h: float, r: float) -> None:
    r = max(0.0, min(r, w / 2.0, h / 2.0))
    cr.new_sub_path()
    cr.arc(x + w - r, y + r, r, -math.pi / 2.0, 0)
    cr.arc(x + w - r, y + h - r, r, 0, math.pi / 2.0)
    cr.arc(x + r, y + h - r, r, math.pi / 2.0, math.pi)
    cr.arc(x + r, y + r, r, math.pi, 3.0 * math.pi / 2.0)
    cr.close_path()


def _draw_mic(cr: Any, cx: float, cy: float, rgba: tuple[float, float, float, float]) -> None:
    cr.set_source_rgba(*rgba)
    _rounded_rect(cr, cx - 2.7, cy - 6.4, 5.4, 8.2, 2.7)
    cr.fill()
    cr.set_line_width(1.5)
    cr.set_line_cap(cairo.LINE_CAP_ROUND)
    cr.new_sub_path()
    cr.arc(cx, cy - 2.0, 4.4, 0.10 * math.pi, 0.90 * math.pi)
    cr.stroke()
    cr.move_to(cx, cy + 2.4)
    cr.line_to(cx, cy + 5.4)
    cr.stroke()
    cr.move_to(cx - 2.6, cy + 5.4)
    cr.line_to(cx + 2.6, cy + 5.4)
    cr.stroke()


def _draw_spinner(cr: Any, cx: float, cy: float, phase: float, rgba: tuple[float, float, float, float]) -> None:
    cr.set_line_width(1.9)
    cr.set_line_cap(cairo.LINE_CAP_ROUND)
    cr.set_source_rgba(rgba[0], rgba[1], rgba[2], 0.22)
    cr.arc(cx, cy, 5.0, 0, 2.0 * math.pi)
    cr.stroke()
    a0 = (phase * 2.0 * math.pi) % (2.0 * math.pi)
    cr.set_source_rgba(*rgba)
    cr.arc(cx, cy, 5.0, a0, a0 + 1.55 * math.pi)
    cr.stroke()


def _draw_check(cr: Any, cx: float, cy: float, rgba: tuple[float, float, float, float]) -> None:
    cr.set_line_width(2.0)
    cr.set_line_cap(cairo.LINE_CAP_ROUND)
    cr.set_line_join(cairo.LINE_JOIN_ROUND)
    cr.set_source_rgba(*rgba)
    cr.move_to(cx - 4.8, cy + 0.2)
    cr.line_to(cx - 1.2, cy + 3.6)
    cr.line_to(cx + 5.0, cy - 3.6)
    cr.stroke()


def _draw_warn(cr: Any, cx: float, cy: float, rgba: tuple[float, float, float, float]) -> None:
    cr.set_line_width(1.8)
    cr.set_line_cap(cairo.LINE_CAP_ROUND)
    cr.set_source_rgba(*rgba)
    cr.arc(cx, cy, 5.4, 0, 2.0 * math.pi)
    cr.stroke()
    cr.move_to(cx, cy - 2.8)
    cr.line_to(cx, cy + 0.9)
    cr.stroke()
    cr.arc(cx, cy + 2.9, 1.0, 0, 2.0 * math.pi)
    cr.fill()


def _draw_ocr_scan(cr: Any, cx: float, cy: float, phase: float, rgba: tuple[float, float, float, float]) -> None:
    """OCR icon: image frame with a "T" (text in image) and an animated scan line."""
    w, h = 14.0, 12.0
    x, y = cx - w / 2.0, cy - h / 2.0
    cr.save()
    # image/text frame
    _rounded_rect(cr, x, y, w, h, 2.6)
    cr.set_line_width(1.5)
    cr.set_source_rgba(rgba[0], rgba[1], rgba[2], rgba[3] * 0.92)
    cr.stroke()
    # clip interior for the "T" glyph and the sweeping scan line
    _rounded_rect(cr, x + 0.9, y + 0.9, w - 1.8, h - 1.8, 2.0)
    cr.clip()
    # "T" = recognized text
    cr.set_line_width(1.7)
    cr.set_line_cap(cairo.LINE_CAP_ROUND)
    cr.set_source_rgba(rgba[0], rgba[1], rgba[2], rgba[3] * 0.92)
    ty = y + 3.4
    cr.move_to(cx - 3.7, ty)
    cr.line_to(cx + 3.7, ty)
    cr.stroke()
    cr.move_to(cx, ty)
    cr.line_to(cx, ty + 5.2)
    cr.stroke()
    # animated scan line sweeping top -> bottom
    p = (phase * 1.35) % 1.0
    sy = y + 1.3 + p * (h - 2.6)
    grd = cairo.LinearGradient(x, sy, x + w, sy)
    grd.add_color_stop_rgba(0.0, rgba[0], rgba[1], rgba[2], 0.0)
    grd.add_color_stop_rgba(0.5, rgba[0], rgba[1], rgba[2], rgba[3])
    grd.add_color_stop_rgba(1.0, rgba[0], rgba[1], rgba[2], 0.0)
    cr.set_source(grd)
    cr.set_line_width(1.7)
    cr.move_to(x, sy)
    cr.line_to(x + w, sy)
    cr.stroke()
    cr.restore()


def _draw_clipboard_check(cr: Any, cx: float, cy: float, rgba: tuple[float, float, float, float]) -> None:
    """OCR result glyph: clipboard with a check mark (text copied to clipboard)."""
    w, h = 10.5, 12.5
    x, y = cx - w / 2.0, cy - h / 2.0 + 0.7
    cr.save()
    cr.set_line_width(1.5)
    cr.set_line_join(cairo.LINE_JOIN_ROUND)
    cr.set_source_rgba(*rgba)
    _rounded_rect(cr, x, y, w, h, 2.2)
    cr.stroke()
    # clipboard clip on top
    _rounded_rect(cr, cx - 3.0, y - 2.0, 6.0, 3.2, 1.2)
    cr.fill()
    # check mark inside
    cr.set_line_width(1.7)
    cr.set_line_cap(cairo.LINE_CAP_ROUND)
    cr.move_to(cx - 2.6, cy + 0.9)
    cr.line_to(cx - 0.7, cy + 2.8)
    cr.line_to(cx + 2.9, cy - 1.4)
    cr.stroke()
    cr.restore()


class ImeCapsule:
    def __init__(self) -> None:
        self.cfg: ImeConfig = load_config()
        self._startup_devices = {
            "asr_device": self.cfg.asr_device,
            "correction_device": self.cfg.correction_device,
            "ocr_device": self.cfg.ocr_device,
        }
        self._gpu_restart_pending = False
        self.cfg_path = str(Path.home())
        self._state = "idle"
        self._text = ""
        self._meta: dict[str, Any] = {}
        self._anim_t = 0.0
        self._anim_from = 0.0
        self._anim_to = 0.0
        self._anim_start = 0.0
        self._anim_dur = 0.18
        self._timer_id: int | None = None
        self._collapse_id: int | None = None
        self._press_root: tuple[float, float] | None = None
        self._drag_origin: tuple[int, int] | None = None
        self._dragging = False
        self._anchor_x = 0.0
        self._anchor_y = 0.0
        self._geo = (0, 0, 1920, 1080)
        self._last_shape: tuple[int, int, int, int] | None = None
        self._name_acquired = False
        self._bus_owner_id: int | None = None
        self._dbus_conn: Gio.DBusConnection | None = None
        self._quitting = False
        self._quit_requested = False
        self._visible = False
        self._dot_alpha = 1.0
        self._cur_w = 150.0
        self._width_target = 150.0
        self._dot_timer_id: int | None = None
        self._vanishing = False
        self._vanish_start = 0.0
        self._vanish_dur = 0.28
        self._ocr_temp_path: str | None = None
        self._hover_stop = False
        self._tray_indicator: Any = None
        self._tray_api: Any = None
        self._tray_menu: Any = None
        self._ptt_watcher: Any = None
        self._tray_toggle_item: Any = None
        self._tray_ocr_item: Any = None
        self._tray_caption_item: Any = None
        self._tray_record_item: Any = None
        self._tray_toggle_label: Any = None
        self._tray_ocr_label: Any = None
        self._tray_caption_label: Any = None
        self._tray_record_label: Any = None
        self._tray_settings_label: Any = None
        self._tray_reset_label: Any = None
        self._tray_quit_label: Any = None
        self._live_caption_active = False
        self._live_caption_engine: Any = None
        self._caption_window: Any = None
        self._caption_recording = False

        self._palette = resolve_palette(self.cfg.accent_color, self.cfg.color_scheme)
        self._width_target = 150.0
        self._theme_handlers: list[int] = []
        self._theme_iface: Any = None
        self._inline_client = InlineIbusClient()
        self._build_window()
        self._init_position()
        self._connect_gnome_theme()
        self.controller = ImeController(
            self.cfg,
            on_state=self._on_controller_state_threadsafe,
            clipboard_set=self._set_clipboard_threadsafe,
            clipboard_restore=self._restore_clipboard_threadsafe,
            inline_sink=self._inline_client,
        )

    def _refresh_palette(self) -> None:
        self._palette = resolve_palette(self.cfg.accent_color, self.cfg.color_scheme)

    def _connect_gnome_theme(self) -> None:
        try:
            iface = Gio.Settings.new("org.gnome.desktop.interface")
            self._theme_iface = iface
            for key in ("accent-color", "color-scheme", "gtk-theme"):
                try:
                    self._theme_handlers.append(iface.connect(f"changed::{key}", self._on_gnome_theme_changed))
                except Exception:
                    pass
        except Exception as exc:
            logger.debug("GNOME theme settings unavailable: %s", exc)

    def _on_gnome_theme_changed(self, *_args: Any) -> None:
        self._refresh_palette()
        try:
            self.area.queue_draw()
        except Exception:
            pass

    # ----------------------------------------------------------------- window
    def _build_window(self) -> None:
        self._refresh_geo()
        self.win = Gtk.Window(type=Gtk.WindowType.TOPLEVEL)
        self.win.set_decorated(False)
        self.win.set_resizable(False)
        self.win.set_default_size(WIN_W, WIN_H)
        self.win.set_size_request(WIN_W, WIN_H)
        self.win.set_type_hint(Gdk.WindowTypeHint.DOCK)
        self.win.set_keep_above(True)
        self.win.stick()
        self.win.set_skip_taskbar_hint(True)
        self.win.set_skip_pager_hint(True)
        self.win.set_accept_focus(False)
        self.win.set_focus_on_map(False)
        self.win.set_app_paintable(True)
        try:
            self.win.set_visual(self.win.get_screen().get_rgba_visual())
        except Exception:
            pass

        self.area = Gtk.DrawingArea()
        self.area.set_size_request(WIN_W, WIN_H)
        self.area.set_can_focus(False)
        self.area.add_events(
            Gdk.EventMask.BUTTON_PRESS_MASK
            | Gdk.EventMask.BUTTON_RELEASE_MASK
            | Gdk.EventMask.POINTER_MOTION_MASK
            | Gdk.EventMask.SCROLL_MASK
        )
        self.win.add_events(
            Gdk.EventMask.BUTTON_PRESS_MASK | Gdk.EventMask.BUTTON_RELEASE_MASK | Gdk.EventMask.POINTER_MOTION_MASK
        )
        self.area.connect("draw", self._on_draw)
        self.win.connect("button-press-event", self._on_button_press)
        self.win.connect("button-release-event", self._on_button_release)
        self.win.connect("motion-notify-event", self._on_motion)
        self.win.connect("leave-notify-event", self._on_leave)
        self.win.connect("delete-event", self._on_delete)
        self.win.add(self.area)
        self.win.realize()

    def _refresh_geo(self) -> None:
        try:
            display = Gdk.Display.get_default()
            mon = display.get_primary_monitor() or display.get_monitor(0)
            geo = mon.get_geometry() if mon else None
            if geo is not None:
                self._geo = (int(geo.x), int(geo.y), int(geo.width), int(geo.height))
                return
        except Exception:
            pass
        scr = Gdk.Screen.get_default()
        self._geo = (0, 0, int(scr.get_width()), int(scr.get_height())) if scr else (0, 0, 1920, 1080)

    def _clamp_anchor(self, x: float, y: float) -> tuple[float, float]:
        gx, gy, gw, gh = self._geo
        half = max(self._capsule_w() / 2.0 + 4.0, WIN_W / 2.0)
        min_x = gx + half
        max_x = gx + gw - half
        if min_x > max_x:
            min_x = max_x = gx + gw / 2.0
        nx = max(min_x, min(max_x, x))
        ny = max(gy + CAP_H / 2.0 + 2.0, min(gy + gh - CAP_H / 2.0 - 2.0, y))
        return nx, ny

    def _bottom_y(self) -> float:
        gx, gy, gw, gh = self._geo
        return gy + gh - float(self.cfg.bottom_margin_px) - BALL_R

    def _init_position(self) -> None:
        st = load_window_state()
        gx, gy, gw, gh = self._geo
        default_x = gx + gw / 2.0
        default_y = self._bottom_y()
        x = float(st.get("anchor_x", default_x))
        y = float(st.get("anchor_y", default_y))
        if y > gy + gh or y < gy or x < gx or x > gx + gw:
            x, y = default_x, default_y
        self._anchor_x, self._anchor_y = self._clamp_anchor(x, y)
        self._apply_window_position()

    def _apply_window_position(self) -> None:
        wx = int(round(self._anchor_x - WIN_W / 2.0))
        wy = int(round(self._anchor_y - BALL_CY))
        self.win.move(wx, wy)

    def _capsule_w(self) -> float:
        return float(self.cfg.capsule_width_px)

    def _capsule_geom(self, t: float) -> tuple[float, float, float, float]:
        t = max(0.0, min(1.0, t))
        target = max(40.0, min(self._capsule_w(), self._cur_w))
        w = BALL_D + (target - BALL_D) * t
        h = BALL_D + (CAP_H - BALL_D) * t
        cx = WIN_W / 2.0
        cy = BALL_CY - CAP_CY_OFFSET * t
        return cx - w / 2.0, cy - h / 2.0, w, h

    # ------------------------------------------------------------------ shape
    def _update_input_shape(self, t: float | None = None) -> None:
        tt = self._anim_t if t is None else t
        if not self._visible:
            return
        x, y, w, h = self._capsule_geom(tt)
        if tt < 0.12:
            pad = 9.0
            rect = (int(WIN_W / 2 - pad), int(BALL_CY - pad), int(2 * pad), int(2 * pad))
        else:
            rect = (int(x) - 1, int(y) - 1, int(w) + 2, int(h) + 2)
        if rect == self._last_shape:
            return
        self._last_shape = rect
        try:
            region = cairo.Region(cairo.RectangleInt(*rect))
            self.win.input_shape_combine_region(region)
        except Exception as exc:
            logger.debug("input_shape_combine_region failed: %s", exc)

    def _hit_capsule(self, lx: float, ly: float) -> bool:
        if not self._visible:
            return False
        if self._anim_t < 0.12:
            return math.hypot(lx - WIN_W / 2.0, ly - BALL_CY) <= 10.0
        x, y, w, h = self._capsule_geom(self._anim_t)
        return x <= lx <= x + w and y <= ly <= y + h

    # --------------------------------------------------------------- sizing
    def _compute_width_target(self, state: str, text: str = "") -> float:
        if state == "listening":
            # Icon-only listening pill: mic + waveform + stop button (no text hint).
            return min(float(self.cfg.capsule_width_px), 116.0)
        # Processing / result / error: icon-only compact pill.
        return 46.0

    def _update_width_target(self, state: str, text: str = "", immediate: bool = False) -> None:
        target = self._compute_width_target(state, text)
        self._width_target = target
        if immediate or not self._visible:
            self._cur_w = target

    # ------------------------------------------------------------------ draw
    def _on_draw(self, _widget: Any, cr: Any) -> bool:
        cr.set_operator(cairo.OPERATOR_SOURCE)
        cr.set_source_rgba(0, 0, 0, 0)
        cr.paint()
        cr.set_operator(cairo.OPERATOR_OVER)

        t = self._anim_t
        state = self._state
        phase = time.monotonic()

        pal = self._palette
        accent = pal["accent"]
        amber = pal["amber"]
        green = pal["green"]
        red = pal["red"]
        error_text = pal["error_text"]

        if t <= 0.001:
            # 10px dot (lingers after collapsing, then fades away)
            if not self._visible:
                return False
            cx, cy = WIN_W / 2.0, BALL_CY
            da = self._dot_alpha
            col = accent
            if state == "listening":
                col = accent
                pulse = 0.5 + 0.5 * math.sin(phase * 5.2)
                cr.set_source_rgba(accent[0], accent[1], accent[2], (0.20 + 0.22 * pulse) * da)
                cr.arc(cx, cy, BALL_R + 2.2 + 1.6 * pulse, 0, 2 * math.pi)
                cr.fill()
            elif state in ("ocr", "copying"):
                col = accent
            elif state in PROCESSING_STATES:
                col = amber
            elif state == "result":
                col = green
            elif state == "error":
                col = red
            else:
                cr.set_source_rgba(accent[0], accent[1], accent[2], 0.16 * da)
                cr.arc(cx, cy, BALL_R + 2.4, 0, 2 * math.pi)
                cr.fill()
            cr.set_source_rgba(col[0], col[1], col[2], 0.98 * da)
            cr.arc(cx, cy, BALL_R, 0, 2 * math.pi)
            cr.fill()
            cr.set_source_rgba(1, 1, 1, 0.22 * da)
            cr.arc(cx - 1.3, cy - 1.5, 1.6, 0, 2 * math.pi)
            cr.fill()
            self._update_input_shape(t)
            return False

        x, y, w, h = self._capsule_geom(t)
        r = h / 2.0
        cx = WIN_W / 2.0
        cy = BALL_CY - CAP_CY_OFFSET * t
        dark = bool(pal.get("dark", True))
        # Soft accent glow while actively listening / scanning an image
        if state == "listening":
            pulse = 0.5 + 0.5 * math.sin(phase * 4.6)
            _rounded_rect(cr, x - 2.0, y - 2.0, w + 4.0, h + 4.0, r + 2.0)
            cr.set_source_rgba(accent[0], accent[1], accent[2], (0.07 + 0.07 * pulse) * min(1.0, t * 1.5))
            cr.fill()
        elif state in ("ocr", "copying"):
            pulse = 0.5 + 0.5 * math.sin(phase * 3.2)
            _rounded_rect(cr, x - 2.0, y - 2.0, w + 4.0, h + 4.0, r + 2.0)
            cr.set_source_rgba(accent[0], accent[1], accent[2], (0.07 + 0.05 * pulse) * min(1.0, t * 1.5))
            cr.fill()
        # Layered soft shadow for a floating GNOME OSD feel
        for grow, dy, alpha in ((3.0, 4.0, 0.10), (2.0, 2.5, 0.13), (1.0, 1.0, 0.16)):
            if dark:
                cr.set_source_rgba(0.0, 0.0, 0.0, alpha * 0.85)
            else:
                cr.set_source_rgba(0.0, 0.0, 0.0, alpha * 0.55)
            _rounded_rect(cr, x - grow, y - grow + dy, w + 2 * grow, h + 2 * grow, r + grow)
            cr.fill()
        # Surface with subtle vertical gradient (Adwaita-like sheen)
        grad = cairo.LinearGradient(0, y, 0, y + h)
        sf = pal["surface"]
        if dark:
            grad.add_color_stop_rgba(0.0, sf[0] + 0.035, sf[1] + 0.035, sf[2] + 0.04, sf[3])
            grad.add_color_stop_rgba(1.0, max(0.0, sf[0] - 0.02), max(0.0, sf[1] - 0.02), max(0.0, sf[2] - 0.02), sf[3])
        else:
            grad.add_color_stop_rgba(0.0, 1.0, 1.0, 1.0, sf[3])
            grad.add_color_stop_rgba(1.0, sf[0] - 0.02, sf[1] - 0.02, sf[2] - 0.02, sf[3])
        _rounded_rect(cr, x, y, w, h, r)
        cr.set_source(grad)
        cr.fill_preserve()
        cr.set_line_width(1.0)
        if state in ("ocr", "copying"):
            cr.set_source_rgba(accent[0], accent[1], accent[2], 0.42 * min(1.0, t * 1.5))
        else:
            cr.set_source_rgba(*pal["border"])
        cr.stroke()

        alpha = max(0.0, min(1.0, (t - 0.28) / 0.60))
        if alpha <= 0.01:
            self._update_input_shape(t)
            return False

        def rgba(c: tuple[float, float, float], a: float = 1.0) -> tuple[float, float, float, float]:
            return (c[0], c[1], c[2], a * alpha)

        if state == "listening":
            # Compact listening pill: mic + live waveform + stop button, NO text hint.
            icon_x = x + 18.0
            _draw_mic(cr, icon_x, cy, rgba(accent))
            level = max(0.08, min(1.0, self.controller.level))
            bars_left = x + 39.5
            cr.set_source_rgba(accent[0], accent[1], accent[2], 0.95 * alpha)
            for i in range(6):
                pat = 0.42 + 0.58 * abs(math.sin(phase * 2.6 + i * 0.85))
                bh = 2.6 + 11.2 * level * pat
                bx = bars_left + i * 4.6
                _rounded_rect(cr, bx, cy - bh / 2.0, 2.6, bh, 1.3)
                cr.fill()
            # Stop button on the right
            btn_cx = x + w - 20.0
            btn_r = 9.0
            if self._hover_stop:
                cr.set_source_rgba(accent[0] * 0.92 + 0.08, accent[1] * 0.92 + 0.08, accent[2] * 0.92 + 0.08, 1.0 * alpha)
            else:
                cr.set_source_rgba(accent[0], accent[1], accent[2], 0.96 * alpha)
            cr.arc(btn_cx, cy, btn_r, 0, 2 * math.pi)
            cr.fill()
            cr.set_source_rgba(1.0, 1.0, 1.0, 0.97 * alpha)
            _rounded_rect(cr, btn_cx - 3.2, cy - 3.2, 6.4, 6.4, 1.7)
            cr.fill()
        else:
            # Processing / result / error: centered icon only (no text at all).
            kind = (self._meta or {}).get("kind")
            icon_x = x + w / 2.0
            if state in ("ocr", "copying"):
                # OCR-specific style: accent border/glow + scanning-image glyph.
                _draw_ocr_scan(cr, icon_x, cy, phase, rgba(accent))
            elif state in PROCESSING_STATES:
                _draw_spinner(cr, icon_x, cy, phase * 1.35, rgba(amber))
            elif state == "result":
                if kind == "ocr":
                    _draw_clipboard_check(cr, icon_x, cy, rgba(green))
                else:
                    _draw_check(cr, icon_x, cy, rgba(green))
            elif state == "error":
                _draw_warn(cr, icon_x, cy, rgba(error_text))
            else:
                _draw_mic(cr, icon_x, cy, rgba(accent))

        self._update_input_shape(t)
        return False

    # -------------------------------------------------------------- animation
    def _start_anim(self, target: float) -> None:
        target = max(0.0, min(1.0, target))
        if abs(target - self._anim_to) < 1e-6 and abs(self._anim_t - target) < 1e-6:
            self._ensure_timer()
            return
        self._anim_from = self._anim_t
        self._anim_to = target
        self._anim_start = time.monotonic()
        self._ensure_timer()

    def _ensure_timer(self) -> None:
        if self._timer_id is None:
            self._timer_id = GLib.timeout_add(33, self._on_tick)

    def _stop_anim_timer_if_idle(self) -> None:
        active = self._state in ACTIVE_VISUAL_STATES
        animating = abs(self._anim_t - self._anim_to) > 1e-6
        width_anim = self._visible and abs(self._cur_w - self._width_target) > 0.5
        if not active and not animating and not width_anim and not self._vanishing and self._timer_id is not None:
            try:
                GLib.source_remove(self._timer_id)
            except Exception:
                pass
            self._timer_id = None

    def _cancel_dot_timers(self) -> None:
        if self._dot_timer_id is not None:
            try:
                GLib.source_remove(self._dot_timer_id)
            except Exception:
                pass
            self._dot_timer_id = None
        self._vanishing = False
        self._dot_alpha = 1.0

    def _on_collapse_finished(self) -> None:
        """Capsule finished shrinking to the 10px dot: return to idle and linger, then vanish."""
        if self._state in ("result", "error"):
            self.controller.mark_idle()
        self._schedule_dot_vanish()

    def _schedule_dot_vanish(self) -> None:
        if self._dot_timer_id is not None:
            try:
                GLib.source_remove(self._dot_timer_id)
            except Exception:
                pass
            self._dot_timer_id = None
        linger_ms = int(max(0.0, float(self.cfg.dot_linger_s)) * 1000)
        if linger_ms <= 0:
            self._start_vanish()
        else:
            self._dot_timer_id = GLib.timeout_add(linger_ms, self._on_dot_timer)

    def _on_dot_timer(self) -> bool:
        self._dot_timer_id = None
        self._start_vanish()
        return False

    def _start_vanish(self) -> None:
        if not self._visible or self._anim_t > 0.001:
            return
        self._vanishing = True
        self._vanish_start = time.monotonic()
        self._ensure_timer()

    def _finish_vanish(self) -> None:
        self._vanishing = False
        self._dot_alpha = 1.0
        if self._visible:
            try:
                self.win.hide()
            except Exception:
                pass
            self._visible = False
            self._last_shape = None

    def _show_window(self) -> None:
        """Show the window (if hidden) and keep it above other windows."""
        if not self._visible:
            self._visible = True
            self._cur_w = self._width_target
            self._last_shape = None
            self._apply_window_position()
            self.win.show_all()
            try:
                self.win.set_keep_above(True)
            except Exception:
                pass
            self.win.move(int(round(self._anchor_x - WIN_W / 2.0)), int(round(self._anchor_y - BALL_CY)))
        self._update_input_shape(self._anim_t)

    def _on_tick(self) -> bool:
        now = time.monotonic()
        if abs(self._anim_t - self._anim_to) > 1e-9:
            p = (now - self._anim_start) / max(0.01, self._anim_dur)
            e = _ease_out_cubic(p)
            self._anim_t = self._anim_from + (self._anim_to - self._anim_from) * e
            if p >= 1.0:
                self._anim_t = self._anim_to
                if self._anim_to <= 0.001:
                    self._on_collapse_finished()
            self.area.queue_draw()
            return True
        width_animating = False
        if self._visible and abs(self._cur_w - self._width_target) > 0.4:
            self._cur_w += (self._width_target - self._cur_w) * 0.30
            if abs(self._cur_w - self._width_target) <= 0.5:
                self._cur_w = self._width_target
            width_animating = True
            self._update_input_shape(self._anim_t)
        if self._state in ACTIVE_VISUAL_STATES and self._visible:
            self.area.queue_draw()
            return True
        if self._vanishing:
            p = (now - self._vanish_start) / max(0.05, self._vanish_dur)
            if p >= 1.0:
                self._finish_vanish()
                self._timer_id = None
                return False
            self._dot_alpha = max(0.0, 1.0 - _ease_out_cubic(p))
            self.area.queue_draw()
            return True
        if width_animating:
            self.area.queue_draw()
            return True
        self._stop_anim_timer_if_idle()
        return False

    def _cancel_collapse_timer(self) -> None:
        if self._collapse_id is not None:
            try:
                GLib.source_remove(self._collapse_id)
            except Exception:
                pass
            self._collapse_id = None

    def _schedule_collapse(self) -> None:
        self._cancel_collapse_timer()
        delay_ms = int(max(0.4, float(self.cfg.collapse_delay_s)) * 1000)
        self._collapse_id = GLib.timeout_add(delay_ms, self._collapse_now)

    def _collapse_now(self) -> bool:
        self._collapse_id = None
        if self._state not in ("result", "error"):
            return False
        self._start_anim(0.0)
        return False

    # -------------------------------------------------------------- callbacks
    def _on_controller_state_threadsafe(self, state: str, text: str, extra: dict[str, Any]) -> None:
        GLib.idle_add(self._on_controller_state, state, text, dict(extra or {}))

    def _on_controller_state(self, state: str, text: str, extra: dict[str, Any]) -> bool:
        old_target = self._width_target
        self._state = state
        self._text = text or ""
        self._meta = extra
        if state != "listening":
            self._hover_stop = False
        self._update_width_target(state, self._text, immediate=not self._visible)
        if self._visible and abs(old_target - self._width_target) > 0.5:
            self._ensure_timer()
        if state == "listening":
            self._cancel_collapse_timer()
            self._cancel_dot_timers()
            self._show_window()
            self._start_anim(1.0)
        elif state in PROCESSING_STATES:
            self._cancel_collapse_timer()
            self._cancel_dot_timers()
            self._show_window()
            self._start_anim(1.0)
        elif state in ("result", "error"):
            self._cancel_dot_timers()
            self._show_window()
            self._start_anim(1.0)
            self._schedule_collapse()
            if self._ocr_temp_path:
                try:
                    os.unlink(self._ocr_temp_path)
                except Exception:
                    pass
                self._ocr_temp_path = None
        elif state == "idle":
            self._cancel_collapse_timer()
            if self._visible:
                if self._anim_t > 0.001:
                    self._start_anim(0.0)
                elif not self._vanishing and self._dot_timer_id is None:
                    self._schedule_dot_vanish()
        self._update_tray_state(state)
        self.area.queue_draw()
        return False

    def _tray_tr(self, text: str) -> str:
        return tr(self.cfg.ui_language, text)

    def _set_tray_label(self, item: Any, label_widget: Any, text: str) -> None:
        try:
            if label_widget is not None:
                label_widget.set_label(text)
            elif item is not None:
                item.set_label(text)
        except Exception:
            pass

    def _apply_tray_language(self) -> None:
        lang = self.cfg.ui_language
        state = self._state
        busy = state in PROCESSING_STATES
        if state == "listening":
            toggle_text = tr(lang, "tray_stop_dictation")
        elif busy:
            toggle_text = tr(lang, "tray_working")
        else:
            toggle_text = tr(lang, "tray_start_dictation")
        self._set_tray_label(self._tray_toggle_item, self._tray_toggle_label, toggle_text)
        self._set_tray_label(self._tray_ocr_item, self._tray_ocr_label, tr(lang, "tray_ocr_clipboard"))
        cap_text = tr(lang, "tray_caption_stop" if self._live_caption_active else "tray_caption_start")
        self._set_tray_label(self._tray_caption_item, self._tray_caption_label, cap_text)
        rec_text = tr(lang, "tray_record_stop" if self._caption_recording else "tray_record_start")
        self._set_tray_label(self._tray_record_item, self._tray_record_label, rec_text)
        self._set_tray_label(self._tray_settings_item, self._tray_settings_label, tr(lang, "tray_settings"))
        self._set_tray_label(self._tray_reset_item, self._tray_reset_label, tr(lang, "tray_reset_position"))
        self._set_tray_label(self._tray_quit_item, self._tray_quit_label, tr(lang, "tray_quit"))

    def _apply_tray_icon(self) -> None:
        if self._tray_indicator is None:
            return
        name = "tray-mono.svg" if self.cfg.tray_icon_style == "mono" else "tray-color.svg"
        icon_path = Path(__file__).resolve().parent / "icons" / name
        try:
            self._tray_indicator.set_icon_full(str(icon_path), "openDive IME")
        except Exception:
            try:
                self._tray_indicator.set_icon(str(icon_path))
            except Exception as exc:
                logger.debug("Tray icon update failed: %s", exc)

    def _make_tray_item(self, icon_name: str, text: str, cb: Any) -> tuple[Any, Any]:
        item = Gtk.MenuItem()
        box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        img = Gtk.Image.new_from_icon_name(icon_name, Gtk.IconSize.MENU)
        lbl = Gtk.Label(label=text)
        lbl.set_xalign(0.0)
        box.pack_start(img, False, False, 0)
        box.pack_start(lbl, True, True, 0)
        item.add(box)
        item.connect("activate", lambda *_: cb())
        return item, lbl

    def _update_tray_state(self, state: str) -> None:
        if self._tray_toggle_item is None:
            return
        busy = state in PROCESSING_STATES
        try:
            self._apply_tray_language()
            self._tray_toggle_item.set_sensitive(not busy)
            if self._tray_ocr_item is not None:
                self._tray_ocr_item.set_sensitive(not busy)
        except Exception:
            pass

    def _start_assistant_ptt(self) -> None:
        """Physical Assistant key (evdev 583): hold to talk (release ends + corrects), tap to toggle."""
        try:
            from opendive_ime.evdev_ptt import EvdevAssistantPttWatcher

            watcher = EvdevAssistantPttWatcher()

            def _on_ptt(pressed: bool, trigger: str) -> None:
                if pressed:
                    self.controller.start_ptt(trigger)
                else:
                    self.controller.stop_ptt(trigger)

            watcher.bind(_on_ptt)
            if watcher.start():
                self._ptt_watcher = watcher
                st = watcher.status()
                logger.info(
                    "Assistant key PTT active on %s (keycode %s)",
                    st.get("device_path"), st.get("keycode"),
                )
        except Exception as exc:
            logger.info("Assistant key PTT unavailable: %s", exc)

    def _setup_tray(self) -> None:
        """Add/show or hide the GNOME top-bar tray indicator (StatusNotifierItem)."""
        if self._tray_indicator is not None:
            try:
                if self.cfg.show_tray:
                    self._tray_indicator.set_status(self._tray_api.IndicatorStatus.ACTIVE)
                    self._apply_tray_icon()
                    self._apply_tray_language()
                    self._tray_toggle_item.set_sensitive(self._state not in PROCESSING_STATES)
                else:
                    self._tray_indicator.set_status(self._tray_api.IndicatorStatus.PASSIVE)
            except Exception as exc:
                logger.debug("Tray visibility update failed: %s", exc)
            return
        if not self.cfg.show_tray:
            logger.info("Tray icon disabled in settings")
            return
        try:
            gi.require_version("AyatanaAppIndicator3", "0.1")
            from gi.repository import AyatanaAppIndicator3 as AppIndicator3
        except Exception as exc:
            logger.warning("Tray indicator unavailable: %s", exc)
            return
        try:
            lang = self.cfg.ui_language
            ind = AppIndicator3.Indicator.new(
                "opendive-ime",
                "audio-input-microphone-symbolic",
                AppIndicator3.IndicatorCategory.APPLICATION_STATUS,
            )
            ind.set_title("openDive 语音输入法")
            ind.set_status(AppIndicator3.IndicatorStatus.ACTIVE)
            menu = Gtk.Menu()
            self._tray_toggle_item, self._tray_toggle_label = self._make_tray_item(
                "audio-input-microphone-symbolic", tr(lang, "tray_start_dictation"), self.controller.toggle
            )
            menu.append(self._tray_toggle_item)
            self._tray_ocr_item, self._tray_ocr_label = self._make_tray_item(
                "scanner-symbolic", tr(lang, "tray_ocr_clipboard"), self._start_ocr_from_clipboard
            )
            menu.append(self._tray_ocr_item)
            self._tray_caption_item, self._tray_caption_label = self._make_tray_item(
                "media-view-subtitles-symbolic", tr(lang, "tray_caption_start"), self._toggle_live_captions
            )
            menu.append(self._tray_caption_item)
            self._tray_record_item, self._tray_record_label = self._make_tray_item(
                "media-record-symbolic", tr(lang, "tray_record_start"), self._toggle_caption_recording
            )
            menu.append(self._tray_record_item)
            menu.append(Gtk.SeparatorMenuItem())
            self._tray_settings_item, self._tray_settings_label = self._make_tray_item(
                "preferences-system-symbolic", tr(lang, "tray_settings"), self._open_settings
            )
            menu.append(self._tray_settings_item)
            self._tray_reset_item, self._tray_reset_label = self._make_tray_item(
                "view-refresh-symbolic", tr(lang, "tray_reset_position"), self._reset_position
            )
            menu.append(self._tray_reset_item)
            menu.append(Gtk.SeparatorMenuItem())
            self._tray_quit_item, self._tray_quit_label = self._make_tray_item(
                "application-exit-symbolic", tr(lang, "tray_quit"), self.quit
            )
            menu.append(self._tray_quit_item)
            menu.show_all()
            ind.set_menu(menu)
            self._tray_indicator = ind
            self._tray_api = AppIndicator3
            self._tray_menu = menu
            self._apply_tray_icon()
            logger.info("Tray indicator registered (language=%s)", lang)
        except Exception as exc:
            logger.warning("Failed to create tray indicator: %s", exc)

    # ------------------------------------------------------------- clipboard
    def _set_clipboard_threadsafe(self, text: str) -> tuple[bool, str | None]:
        ev = threading.Event()
        res: dict[str, Any] = {"ok": False, "prev": None, "restore": bool(self.cfg.restore_clipboard)}

        def do_set() -> bool:
            try:
                cb = Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD)
                holder: dict[str, Any] = {"prev": None}

                def finish() -> bool:
                    try:
                        cb.set_text(text, -1)
                        cb.store()
                        res["ok"] = True
                        res["prev"] = holder.get("prev")
                    except Exception as exc:
                        res["err"] = str(exc)
                    finally:
                        ev.set()
                    return False

                if res["restore"]:
                    def got_prev(_clip: Any, prev: str | None, _data: Any) -> None:
                        holder["prev"] = prev

                    try:
                        cb.request_text(got_prev, None)
                    except Exception:
                        pass
                    GLib.timeout_add(60, finish)
                else:
                    finish()
            except Exception as exc:
                res["err"] = str(exc)
                ev.set()
            return False

        GLib.idle_add(do_set)
        if not ev.wait(timeout=1.2):
            logger.warning("Clipboard set timed out")
            return False, None
        return bool(res.get("ok")), res.get("prev") if isinstance(res.get("prev"), str) else None

    def _restore_clipboard_threadsafe(self, text: str) -> None:
        def do_restore() -> bool:
            try:
                cb = Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD)
                cb.set_text(text, -1)
                cb.store()
            except Exception as exc:
                logger.debug("Clipboard restore failed: %s", exc)
            return False

        GLib.idle_add(do_restore)

    # ------------------------------------------------------------------ input
    def _set_cursor(self, name: str | None) -> None:
        try:
            gdk_win = self.win.get_window()
            if gdk_win is None:
                return
            if name:
                cursor = Gdk.Cursor.new_from_name(Gdk.Display.get_default(), name)
                gdk_win.set_cursor(cursor)
            else:
                gdk_win.set_cursor(None)
        except Exception:
            pass

    def _stop_button_hit(self, lx: float, ly: float) -> bool:
        if not self._visible or self._state != "listening" or self._anim_t <= 0.001:
            return False
        x, y, w, h = self._capsule_geom(self._anim_t)
        btn_cx = x + w - 20.0
        btn_cy = y + h / 2.0
        return math.hypot(lx - btn_cx, ly - btn_cy) <= 12.0

    def _on_leave(self, _widget: Any, _event: Any) -> bool:
        if self._hover_stop:
            self._hover_stop = False
            self._set_cursor(None)
            self.area.queue_draw()
        return False

    def _on_button_press(self, _widget: Any, event: Any) -> bool:
        if not self._hit_capsule(event.x, event.y):
            return False
        if event.button == 3:
            self._show_menu(event)
            return True
        if event.button != 1:
            return False
        self._press_root = (float(event.x_root), float(event.y_root))
        pos = self.win.get_position()
        self._drag_origin = (int(pos[0]), int(pos[1]))
        self._dragging = False
        return True

    def _on_motion(self, _widget: Any, event: Any) -> bool:
        if self._press_root is None or self._drag_origin is None:
            hover = self._stop_button_hit(float(event.x), float(event.y))
            if hover != self._hover_stop:
                self._hover_stop = hover
                self._set_cursor("pointer" if hover else None)
                self.area.queue_draw()
            return False
        dx = float(event.x_root) - self._press_root[0]
        dy = float(event.y_root) - self._press_root[1]
        if not self._dragging:
            if math.hypot(dx, dy) <= 4.0:
                return True
            self._dragging = True
            self._set_cursor("grabbing")
        nx = int(round(self._drag_origin[0] + dx))
        ny = int(round(self._drag_origin[1] + dy))
        gx, gy, gw, gh = self._geo
        nx = max(gx - 8, min(gx + gw - WIN_W + 8, nx))
        ny = max(gy, min(gy + gh - WIN_H, ny))
        self.win.move(nx, ny)
        self._anchor_x = nx + WIN_W / 2.0
        self._anchor_y = ny + BALL_CY
        return True

    def _on_button_release(self, _widget: Any, event: Any) -> bool:
        if event.button != 1 or self._press_root is None:
            return False
        was_drag = self._dragging
        self._press_root = None
        self._drag_origin = None
        self._dragging = False
        self._set_cursor(None)
        if was_drag:
            gx, gy, gw, gh = self._geo
            # Magnetic snap to the bottom edge when dropped near it.
            if self._anchor_y >= gy + gh - 110.0:
                self._anchor_y = self._bottom_y()
            self._anchor_x, self._anchor_y = self._clamp_anchor(self._anchor_x, self._anchor_y)
            self._apply_window_position()
            save_window_state(anchor_x=self._anchor_x, anchor_y=self._anchor_y)
            self.area.queue_draw()
            return True
        # Plain click (including the stop button) toggles listening / finishes recording.
        self.controller.toggle()
        return True

    def _menu_tr(self, key: str) -> str:
        return tr(self.cfg.ui_language, key)

    def _show_menu(self, event: Any) -> None:
        menu = Gtk.Menu()
        state = self.controller.state
        if state == "listening":
            toggle_label = self._menu_tr("tray_stop_dictation")
        elif state in PROCESSING_STATES:
            toggle_label = self._menu_tr("tray_working")
        else:
            toggle_label = self._menu_tr("tray_start_dictation")

        def add(label: str, cb: Any, sensitive: bool = True) -> None:
            item = Gtk.MenuItem(label=label)
            item.set_sensitive(sensitive)
            item.connect("activate", lambda *_: cb())
            menu.append(item)

        add(toggle_label, lambda: self.controller.toggle(), sensitive=state == "listening" or state not in PROCESSING_STATES)
        add(self._menu_tr("取消录音"), lambda: self.controller.cancel_listening(), sensitive=state == "listening")
        add(self._menu_tr("tray_ocr_clipboard"), self._start_ocr_from_clipboard, sensitive=not self.controller.is_busy())
        add(
            self._menu_tr("tray_caption_stop" if self._live_caption_active else "tray_caption_start"),
            self._toggle_live_captions,
        )
        add(
            self._menu_tr("tray_record_stop" if self._caption_recording else "tray_record_start"),
            self._toggle_caption_recording,
        )
        menu.append(Gtk.SeparatorMenuItem())
        add(self._menu_tr("tray_settings"), self._open_settings)
        add(self._menu_tr("重置位置到底部中央"), self._reset_position)
        add(self._menu_tr("重新加载配置"), self._reload_config)
        menu.append(Gtk.SeparatorMenuItem())
        add(self._menu_tr("tray_quit"), self.quit)
        menu.show_all()
        try:
            menu.attach_to_widget(self.win, None)
        except Exception:
            pass
        menu.popup_at_pointer(event)

    def _reset_position(self) -> None:
        gx, gy, gw, gh = self._geo
        self._anchor_x = gx + gw / 2.0
        self._anchor_y = self._bottom_y()
        self._apply_window_position()
        save_window_state(anchor_x=self._anchor_x, anchor_y=self._anchor_y)
        self.area.queue_draw()

    def _open_settings(self) -> None:
        try:
            script = Path(sys.executable).parent / "opendive-ime-settings"
            if script.is_file():
                launch_detached([str(script)])
            else:
                launch_detached([sys.executable, "-m", "opendive_ime.settings"])
        except Exception as exc:
            logger.warning("Failed to open settings: %s", exc)

    # ------------------------------------------------------- live captions
    def _ensure_caption_window(self) -> Any:
        if self._caption_window is None:
            from opendive_ime.caption_window import LiveCaptionWindow

            self._caption_window = LiveCaptionWindow(self.cfg)
        return self._caption_window

    def _on_caption_update_threadsafe(self, lines: list[Any]) -> None:
        GLib.idle_add(self._apply_caption_lines, list(lines))

    def _apply_caption_lines(self, lines: list[Any]) -> bool:
        if self._live_caption_active and self._caption_window is not None:
            try:
                self._caption_window.update_lines(lines)
            except Exception:
                logger.debug("Caption window update failed", exc_info=True)
        return False

    def _start_live_captions(self) -> str:
        if self._live_caption_active:
            return "on"
        from opendive_ime.live_caption import LiveCaptionEngine

        win = self._ensure_caption_window()
        try:
            win.apply_config(self.cfg)
            win.update_lines([])
        except Exception:
            pass
        engine = LiveCaptionEngine(
            get_config=lambda: self.cfg,
            worker=self.controller.worker,
            on_update=self._on_caption_update_threadsafe,
        )
        try:
            engine.start(self.cfg)
        except Exception as exc:
            logger.warning("Starting live captions failed: %s", exc)
            return f"error: {exc}"
        self._live_caption_engine = engine
        self._live_caption_active = True
        try:
            win.show_window()
        except Exception as exc:
            logger.warning("Showing caption window failed: %s", exc)
        self._apply_tray_language()
        return "on"

    def _stop_live_captions(self, offer_save: bool = True) -> str:
        engine = self._live_caption_engine
        self._live_caption_engine = None
        was_active = self._live_caption_active
        self._live_caption_active = False
        recorded: list[str] | None = None
        if self._caption_recording:
            self._caption_recording = False
            if engine is not None:
                try:
                    recorded = engine.stop_recording()
                except Exception:
                    recorded = []
            else:
                recorded = []
        if engine is not None:
            try:
                engine.stop()
            except Exception:
                pass
        if self._caption_window is not None:
            try:
                self._caption_window.hide_window()
            except Exception:
                pass
        if was_active:
            self._apply_tray_language()
        if recorded is not None and offer_save:
            self._offer_save_captions(recorded)
        return "off"

    def _toggle_live_captions(self, *_args: Any) -> str:
        if self._live_caption_active:
            return self._stop_live_captions()
        return self._start_live_captions()

    # ------------------------------------------------------- caption recording
    def _toggle_caption_recording(self, *_args: Any) -> str:
        if self._caption_recording:
            return self._finish_caption_recording()
        return self._start_caption_recording()

    def _start_caption_recording(self) -> str:
        if not self._live_caption_active:
            out = self._start_live_captions()
            if out.startswith("error"):
                return out
        engine = self._live_caption_engine
        if engine is None:
            return "error"
        engine.start_recording()
        self._caption_recording = True
        self._apply_tray_language()
        logger.info("Live caption recording started")
        return "recording"

    def _finish_caption_recording(self) -> str:
        engine = self._live_caption_engine
        lines: list[str] = []
        if engine is not None:
            try:
                lines = engine.stop_recording()
            except Exception:
                lines = []
        was = self._caption_recording
        self._caption_recording = False
        self._apply_tray_language()
        if was:
            logger.info("Live caption recording stopped (%d lines)", len(lines))
            self._offer_save_captions(lines)
        return "saved"

    def _offer_save_captions(self, lines: list[str]) -> None:
        GLib.idle_add(self._save_caption_dialog, list(lines))

    def _save_caption_dialog(self, lines: list[str]) -> bool:
        try:
            lang = self.cfg.ui_language
            title = tr(lang, "dlg_save_caption")
            accept_label = tr(lang, "btn_save")
            cancel_label = tr(lang, "btn_cancel")
            default_name = "captions_" + time.strftime("%Y%m%d_%H%M%S") + ".txt"
            chooser = Gtk.FileChooserDialog(
                title=title,
                transient_for=self.win,
                action=Gtk.FileChooserAction.SAVE,
            )
            chooser.add_buttons(cancel_label, Gtk.ResponseType.CANCEL, accept_label, Gtk.ResponseType.ACCEPT)
            chooser.set_default_response(Gtk.ResponseType.ACCEPT)
            chooser.set_modal(True)
            try:
                chooser.set_default_size(720, 460)
            except Exception:
                pass
            try:
                chooser.set_position(Gtk.WindowPosition.CENTER)
            except Exception:
                pass
            try:
                chooser.set_do_overwrite_confirmation(True)
            except Exception:
                pass
            try:
                chooser.set_current_name(default_name)
            except Exception:
                pass
            try:
                folder = GLib.get_user_special_dir(GLib.UserDirectory.DIRECTORY_DOCUMENTS)
                if not folder:
                    folder = str(Path.home())
                chooser.set_current_folder(folder)
            except Exception:
                pass
            try:
                flt = Gtk.FileFilter()
                flt.set_name(tr(lang, "filter_text_files"))
                flt.add_pattern("*.txt")
                flt.add_pattern("*.md")
                chooser.add_filter(flt)
            except Exception:
                pass
            resp = chooser.run()
            path = chooser.get_filename() if resp == Gtk.ResponseType.ACCEPT else None
            try:
                chooser.destroy()
            except Exception:
                pass
            if not path:
                logger.info("Caption save cancelled")
                return False
            text = "\n".join(lines)
            if text and not text.endswith("\n"):
                text += "\n"
            Path(path).write_text(text, encoding="utf-8")
            logger.info("Captions saved to %s (%d lines)", path, len(lines))
        except Exception as exc:
            logger.warning("Saving captions failed: %s", exc)
        return False

    def _reload_config(self) -> str:
        old_cfg = self.cfg
        cfg = load_config()
        # GPU plugins are only initialized if GPU was already selected when the app started.
        # Switching a device to GPU now is saved but takes effect after restarting the app.
        locked = False
        for key in ("asr_device", "correction_device", "ocr_device"):
            configured = getattr(cfg, key)
            started = self._startup_devices.get(key, configured)
            if configured == "GPU" and started != "GPU":
                setattr(cfg, key, started)
                locked = True
                logger.info("GPU setting for %s pending app restart", key)
        self._gpu_restart_pending = locked
        self.cfg = cfg
        self._refresh_palette()
        self._setup_tray()
        self._apply_tray_language()
        self.controller.reload_config(cfg)
        if self._caption_window is not None:
            try:
                self._caption_window.apply_config(cfg)
            except Exception:
                pass
        if self._live_caption_active:
            source_changed = (
                cfg.live_caption_source_mode != old_cfg.live_caption_source_mode
                or cfg.live_caption_source_id != old_cfg.live_caption_source_id
                or cfg.live_caption_source_name != old_cfg.live_caption_source_name
            )
            if source_changed:
                self._stop_live_captions(offer_save=False)
                self._start_live_captions()
            elif self._live_caption_engine is not None:
                self._live_caption_engine.reload_config(cfg, old_cfg)
        self._apply_tray_language()
        if cfg.bottom_margin_px != old_cfg.bottom_margin_px:
            gx, gy, gw, gh = self._geo
            if abs(self._anchor_y - (gy + gh - old_cfg.bottom_margin_px - BALL_R)) < 2.5:
                self._anchor_y = self._bottom_y()
        self._anchor_x, self._anchor_y = self._clamp_anchor(self._anchor_x, self._anchor_y)
        if self._visible:
            self._apply_window_position()
            self._last_shape = None
            self._update_input_shape()
            self.area.queue_draw()
        return "ok"

    # ------------------------------------------------------------------ OCR
    def _start_ocr_from_clipboard(self) -> str:
        """OCR hotkey entry: read clipboard image; silently ignore when clipboard has no image."""
        if self.controller.is_busy():
            return "busy"
        try:
            cb = Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD)
        except Exception as exc:
            logger.warning("Clipboard unavailable: %s", exc)
            return "error"
        state = {"done": False}

        def got_image(_clip: Any, pixbuf: Any, _data: Any) -> None:
            if state["done"]:
                return
            state["done"] = True
            if pixbuf is None:
                logger.info("OCR hotkey: clipboard has no image; ignoring")
                return
            try:
                path = cache_root() / f"ime_ocr_clipboard_{os.getpid()}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                ok = pixbuf.savev(str(path), "png", [], [])
                if not ok:
                    raise RuntimeError("GdkPixbuf 保存失败")
                if self.controller.start_ocr(str(path)):
                    self._ocr_temp_path = str(path)
                    logger.info("OCR: clipboard image %dx%d", pixbuf.get_width(), pixbuf.get_height())
                else:
                    try:
                        path.unlink()
                    except Exception:
                        pass
            except Exception as exc:
                logger.warning("OCR clipboard image failed: %s", exc)

        try:
            cb.request_image(got_image, None)
        except Exception as exc:
            logger.warning("Clipboard request_image failed: %s", exc)
            return "error"

        def on_timeout() -> bool:
            if not state["done"]:
                state["done"] = True
                logger.info("OCR hotkey: no image response from clipboard; ignoring")
            return False

        GLib.timeout_add(900, on_timeout)
        return "requested"

    # ---------------------------------------------------------------- D-Bus
    def _register_dbus(self) -> None:
        def on_bus_acquired(conn: Gio.DBusConnection, _name: str) -> None:
            try:
                node = Gio.DBusNodeInfo.new_for_xml(INTROSPECTION_XML)
                conn.register_object(OBJECT_PATH, node.interfaces[0], self._on_dbus_call, None, None)
                self._dbus_conn = conn
                logger.info("D-Bus service registered: %s %s", BUS_NAME, OBJECT_PATH)
            except Exception as exc:
                logger.warning("D-Bus register failed: %s", exc)

        def on_name_acquired(_conn: Gio.DBusConnection, _name: str) -> None:
            self._name_acquired = True
            logger.info("Acquired bus name %s", BUS_NAME)

        def on_name_lost(_conn: Gio.DBusConnection, _name: str) -> None:
            if not self._name_acquired:
                logger.info("Another openDive IME instance already owns %s; exiting", BUS_NAME)
                GLib.idle_add(self.quit)

        self._bus_owner_id = Gio.bus_own_name(
            Gio.BusType.SESSION,
            BUS_NAME,
            Gio.BusNameOwnerFlags.NONE,
            on_bus_acquired,
            on_name_acquired,
            on_name_lost,
        )

    def _on_dbus_call(
        self,
        _conn: Any,
        _sender: str,
        _path: str,
        _iface: str,
        method: str,
        _params: Any,
        invocation: Any,
    ) -> None:
        try:
            if method == "Toggle":
                out = self.controller.toggle()
            elif method == "Start":
                if not self.controller.is_busy():
                    self.controller.start_listening()
                out = self.controller.state
            elif method == "Ocr":
                out = self._start_ocr_from_clipboard()
            elif method == "ToggleLiveCaptions":
                out = self._toggle_live_captions()
            elif method == "ToggleCaptionRecording":
                out = self._toggle_caption_recording()
            elif method == "Stop":
                if self.controller.state == "listening":
                    self.controller.toggle()
                out = self.controller.state
            elif method == "Cancel":
                out = self.controller.cancel_listening()
            elif method == "Status":
                out = self.status_json()
            elif method == "Reload":
                out = self._reload_config()
            elif method == "ShowSettings":
                self._open_settings()
                out = "ok"
            elif method == "ResetPosition":
                self._reset_position()
                out = "ok"
            elif method == "Quit":
                GLib.idle_add(self.quit)
                out = "bye"
            else:
                out = "unknown"
            invocation.return_value(GLib.Variant("(s)", (str(out),)))
        except Exception as exc:
            logger.warning("D-Bus method %s failed: %s", method, exc)
            invocation.return_value(GLib.Variant("(s)", (f"error: {exc}",)))

    def status_json(self) -> str:
        st = self.controller.status()
        if self._live_caption_engine is not None:
            try:
                st["translation"] = self._live_caption_engine.translation_status()
            except Exception:
                pass
        st["config"] = {
            "path": str(config_path()),
            "hotkey": self.cfg.hotkey,
            "ocr_hotkey": self.cfg.ocr_hotkey,
            "live_caption_hotkey": self.cfg.live_caption_hotkey,
            "live_caption_font": self.cfg.live_caption_font,
            "live_caption_font_size": self.cfg.live_caption_font_size,
            "live_caption_bold": self.cfg.live_caption_bold,
            "live_caption_text_color": self.cfg.live_caption_text_color,
            "live_caption_bg_opacity": self.cfg.live_caption_bg_opacity,
            "live_caption_hold_s": self.cfg.live_caption_hold_s,
            "live_caption_fade_s": self.cfg.live_caption_fade_s,
            "live_caption_width_px": self.cfg.live_caption_width_px,
            "live_caption_locked": self.cfg.live_caption_locked,
            "live_caption_translation_color": self.cfg.live_caption_translation_color,
            "speaker_diarization_enabled": self.cfg.speaker_diarization_enabled,
            "speaker_max_speakers": self.cfg.speaker_max_speakers,
            "translation_enabled": self.cfg.translation_enabled,
            "translation_device": self.cfg.translation_device,
            "translation_target_lang": self.cfg.translation_target_lang,
            "live_caption_source_mode": self.cfg.live_caption_source_mode,
            "live_caption_source_id": self.cfg.live_caption_source_id,
            "live_caption_source_name": self.cfg.live_caption_source_name,
            "ocr_model_dir": str(self.cfg.resolved_ocr_model_dir()),
            "model_idle_unload_s": self.cfg.model_idle_unload_s,
            "input_mode": self.cfg.input_mode,
            "inline_auto_switch": self.cfg.inline_auto_switch,
            "accent_color": self.cfg.accent_color,
            "color_scheme": self.cfg.color_scheme,
            "show_tray": self.cfg.show_tray,
            "ui_language": self.cfg.ui_language,
            "tray_icon_style": self.cfg.tray_icon_style,
            "gpu_restart_pending": bool(self._gpu_restart_pending),
            "correction_enabled": self.cfg.correction_enabled,
            "correction_backend": self.cfg.correction_backend,
            "asr_model_dir": str(self.cfg.resolved_asr_model_dir()),
            "correction_model_dir": str(self.cfg.resolved_corrector_model_dir()),
            "anchor_x": round(self._anchor_x, 1),
            "anchor_y": round(self._anchor_y, 1),
        }
        st["live_captions"] = {
            "active": bool(self._live_caption_active),
            "recording": bool(self._caption_recording),
            "source_mode": self.cfg.live_caption_source_mode,
            "source_id": self.cfg.live_caption_source_id,
            "source_name": self.cfg.live_caption_source_name,
            "error": getattr(self._live_caption_engine, "last_error", None) if self._live_caption_engine else None,
        }
        return json.dumps(st, ensure_ascii=False)

    # ------------------------------------------------------------------ boot
    def start(self) -> None:
        # Ensure both GNOME hotkeys point at the installed CLI and autostart is in sync.
        try:
            regs = register_ime_hotkeys(self.cfg.hotkey, self.cfg.ocr_hotkey, self.cfg.live_caption_hotkey)
            for key, reg in regs.items():
                if not reg.get("ok"):
                    logger.warning("%s hotkey registration failed: %s", key, reg)
                else:
                    logger.info("GNOME %s hotkey: %s -> %s", key, reg.get("binding"), reg.get("command"))
        except Exception as exc:
            logger.warning("Hotkey registration error: %s", exc)
        try:
            write_autostart(bool(self.cfg.autostart), ime_command_prefix())
        except Exception:
            pass

        try:
            install_component()
            if self.cfg.input_mode == "inline":
                registered = engine_registered()
                if not registered:
                    logger.info("IBus engine not registered yet; registering in background")
                    threading.Thread(
                        target=lambda: ensure_engine_registered(restart_if_missing=True),
                        name="opendive-ime-ibus-register", daemon=True,
                    ).start()
                logger.info(
                    "Inline IBus mode enabled (auto_switch=%s, engine=%s)",
                    self.cfg.inline_auto_switch,
                    "registered" if registered else "registering",
                )
        except Exception as exc:
            logger.debug("IBus component install check failed: %s", exc)
        self._setup_tray()
        self._register_dbus()
        # No resident window: the capsule stays hidden until voice input / OCR is triggered.
        self._visible = False
        self.win.hide()
        self._apply_window_position()
        self.controller.start_services()
        self._start_assistant_ptt()
        self._start_auto_cleanup()

    def _start_auto_cleanup(self) -> None:
        self._run_cleanup_async()
        GLib.timeout_add_seconds(6 * 3600, self._on_cleanup_timer)

    def _on_cleanup_timer(self) -> bool:
        self._run_cleanup_async()
        return True

    def _run_cleanup_async(self) -> None:
        cfg = self.cfg

        def _job() -> None:
            try:
                from opendive_ime.cleanup import run_auto_cleanup

                run_auto_cleanup(cfg)
            except Exception as exc:
                logger.debug("Auto cleanup failed: %s", exc)

        threading.Thread(target=_job, name="opendive-ime-cleanup", daemon=True).start()

    def quit(self) -> bool:
        if self._quitting:
            return False
        self._quitting = True
        self._quit_requested = True
        if self._ptt_watcher is not None:
            try:
                self._ptt_watcher.stop()
            except Exception:
                pass
            self._ptt_watcher = None
        self._cancel_collapse_timer()
        self._cancel_dot_timers()
        try:
            self._stop_live_captions(offer_save=False)
        except Exception:
            pass
        if self._caption_window is not None:
            try:
                self._caption_window.destroy()
            except Exception:
                pass
            self._caption_window = None
        if self._tray_indicator is not None:
            try:
                self._tray_indicator.set_status(self._tray_api.IndicatorStatus.PASSIVE)
            except Exception:
                pass
            self._tray_indicator = None
        if self._ocr_temp_path:
            try:
                os.unlink(self._ocr_temp_path)
            except Exception:
                pass
            self._ocr_temp_path = None
        if self._bus_owner_id is not None:
            try:
                Gio.bus_unown_name(self._bus_owner_id)
            except Exception:
                pass
            self._bus_owner_id = None
        try:
            self.controller.stop()
        except Exception:
            pass
        try:
            self._inline_client.shutdown()
        except Exception:
            pass
        if self._theme_iface is not None:
            for hid in self._theme_handlers:
                try:
                    self._theme_iface.disconnect(hid)
                except Exception:
                    pass
            self._theme_handlers = []
        try:
            self.win.destroy()
        except Exception:
            pass
        Gtk.main_quit()
        return False

    def _on_delete(self, *_args: Any) -> bool:
        self.quit()
        return True


def setup_logging() -> Path:
    log_path = state_dir() / "ime.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[logging.FileHandler(log_path, encoding="utf-8")],
        force=True,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    return log_path


def main() -> None:
    setup_logging()
    logger.info("Starting openDive Voice IME capsule (pid=%d)", os.getpid())
    try:
        Gtk.init([])
    except Exception as exc:
        logger.error("GTK init failed: %s", exc)
        raise
    app = ImeCapsule()
    app.start()
    if not app._quit_requested:
        try:
            Gtk.main()
        except KeyboardInterrupt:
            app.quit()
    logger.info("openDive Voice IME stopped")


if __name__ == "__main__":
    main()
