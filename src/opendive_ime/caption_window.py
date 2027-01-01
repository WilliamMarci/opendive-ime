"""Semi-transparent always-on-top live caption overlay (GTK3/XWayland, draggable).

Reading model (Minecraft chat style): fixed camera/viewport height (no window resizing
while captions update), bottom-aligned rows, left aligned. New rows appear at the bottom
and push older rows upward; each old row keeps its background strip unchanged while only
its text fades out over `live_caption_fade_s`, then the row disappears.
"""

from __future__ import annotations

import os
import time
from typing import Any

os.environ.setdefault("GDK_BACKEND", "x11")

import cairo
import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
gi.require_version("Pango", "1.0")
gi.require_version("PangoCairo", "1.0")
from gi.repository import Gdk, GLib, Gtk, Pango, PangoCairo  # noqa: E402

from opendive_ime.config import load_window_state, save_window_state  # noqa: E402
from opendive_ime.fonts import ensure_bundled_fonts  # noqa: E402
from opendive_ime.theme import parse_hex_color, rgb_to_hex  # noqa: E402
from opendive_ime.translations import speaker_label  # noqa: E402

_LINE_SPACING_PX = 2
_SPEAKER_COLORS = (
    (1.0, 0.72, 0.30),
    (0.45, 0.82, 0.55),
    (0.45, 0.70, 0.95),
    (0.95, 0.50, 0.50),
    (0.78, 0.55, 0.90),
    (0.35, 0.85, 0.85),
    (0.95, 0.85, 0.40),
    (0.65, 0.75, 0.45),
)


class LiveCaptionWindow:
    """Minimal draggable subtitle box; all configuration lives in the settings window."""

    def __init__(self, cfg: Any) -> None:
        ensure_bundled_fonts()
        self.cfg = cfg
        self._entries: list[dict[str, Any]] = []
        self._seen_keys: set[int] = set()
        self._visible = False
        self._geo = (0, 0, 1920, 1080)
        self._press_root: tuple[float, float] | None = None
        self._drag_origin: tuple[int, int] | None = None
        self._dragging = False
        self._x = 0
        self._y = 0
        self._last_change = time.monotonic()
        self._fade_timer_id: int | None = None
        self._refresh_geo()
        self._width = self._calc_width()
        self._height = self._viewport_height()
        self._build_window()
        self._recalc_window_size(keep_bottom=False)
        self._init_position()

    # ---------------------------------------------------------------- window
    def _build_window(self) -> None:
        self.win = Gtk.Window(type=Gtk.WindowType.TOPLEVEL)
        self.win.set_decorated(False)
        self.win.set_resizable(False)
        self.win.set_default_size(self._width, self._height)
        self.win.set_size_request(self._width, self._height)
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
        self.area.set_size_request(self._width, self._height)
        self.area.set_can_focus(False)
        self.area.add_events(
            Gdk.EventMask.BUTTON_PRESS_MASK
            | Gdk.EventMask.BUTTON_RELEASE_MASK
            | Gdk.EventMask.POINTER_MOTION_MASK
        )
        self.win.add_events(
            Gdk.EventMask.BUTTON_PRESS_MASK
            | Gdk.EventMask.BUTTON_RELEASE_MASK
            | Gdk.EventMask.POINTER_MOTION_MASK
        )
        self.area.connect("draw", self._on_draw)
        self.win.connect("button-press-event", self._on_button_press)
        self.win.connect("button-release-event", self._on_button_release)
        self.win.connect("motion-notify-event", self._on_motion)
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

    def _pad(self) -> int:
        size = max(10, int(self.cfg.live_caption_font_size))
        return max(8, int(round(size * 0.55)))

    def _calc_width(self) -> int:
        try:
            want = int(getattr(self.cfg, "live_caption_width_px", 760))
        except Exception:
            want = 760
        max_w = max(240, int(self._geo[2]) - 20)
        return int(max(240, min(max_w, want)))

    def _locked(self) -> bool:
        return bool(getattr(self.cfg, "live_caption_locked", False))

    def _font_desc(self) -> Pango.FontDescription:
        desc = Pango.FontDescription()
        desc.set_family(self.cfg.live_caption_font or "Unifont")
        desc.set_absolute_size(float(self.cfg.live_caption_font_size) * Pango.SCALE)
        if bool(getattr(self.cfg, "live_caption_bold", False)):
            desc.set_weight(Pango.Weight.BOLD)
        return desc

    def _line_height(self) -> int:
        size = max(10, int(self.cfg.live_caption_font_size))
        try:
            if hasattr(self, "area"):
                layout = Pango.Layout.new(self.area.get_pango_context())
                layout.set_font_description(self._font_desc())
                layout.set_text("国Ag", -1)
                _w, h = layout.get_pixel_size()
                if h > 0:
                    return int(h)
        except Exception:
            pass
        return int(round(size * 1.35))

    def _viewport_height(self) -> int:
        line_h = self._line_height() + _LINE_SPACING_PX
        max_h = int(self._geo[3] * 0.35)
        rows = max(4, min(12, max(1, max_h // max(1, line_h))))
        return int(rows * line_h + 2)

    def _hold_s(self) -> float:
        try:
            return max(0.0, float(getattr(self.cfg, "live_caption_hold_s", 6.0)))
        except Exception:
            return 6.0

    def _fade_s(self) -> float:
        try:
            return max(0.2, float(getattr(self.cfg, "live_caption_fade_s", 2.5)))
        except Exception:
            return 2.5

    def _clamp_position(self, x: float, y: float, height: int | None = None) -> tuple[int, int]:
        gx, gy, gw, gh = self._geo
        h = self._height if height is None else height
        nx = max(gx, min(gx + gw - self._width, x))
        ny = max(gy, min(gy + gh - h, y))
        if gx + gw < gx + self._width:
            nx = gx
        if gy + gh < gy + h:
            ny = gy
        return int(round(nx)), int(round(ny))

    def _init_position(self) -> None:
        st = load_window_state()
        gx, gy, gw, gh = self._geo
        default_x = gx + (gw - self._width) / 2.0
        default_bottom = gy + gh
        x = float(st.get("caption_x", default_x))
        if "caption_bottom_y" in st:
            y = float(st.get("caption_bottom_y", default_bottom)) - self._height
        else:
            y = float(st.get("caption_y", default_bottom - self._height))
        if x < gx - self._width or x > gx + gw or y < gy - self._height or y > gy + gh:
            x, y = default_x, default_bottom - self._height
        self._x, self._y = self._clamp_position(x, y)
        self.win.move(self._x, self._y)

    # ------------------------------------------------------------- layout / fade
    def _inner_width(self) -> int:
        return max(60, int(self._width - 2 * self._pad()))

    def _inner_height(self) -> int:
        return max(1, int(self._height - 2))

    def _speaker_label(self, speaker: int) -> str:
        if not speaker:
            return ""
        lang = str(getattr(self.cfg, "ui_language", "zh"))
        return speaker_label(lang, speaker)

    def _speaker_color_hex(self, speaker: int) -> str:
        rgb = _SPEAKER_COLORS[(max(1, speaker) - 1) % len(_SPEAKER_COLORS)]
        return rgb_to_hex(rgb)

    def _orig_markup(self, text: str, speaker: int) -> str:
        escaped = GLib.markup_escape_text(text or "")
        if not speaker:
            return escaped
        label = GLib.markup_escape_text(self._speaker_label(speaker))
        color = self._speaker_color_hex(speaker)
        weight = "bold" if bool(getattr(self.cfg, "speaker_label_bold", True)) else "normal"
        size = int(getattr(self.cfg, "speaker_label_font_size", 0) or 0)
        size_attr = ""
        if size > 0:
            size_attr = f' font_size="{int(round(size * 0.75 * Pango.SCALE))}"'
        return f'<span foreground="{color}" weight="{weight}"{size_attr}>{label}:</span> {escaped}'

    def _make_text_layout(self, context_or_cr: Any, markup: str, *, is_markup: bool = False) -> Any:
        try:
            layout = Pango.Layout.new(context_or_cr)
        except Exception:
            layout = PangoCairo.create_layout(context_or_cr)
        layout.set_font_description(self._font_desc())
        layout.set_spacing(_LINE_SPACING_PX * Pango.SCALE)
        layout.set_width(self._inner_width() * Pango.SCALE)
        layout.set_wrap(Pango.WrapMode.WORD_CHAR)
        if is_markup:
            layout.set_markup(markup, -1)
        else:
            layout.set_text(markup, -1)
        return layout

    def _measure_entry(self, text: str, speaker: int, translation: str) -> tuple[int, int, int]:
        """Return (original_height, translation_height, total_row_height)."""
        try:
            ctx = self.area.get_pango_context()
            markup = self._orig_markup(text, speaker)
            l1 = self._make_text_layout(ctx, markup, is_markup=True)
            _w, h1 = l1.get_pixel_size()
            h1 = max(self._line_height(), int(h1))
            h2 = 0
            if translation.strip():
                l2 = self._make_text_layout(ctx, translation, is_markup=False)
                _w2, h2 = l2.get_pixel_size()
                h2 = max(self._line_height(), int(h2))
            total = h1 + ((2 + h2) if h2 else 0) + 2
            return h1, h2, total
        except Exception:
            fallback = self._line_height()
            total = fallback + (2 + fallback if translation.strip() else 0) + 2
            return fallback, (fallback if translation.strip() else 0), total

    def _normalize_entries(self, lines: Any) -> list[tuple[int, str, int, str]]:
        raw: list[Any] = list(lines or [])
        entries: list[tuple[int, str, int, str]] = []
        for idx, item in enumerate(raw):
            if isinstance(item, (tuple, list)) and len(item) >= 4 and isinstance(item[0], int):
                key, text = int(item[0]), str(item[1] or "")
                speaker = int(item[2] or 0)
                translation = str(item[3] or "")
            elif isinstance(item, (tuple, list)) and len(item) == 3 and isinstance(item[0], int):
                key, text = int(item[0]), str(item[1] or "")
                speaker = int(item[2] or 0)
                translation = ""
            elif isinstance(item, (tuple, list)) and len(item) == 2 and isinstance(item[0], int):
                key, text = int(item[0]), str(item[1] or "")
                speaker, translation = 0, ""
            else:
                key, text = -(idx + 1), str(item or "")
                speaker, translation = 0, ""
            text = " ".join(text.split())
            translation = " ".join(translation.split())
            if text:
                entries.append((key, text, speaker, translation))
        return entries

    def update_lines(self, lines: Any) -> None:
        try:
            incoming = self._normalize_entries(lines)
            if not incoming:
                if self._entries or self._seen_keys:
                    self._entries = []
                    self._seen_keys.clear()
                    self._stop_fade_timer()
                    self._recalc_layout()
                    self.area.queue_draw()
                return
            now = time.monotonic()
            self._last_change = now
            existing = {int(e["key"]): e for e in self._entries}
            new_entries: list[dict[str, Any]] = []
            for key, text, speaker, translation in incoming:
                old = existing.get(key)
                if old is not None:
                    old["text"] = text
                    old["speaker"] = speaker
                    old["translation"] = translation
                    new_entries.append(old)
                elif key in self._seen_keys:
                    # Already faded out earlier: snapshots still contain it, do not revive.
                    continue
                else:
                    self._seen_keys.add(key)
                    new_entries.append({
                        "key": key,
                        "text": text,
                        "speaker": speaker,
                        "translation": translation,
                        "h": 0,
                        "orig_h": 0,
                        "trans_h": 0,
                        "fade_start": None,
                    })
            if not new_entries:
                return
            # Any line that is no longer the newest line (has a line below it) starts fading.
            for e in new_entries[:-1]:
                if e.get("fade_start") is None:
                    e["fade_start"] = now
            # The newest line stays fully opaque until another line appears or it goes idle.
            new_entries[-1]["fade_start"] = None
            self._entries = new_entries
            self._recalc_layout()
            self._update_fade_timer()
            self.area.queue_draw()
        except Exception:
            pass

    def _latest_idle_s(self) -> float:
        return max(1.5, min(3.0, self._hold_s() * 0.5))

    def _on_fade_tick(self) -> bool:
        self._fade_timer_id = None
        try:
            now = time.monotonic()
            hold_s = self._hold_s()
            fade_s = self._fade_s()
            changed = False
            kept: list[dict[str, Any]] = []
            for e in self._entries:
                fs = e.get("fade_start")
                if fs is not None and (now - float(fs)) >= (hold_s + fade_s):
                    changed = True
                    continue
                kept.append(e)
            # The newest line also disappears eventually: after a short idle it fades
            # directly over fade_s (skip the extra hold phase).
            if kept and kept[-1].get("fade_start") is None:
                if (now - self._last_change) >= self._latest_idle_s():
                    kept[-1]["fade_start"] = now - hold_s
                    changed = True
            if changed:
                self._entries = kept
                self._recalc_layout()
            self.area.queue_draw()
            if self._entries:
                self._fade_timer_id = GLib.timeout_add(50, self._on_fade_tick)
            return False
        except Exception:
            return False

    def _update_fade_timer(self) -> None:
        need = bool(self._entries)
        if need and self._fade_timer_id is None and self._visible:
            self._fade_timer_id = GLib.timeout_add(50, self._on_fade_tick)
        elif not need and self._fade_timer_id is not None:
            self._stop_fade_timer()

    def _stop_fade_timer(self) -> None:
        if self._fade_timer_id is not None:
            try:
                GLib.source_remove(self._fade_timer_id)
            except Exception:
                pass
            self._fade_timer_id = None

    def _recalc_layout(self) -> None:
        now = time.monotonic()
        hold_s = self._hold_s()
        fade_s = self._fade_s()
        kept: list[dict[str, Any]] = []
        for e in self._entries:
            fs = e.get("fade_start")
            if fs is not None and (now - float(fs)) >= (hold_s + fade_s):
                continue
            h1, h2, total = self._measure_entry(
                str(e.get("text") or ""),
                int(e.get("speaker") or 0),
                str(e.get("translation") or ""),
            )
            e["orig_h"] = h1
            e["trans_h"] = h2
            e["h"] = total
            kept.append(e)
        max_content = self._inner_height()
        while len(kept) > 1 and sum(int(e["h"]) for e in kept) > max_content:
            kept.pop(0)
        self._entries = kept
        self._update_input_shape()

    def _row_positions(self) -> list[tuple[dict[str, Any], int, int]]:
        total = sum(int(e.get("h") or 0) for e in self._entries)
        # Rows flush with the bottom edge of the window (no bottom padding gap).
        y = self._height - total
        out: list[tuple[dict[str, Any], int, int]] = []
        for e in self._entries:
            h = int(e.get("h") or 0)
            out.append((e, y, h))
            y += h
        return out

    def _bottom_handle_rect(self) -> tuple[int, int, int, int]:
        # Thin full-width line matching the subtitle width (1px high).
        return 0, int(self._height - 1), int(self._width), 1

    def _update_input_shape(self) -> None:
        if not self._visible:
            return
        try:
            if self._locked():
                # Locked: fully click-through (mouse events go to windows below).
                self.win.input_shape_combine_region(cairo.Region())
                return
            region = cairo.Region()
            for _e, y, h in self._row_positions():
                rect = cairo.RectangleInt(0, int(y), int(self._width), int(h))
                region = region.union(cairo.Region(rect))
            # A slightly taller invisible hit area at the bottom edge keeps the window draggable.
            region = region.union(cairo.Region(cairo.RectangleInt(0, int(self._height - 6), int(self._width), 6)))
            self.win.input_shape_combine_region(region)
        except Exception:
            pass

    def _recalc_window_size(self, keep_bottom: bool = True) -> None:
        new_w = self._calc_width()
        new_h = self._viewport_height()
        if new_w == self._width and new_h == self._height:
            return
        old_bottom = self._y + self._height
        old_cx = self._x + self._width / 2.0
        width_changed = new_w != self._width
        self._width = int(new_w)
        self._height = int(new_h)
        self.win.set_size_request(self._width, self._height)
        self.area.set_size_request(self._width, self._height)
        self.win.resize(self._width, self._height)
        nx = (old_cx - self._width / 2.0) if width_changed else self._x
        if keep_bottom and self._visible:
            self._x, self._y = self._clamp_position(nx, old_bottom - self._height, self._height)
        else:
            self._x, self._y = self._clamp_position(nx, self._y, self._height)
        self.win.move(self._x, self._y)
        self._recalc_layout()

    # ------------------------------------------------------------------ draw
    def _on_draw(self, _widget: Any, cr: Any) -> bool:
        cr.set_operator(cairo.OPERATOR_SOURCE)
        cr.set_source_rgba(0, 0, 0, 0)
        cr.paint()
        cr.set_operator(cairo.OPERATOR_OVER)
        if not self._visible:
            return False
        w, h = float(self._width), float(self._height)
        bg_alpha = max(0.0, min(1.0, int(self.cfg.live_caption_bg_opacity) / 100.0))
        rgb = parse_hex_color(self.cfg.live_caption_text_color) or (1.0, 1.0, 1.0)
        trgb = parse_hex_color(getattr(self.cfg, "live_caption_translation_color", "#8ecdf7")) or (0.56, 0.80, 0.97)
        pad = float(self._pad())
        inner_w = max(60, int(w - 2 * pad))
        now = time.monotonic()
        hold_s = self._hold_s()
        fade_s = self._fade_s()
        rows = self._row_positions()
        cr.save()
        cr.rectangle(0, 0, w, h)
        cr.clip()
        for e, y, row_h in rows:
            text = str(e.get("text") or "")
            if not text:
                continue
            fs = e.get("fade_start")
            if fs is None:
                a = 1.0
            else:
                elapsed = now - float(fs)
                if elapsed <= hold_s:
                    a = 1.0
                else:
                    a = max(0.0, min(1.0, 1.0 - (elapsed - hold_s) / fade_s))
            # Each row has its own contiguous rectangular background strip (no border).
            # Background stays unchanged; only the text alpha fades over time.
            cr.rectangle(0, y, w, row_h)
            cr.set_source_rgba(0.04, 0.04, 0.05, bg_alpha)
            cr.fill()
            if a <= 0.003:
                continue
            speaker = int(e.get("speaker") or 0)
            translation = str(e.get("translation") or "")
            markup = self._orig_markup(text, speaker)
            layout = PangoCairo.create_layout(cr)
            layout.set_font_description(self._font_desc())
            layout.set_spacing(_LINE_SPACING_PX * Pango.SCALE)
            layout.set_width(inner_w * Pango.SCALE)
            layout.set_wrap(Pango.WrapMode.WORD_CHAR)
            layout.set_alignment(Pango.Alignment.LEFT)
            layout.set_markup(markup, -1)
            cr.set_source_rgba(rgb[0], rgb[1], rgb[2], 0.98 * a)
            cr.move_to(pad, y + 1.0)
            PangoCairo.show_layout(cr, layout)
            if translation.strip():
                layout_t = PangoCairo.create_layout(cr)
                layout_t.set_font_description(self._font_desc())
                layout_t.set_spacing(_LINE_SPACING_PX * Pango.SCALE)
                layout_t.set_width(inner_w * Pango.SCALE)
                layout_t.set_wrap(Pango.WrapMode.WORD_CHAR)
                layout_t.set_alignment(Pango.Alignment.LEFT)
                layout_t.set_text(translation, -1)
                cr.set_source_rgba(trgb[0], trgb[1], trgb[2], 0.98 * a)
                cr.move_to(pad, y + 1.0 + int(e.get("orig_h") or 0) + 2.0)
                PangoCairo.show_layout(cr, layout_t)
        cr.restore()
        # Short bottom handle: keeps the subtitle window visible/draggable even when empty.
        hx, hy, hw, hh = self._bottom_handle_rect()
        cr.rectangle(hx, hy, hw, hh)
        cr.set_source_rgba(1.0, 1.0, 1.0, 0.55)
        cr.fill()
        return False

    # -------------------------------------------------------------- controls
    def apply_config(self, cfg: Any) -> None:
        self.cfg = cfg
        self._recalc_window_size(keep_bottom=True)
        self._recalc_layout()
        self._update_fade_timer()
        self.area.queue_draw()

    def show_window(self) -> None:
        self._refresh_geo()
        self._x, self._y = self._clamp_position(self._x, self._y)
        self.win.move(self._x, self._y)
        self._visible = True
        self.win.show_all()
        try:
            self.win.set_keep_above(True)
        except Exception:
            pass
        self._update_input_shape()
        self._update_fade_timer()
        self.area.queue_draw()

    def hide_window(self) -> None:
        self._visible = False
        self._stop_fade_timer()
        try:
            self.win.hide()
        except Exception:
            pass

    def destroy(self) -> None:
        self._stop_fade_timer()
        try:
            self.win.destroy()
        except Exception:
            pass

    def _on_button_press(self, _widget: Any, event: Any) -> bool:
        if self._locked() or event.button != 1:
            return False
        self._press_root = (float(event.x_root), float(event.y_root))
        pos = self.win.get_position()
        self._drag_origin = (int(pos[0]), int(pos[1]))
        self._dragging = False
        return True

    def _on_motion(self, _widget: Any, event: Any) -> bool:
        if self._press_root is None or self._drag_origin is None:
            return False
        dx = float(event.x_root) - self._press_root[0]
        dy = float(event.y_root) - self._press_root[1]
        if not self._dragging:
            if abs(dx) < 3.0 and abs(dy) < 3.0:
                return True
            self._dragging = True
        nx, ny = self._clamp_position(self._drag_origin[0] + dx, self._drag_origin[1] + dy)
        self._x, self._y = nx, ny
        self.win.move(nx, ny)
        return True

    def _on_button_release(self, _widget: Any, event: Any) -> bool:
        if event.button != 1 or self._press_root is None:
            return False
        was_drag = self._dragging
        self._press_root = None
        self._drag_origin = None
        self._dragging = False
        if was_drag:
            gx, gy, gw, gh = self._geo
            # Magnetic snap to the very bottom edge when dropped near it.
            if (gy + gh) - (self._y + self._height) <= 36:
                self._y = gy + gh - self._height
                self._x, self._y = self._clamp_position(self._x, self._y)
                self.win.move(self._x, self._y)
            save_window_state(
                caption_x=self._x,
                caption_y=self._y,
                caption_bottom_y=self._y + self._height,
            )
            return True
        return True
