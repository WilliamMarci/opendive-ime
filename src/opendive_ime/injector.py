"""Minimal text injection into the focused GNOME Wayland app via uinput paste."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)

TERMINAL_APP_HINTS = (
    "terminal",
    "gnome-terminal",
    "kgx",
    "ptyxis",
    "kitty",
    "alacritty",
    "wezterm",
    "foot",
    "tilix",
    "terminator",
    "konsole",
    "xterm",
    "urxvt",
    "tabby",
    "warp",
    "ghostty",
    "rio",
    "blackbox",
)

_ATSPI_LOCK = threading.RLock()


def detect_focused_app() -> str:
    """Return the active application name via AT-SPI2 (fast, best-effort; '' on failure)."""
    try:
        with _ATSPI_LOCK:
            import gi

            gi.require_version("Atspi", "2.0")
            from gi.repository import Atspi

            desk = Atspi.get_desktop(0)
            active_names: list[str] = []
            for i in range(desk.get_child_count()):
                try:
                    app = desk.get_child_at_index(i)
                    if app is None:
                        continue
                    nm = (app.get_name() or "").strip()
                    if not nm or nm in ("gnome-shell", "gjs"):
                        continue
                    app_states = app.get_state_set()
                    if app_states and app_states.contains(Atspi.StateType.ACTIVE):
                        active_names.append(nm)
                        continue
                    for j in range(app.get_child_count()):
                        w = app.get_child_at_index(j)
                        if w is None:
                            continue
                        st = w.get_state_set()
                        if st and st.contains(Atspi.StateType.ACTIVE):
                            active_names.append(nm)
                            break
                except Exception:
                    continue
            if not active_names:
                return ""
            # Prefer a terminal if any active candidate is one (handles sticky XWayland states).
            for nm in active_names:
                if is_terminal_app(nm):
                    return nm
            return active_names[0]
    except Exception as exc:
        logger.debug("AT-SPI focused app detection failed: %s", exc)
        return ""


def is_terminal_app(app_name: str) -> bool:
    low = (app_name or "").lower()
    return any(h in low for h in TERMINAL_APP_HINTS)


class UInputInjector:
    """Tiny single-device uinput keyboard used to send Ctrl+V / Ctrl+Shift+V."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ui: Any = None
        self._last_error: str | None = None

    @property
    def is_open(self) -> bool:
        return self._ui is not None

    def _ensure_open(self) -> Any:
        if self._ui is not None:
            return self._ui
        from evdev import UInput, ecodes

        keys = [
            ecodes.KEY_LEFTCTRL,
            ecodes.KEY_LEFTSHIFT,
            ecodes.KEY_LEFTALT,
            ecodes.KEY_V,
            ecodes.KEY_ENTER,
            ecodes.KEY_SPACE,
        ]
        self._ui = UInput({ecodes.EV_KEY: keys}, name="openDive Voice Keyboard")
        time.sleep(0.12)
        self._last_error = None
        return self._ui

    def close(self) -> None:
        with self._lock:
            if self._ui is not None:
                try:
                    self._ui.close()
                except Exception:
                    pass
                self._ui = None

    def _hold_keys(self, codes: list[int], hold_s: float = 0.024) -> None:
        from evdev import ecodes

        ui = self._ensure_open()
        for c in codes:
            ui.write(ecodes.EV_KEY, c, 1)
            ui.syn()
            time.sleep(0.008)
        time.sleep(hold_s)
        for c in reversed(codes):
            ui.write(ecodes.EV_KEY, c, 0)
            ui.syn()
            time.sleep(0.008)

    def paste(self, *, terminal: bool = False, append_space: bool = False, press_enter: bool = False) -> dict[str, Any]:
        """Send paste shortcut; clipboard must already contain the text."""
        from evdev import ecodes

        with self._lock:
            try:
                combo = [ecodes.KEY_LEFTCTRL, ecodes.KEY_LEFTSHIFT, ecodes.KEY_V] if terminal else [ecodes.KEY_LEFTCTRL, ecodes.KEY_V]
                self._hold_keys(combo)
                if append_space:
                    time.sleep(0.02)
                    self._hold_keys([ecodes.KEY_SPACE], hold_s=0.018)
                if press_enter:
                    time.sleep(0.03)
                    self._hold_keys([ecodes.KEY_ENTER], hold_s=0.022)
                return {"ok": True, "terminal": terminal, "method": "uinput_paste"}
            except Exception as exc:
                self._last_error = str(exc)
                logger.warning("uinput paste failed: %s", exc)
                return {"ok": False, "error": str(exc)}

    def finish_keys(self, *, append_space: bool = False, press_enter: bool = False) -> dict[str, Any]:
        """Send optional trailing space / Enter once at the end of a dictation session."""
        if not append_space and not press_enter:
            return {"ok": True}
        from evdev import ecodes

        with self._lock:
            try:
                if append_space:
                    self._hold_keys([ecodes.KEY_SPACE], hold_s=0.018)
                if press_enter:
                    time.sleep(0.03)
                    self._hold_keys([ecodes.KEY_ENTER], hold_s=0.022)
                return {"ok": True}
            except Exception as exc:
                return {"ok": False, "error": str(exc)}

    def status(self) -> dict[str, Any]:
        return {"open": self.is_open, "last_error": self._last_error}
