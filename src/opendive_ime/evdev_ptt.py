"""Direct readable-evdev watcher for physical Assistant key (evdev 583 / KEY_ASSISTANT).

On laptops like RedmiBook where `Redmibook WMI keys` (/dev/input/event*) is
user-readable via udev ACL, evdev keycode 583 exceeds XKB's 247 limit and is
dropped by Mutter/XKB unless remapped. Reading the WMI evdev node directly gives
zero-latency, zero-CPU-idle detection of KEY_ASSISTANT (583), supporting both:
  - Hold-to-Talk (if hardware emits separate press and release >= 130ms apart)
  - Tap-to-Toggle (if WMI firmware emits instant press+release tap < 130ms)
"""

from __future__ import annotations

import asyncio
import glob
import logging
import os
import select
import threading
import time
from typing import Any, Callable

import evdev
from evdev import ecodes

logger = logging.getLogger(__name__)

KEY_ASSISTANT_CODE = 583


def find_assistant_evdev_path(keycode: int = KEY_ASSISTANT_CODE) -> tuple[str, str] | None:
    """Locate the first user-readable /dev/input/event* exposing `keycode` (583)."""
    for path in sorted(glob.glob("/dev/input/event*")):
        if not os.access(path, os.R_OK):
            continue
        try:
            dev = evdev.InputDevice(path)
            try:
                keys = dev.capabilities().get(ecodes.EV_KEY, [])
                if keycode in keys:
                    return path, dev.name
            finally:
                dev.close()
        except OSError:
            continue
    return None


class EvdevAssistantPttWatcher:
    """Background select()-driven listener for physical KEY_ASSISTANT (evdev 583)."""

    def __init__(
        self,
        *,
        keycode: int = KEY_ASSISTANT_CODE,
        tap_threshold_s: float = 0.13,
        debounce_s: float = 0.35,
    ) -> None:
        self._keycode = int(keycode)
        self._tap_threshold_s = float(tap_threshold_s)
        self._debounce_s = float(debounce_s)

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._device_path: str | None = None
        self._device_name: str | None = None
        self._callback: Callable[[bool, str], Any] | None = None
        self._asyncio_loop: asyncio.AbstractEventLoop | None = None

        # Tap-vs-hold state machine
        self._key_down = False
        self._started_on_down = False
        self._down_at = 0.0
        self._tap_listening = False
        self._last_press_at = 0.0

    def bind(
        self,
        callback: Callable[[bool, str], Any],
        asyncio_loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        self._callback = callback
        self._asyncio_loop = asyncio_loop

    def start(self) -> bool:
        if self._thread is not None and self._thread.is_alive():
            return True
        found = find_assistant_evdev_path(self._keycode)
        if not found:
            logger.info("No readable /dev/input/event* found for evdev %d", self._keycode)
            return False
        self._device_path, self._device_name = found
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run, name="opendive-evdev-ptt", daemon=True
        )
        self._thread.start()
        logger.info(
            "Started direct evdev PTT watcher on %s (%s, keycode=%d)",
            self._device_path,
            self._device_name,
            self._keycode,
        )
        return True

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None

    def _emit(self, pressed: bool, trigger: str) -> None:
        cb = self._callback
        if cb is None:
            return
        try:
            if self._asyncio_loop is not None and self._asyncio_loop.is_running():
                def _invoke() -> None:
                    res = cb(pressed, trigger)
                    if asyncio.iscoroutine(res):
                        asyncio.create_task(res)

                self._asyncio_loop.call_soon_threadsafe(_invoke)
            else:
                cb(pressed, trigger)
        except Exception as exc:
            logger.warning("evdev PTT callback failed: %s", exc)

    def handle_key_value(self, value: int, now: float | None = None) -> tuple[bool, str] | None:
        """Pure state-machine transition for EV_KEY value (1=down, 0=up, 2=repeat)."""
        t = time.monotonic() if now is None else now
        if value == 2:  # Ignore key repeat
            return None
        if value == 1:
            if t - self._last_press_at < self._debounce_s:
                return None
            self._last_press_at = t
            self._key_down = True
            self._down_at = t
            if self._tap_listening:
                # Second tap stops tap-toggle recording
                self._tap_listening = False
                self._started_on_down = False
                return (False, "evdev_583_tap")
            self._started_on_down = True
            return (True, "evdev_583")
        if value == 0:
            if not self._key_down:
                return None
            self._key_down = False
            if not self._started_on_down:
                # Release belonging to the 2nd stop-tap: ignore
                return None
            self._started_on_down = False
            held = t - self._down_at
            if held < self._tap_threshold_s:
                # WMI firmware emitted instant press+release: stay listening until 2nd tap
                self._tap_listening = True
                return None
            # True hold-and-release PTT
            self._tap_listening = False
            return (False, "evdev_583")
        return None

    def _run(self) -> None:
        assert self._device_path is not None
        dev: evdev.InputDevice | None = None
        try:
            dev = evdev.InputDevice(self._device_path)
            while not self._stop_event.is_set():
                r, _, _ = select.select([dev.fd], [], [], 0.25)
                if not r:
                    continue
                for ev in dev.read():
                    if ev.type == ecodes.EV_KEY and ev.code == self._keycode:
                        action = self.handle_key_value(ev.value)
                        if action is not None:
                            self._emit(action[0], action[1])
        except Exception as exc:
            logger.warning("evdev PTT watcher stopped (%s): %s", self._device_path, exc)
        finally:
            if dev is not None:
                try:
                    dev.close()
                except Exception:
                    pass

    def status(self) -> dict[str, Any]:
        return {
            "active": self._thread is not None and self._thread.is_alive(),
            "keycode": self._keycode,
            "device_path": self._device_path,
            "device_name": self._device_name,
            "tap_listening": self._tap_listening,
        }
