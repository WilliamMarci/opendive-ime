"""Capsule-side helper for the independent openDive IBus engine (inline mode)."""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import gi

gi.require_version("Gio", "2.0")
gi.require_version("GLib", "2.0")
from gi.repository import Gio, GLib  # noqa: E402

from opendive_ime.config import ImeConfig

logger = logging.getLogger(__name__)

ENGINE_NAME = "opendive-voice"
COMPONENT_NAME = "org.opendive.IBus"
SERVICE_NAME = "org.opendive.ImeEngine"
OBJECT_PATH = "/org/opendive/ImeEngine"
IFACE = "org.opendive.ImeEngine"
COMPONENT_FILENAME = "opendive-voice.xml"
IBUS_SYSTEMD_UNIT = "org.freedesktop.IBus.session.GNOME.service"
SYSTEM_COMPONENT_DIR = "/usr/share/ibus/component"


def component_path() -> Path:
    data_home = os.environ.get("XDG_DATA_HOME")
    base = Path(data_home) if data_home else Path.home() / ".local" / "share"
    return base / "ibus" / "component" / COMPONENT_FILENAME


def component_xml(python_exec: str | None = None, project_root: Path | None = None) -> str:
    py = python_exec or sys.executable
    exec_line = f"{py} -m opendive_ime.ibus_engine --ibus"
    return f"""<?xml version="1.0" encoding="utf-8"?>
<component>
  <name>{COMPONENT_NAME}</name>
  <description>openDive Voice IME (independent IBus engine)</description>
  <exec>{escape(exec_line)}</exec>
  <version>0.1.0</version>
  <author>openDive</author>
  <license>MIT</license>
  <homepage>https://github.com/WilliamMarci/opendive-ime</homepage>
  <textdomain>opendive</textdomain>
  <engines>
    <engine>
      <name>{ENGINE_NAME}</name>
      <language>zh</language>
      <license>MIT</license>
      <author>openDive</author>
      <icon>audio-input-microphone-symbolic</icon>
      <layout>default</layout>
      <longname>openDive 语音</longname>
      <description>openDive 语音输入</description>
      <rank>1</rank>
      <symbol>🎙</symbol>
    </engine>
  </engines>
</component>
"""


def install_component(force: bool = False) -> bool:
    """Write the IBus component XML; returns True when the file was created/changed."""
    p = component_path()
    content = component_xml()
    try:
        if not force and p.is_file() and p.read_text(encoding="utf-8") == content:
            return False
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        logger.info("Installed IBus component: %s", p)
        return True
    except Exception as exc:
        logger.warning("Failed to install IBus component: %s", exc)
        return False


def component_search_path() -> str:
    """IBUS_COMPONENT_PATH: user component dir first, then the system dir (and any existing override)."""
    parts: list[str] = []
    for p in (str(component_path().parent), SYSTEM_COMPONENT_DIR, os.environ.get("IBUS_COMPONENT_PATH", "")):
        for item in p.split(":"):
            item = item.strip()
            if item and item not in parts:
                parts.append(item)
    return ":".join(parts)


def _ibus_env() -> dict[str, str]:
    env = os.environ.copy()
    env["IBUS_COMPONENT_PATH"] = component_search_path()
    return env


def install_systemd_dropin() -> bool:
    """Persist IBUS_COMPONENT_PATH for the GNOME systemd IBus daemon (user-level, no root)."""
    dropin_dir = Path.home() / ".config" / "systemd" / "user" / f"{IBUS_SYSTEMD_UNIT}.d"
    dropin = dropin_dir / "opendive.conf"
    content = (
        "[Service]\n"
        f'Environment="IBUS_COMPONENT_PATH={component_search_path()}"\n'
    )
    changed = False
    try:
        if not dropin.is_file() or dropin.read_text(encoding="utf-8") != content:
            dropin_dir.mkdir(parents=True, exist_ok=True)
            dropin.write_text(content, encoding="utf-8")
            changed = True
            logger.info("Installed systemd drop-in: %s", dropin)
        if changed:
            subprocess.run(
                ["systemctl", "--user", "daemon-reload"],
                capture_output=True, text=True, timeout=6.0, check=False,
            )
    except Exception as exc:
        logger.warning("Failed to install IBus systemd drop-in: %s", exc)
    return changed


def _run_ibus(args: list[str], timeout: float = 3.0) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            ["ibus", *args], capture_output=True, text=True, timeout=timeout, check=False,
            env=_ibus_env(),
        )
    except Exception as exc:
        logger.debug("ibus %s failed: %s", args, exc)
        return None


def engine_registered() -> bool:
    res = _run_ibus(["list-engine"], timeout=4.0)
    if res is None:
        return False
    out = (res.stdout or "") + "\n" + (res.stderr or "")
    return bool(re.search(r"^\s*" + re.escape(ENGINE_NAME) + r"\s+-", out, re.MULTILINE))


def restart_ibus(timeout: float = 8.0) -> bool:
    """Restart ibus-daemon so it re-reads the component directory (Rime reconnects automatically)."""
    try:
        subprocess.run(["ibus", "restart"], capture_output=True, text=True, timeout=timeout, check=False)
    except Exception as exc:
        logger.warning("ibus restart failed: %s", exc)
        return False
    deadline = time.monotonic() + 4.0
    while time.monotonic() < deadline:
        res = _run_ibus(["engine"], timeout=1.5)
        if res is not None and (res.stdout or "").strip():
            return True
        time.sleep(0.15)
    return False


def ensure_engine_registered(restart_if_missing: bool = False) -> bool:
    install_component()
    install_systemd_dropin()
    if engine_registered():
        return True
    # Refresh the user registry cache (with the user component path in IBUS_COMPONENT_PATH).
    _run_ibus(["write-cache"], timeout=4.0)
    if engine_registered():
        return True
    if restart_if_missing:
        if restart_ibus() and engine_registered():
            return True
    return False


def ensure_gnome_input_source(add: bool = True) -> bool:
    """Add ('ibus','opendive-voice') to GNOME input sources (manual inline mode convenience)."""
    try:
        gi.require_version("Gio", "2.0")
        from gi.repository import Gio

        s = Gio.Settings.new("org.gnome.desktop.input-sources")
        variant = s.get_value("sources")
        pairs = [tuple(x) for x in variant.unpack()]
        target = ("ibus", ENGINE_NAME)
        if target in pairs:
            return False
        if not add:
            return False
        pairs.append(target)
        s.set_value("sources", GLib.Variant("a(ss)", pairs))
        Gio.Settings.sync()
        logger.info("Added GNOME input source %s", target)
        return True
    except Exception as exc:
        logger.debug("ensure_gnome_input_source failed: %s", exc)
        return False


def _query_engine() -> str:
    res = _run_ibus(["engine"], timeout=1.5)
    if res is None:
        return ""
    return (res.stdout or "").strip()


def _set_engine(name: str) -> bool:
    # Note: `ibus engine NAME` returns exit code 1 even on success on some IBus builds,
    # so verify the switch by querying the current engine instead.
    res = _run_ibus(["engine", name], timeout=2.5)
    if res is None:
        return False
    for _ in range(16):
        if _query_engine() == name:
            return True
        time.sleep(0.06)
    logger.warning("ibus engine %s did not take effect: %s", name, (res.stderr or "").strip())
    return False


def _session_conn() -> Any:
    return Gio.bus_get_sync(Gio.BusType.SESSION, None)


def _engine_call(method: str, params: Any | None, expect: str, timeout: int = 500) -> Any | None:
    try:
        conn = _session_conn()
        res = conn.call_sync(
            SERVICE_NAME,
            OBJECT_PATH,
            IFACE,
            method,
            params,
            GLib.VariantType.new(expect),
            Gio.DBusCallFlags.NONE,
            timeout,
            None,
        )
        vals = res.unpack()
        return vals[0] if vals else None
    except Exception as exc:
        logger.debug("ImeEngine.%s call failed: %s", method, exc)
        return None


class InlineIbusClient:
    """Thread-safe capsule-side controller for the independent IBus engine session."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._gen = 0
        self._ready = False
        self._failed = False
        self._error: str | None = None
        self._ready_evt = threading.Event()
        self._switched = False
        self._previous_engine: str | None = None
        self._auto = False
        self._thread: threading.Thread | None = None

    @property
    def failed(self) -> bool:
        with self._lock:
            return self._failed

    @property
    def error(self) -> str | None:
        with self._lock:
            return self._error

    @property
    def ready(self) -> bool:
        with self._lock:
            return self._ready and not self._failed

    def begin(self, cfg: ImeConfig) -> bool:
        with self._lock:
            self._gen += 1
            gen = self._gen
            self._ready = False
            self._failed = False
            self._error = None
            self._ready_evt.clear()
            self._switched = False
            self._previous_engine = None
            self._auto = bool(cfg.inline_auto_switch)
        t = threading.Thread(
            target=self._begin_worker, args=(gen, self._auto),
            name="opendive-ime-inline-begin", daemon=True,
        )
        self._thread = t
        t.start()
        return True

    def _begin_worker(self, gen: int, auto: bool) -> None:
        try:
            install_component()
            cur = _query_engine()
            if auto:
                if cur != ENGINE_NAME:
                    with self._lock:
                        if gen == self._gen:
                            self._previous_engine = cur or None
                    if not _set_engine(ENGINE_NAME):
                        raise RuntimeError(f"无法切换到 IBus 引擎 {ENGINE_NAME}")
                    with self._lock:
                        if gen == self._gen:
                            self._switched = True
            else:
                if cur != ENGINE_NAME:
                    raise RuntimeError(f"当前输入法为 {cur or '未知'}，请切换到 openDive 语音输入源")
            if not self._wait_focused(gen, 2.2 if auto else 1.0):
                raise RuntimeError("IBus 未获得输入焦点（应用可能不支持 IBus）")
            with self._lock:
                if gen != self._gen:
                    return
                self._ready = True
                self._ready_evt.set()
        except Exception as exc:
            self._fail(gen, str(exc))

    def _wait_focused(self, gen: int, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                if gen != self._gen:
                    return False
            raw = _engine_call("Status", None, "(s)", timeout=300)
            if raw:
                try:
                    data = json.loads(str(raw))
                except Exception:
                    data = {}
                if data.get("focused"):
                    return True
            time.sleep(0.07)
        return False

    def _fail(self, gen: int, msg: str) -> None:
        prev: str | None = None
        restore = False
        with self._lock:
            if gen != self._gen:
                return
            self._failed = True
            self._error = msg
            self._ready = False
            self._ready_evt.set()
            if self._switched and self._previous_engine:
                restore = True
                prev = self._previous_engine
            self._switched = False
            self._previous_engine = None
        if self._error:
            logger.info("Inline IBus unavailable: %s", msg)
        if restore and prev:
            threading.Thread(target=self._restore_engine, args=(prev,), daemon=True).start()

    def wait_ready(self, timeout: float = 0.8) -> bool:
        with self._lock:
            if self._failed:
                return False
            if self._ready:
                return True
            evt = self._ready_evt
        evt.wait(timeout)
        with self._lock:
            return self._ready and not self._failed

    def preedit(self, text: str) -> bool:
        with self._lock:
            if not self._ready or self._failed:
                return False
        ok = _engine_call("UpdatePreedit", GLib.Variant("(s)", (text,)), "(b)", timeout=350)
        return bool(ok)

    def commit(self, text: str) -> bool:
        if not self.wait_ready(0.8):
            return False
        with self._lock:
            gen = self._gen
        ok = _engine_call("Commit", GLib.Variant("(s)", (text,)), "(b)", timeout=700)
        if not ok:
            self._fail(gen, "IBus 提交失败")
            return False
        return True

    @staticmethod
    def _restore_engine(previous: str) -> None:
        try:
            if _query_engine() == ENGINE_NAME:
                _set_engine(previous)
                logger.info("Restored IBus engine to %s", previous)
        except Exception as exc:
            logger.debug("restore engine failed: %s", exc)

    def end(self) -> None:
        prev: str | None = None
        restore = False
        with self._lock:
            self._gen += 1
            self._ready = False
            self._failed = False
            self._error = None
            self._ready_evt.clear()
            if self._switched and self._previous_engine:
                restore = True
                prev = self._previous_engine
            self._switched = False
            self._previous_engine = None
        try:
            _engine_call("End", None, "(b)", timeout=250)
        except Exception:
            pass
        if restore and prev:
            threading.Thread(target=self._restore_engine, args=(prev,), daemon=True).start()

    def shutdown(self) -> None:
        self.end()
