"""Independent openDive IBus engine (`opendive-voice`).

Runs as a lightweight engine process spawned by ibus-daemon. It is passive for
normal typing (all keys pass through untouched) and exposes a small session-bus
control interface `org.opendive.ImeEngine` that the capsule uses to update
inline preedit text and commit corrected phrases at the cursor.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import gi

gi.require_version("IBus", "1.0")
gi.require_version("Gio", "2.0")
gi.require_version("GLib", "2.0")
from gi.repository import Gio, GLib, IBus  # noqa: E402

ENGINE_NAME = "opendive-voice"
COMPONENT_NAME = "org.opendive.IBus"
SERVICE_NAME = "org.opendive.ImeEngine"
OBJECT_PATH = "/org/opendive/ImeEngine"
IFACE = "org.opendive.ImeEngine"

CONTROL_XML = f"""
<node>
  <interface name="{IFACE}">
    <method name="Status"><arg type="s" direction="out"/></method>
    <method name="UpdatePreedit"><arg type="s" direction="in"/><arg type="b" direction="out"/></method>
    <method name="Commit"><arg type="s" direction="in"/><arg type="b" direction="out"/></method>
    <method name="Clear"><arg type="b" direction="out"/></method>
    <method name="End"><arg type="b" direction="out"/></method>
  </interface>
</node>
"""

logger = logging.getLogger("opendive_ime.ibus_engine")


class _Runtime:
    def __init__(self) -> None:
        self.engines: list[Any] = []
        self.focused: Any = None
        self.preedit = ""

    def target(self) -> Any:
        if self.focused is not None:
            try:
                if self.focused.has_focus():
                    return self.focused
            except Exception:
                return self.focused
        for eng in reversed(self.engines):
            try:
                if eng.has_focus():
                    return eng
            except Exception:
                continue
        return None


RUNTIME = _Runtime()


class OpenDiveEngine(IBus.EngineSimple):
    """Passive engine: only used as an input context target for voice preedit/commit."""

    def __init__(self, bus: IBus.Bus, object_path: str) -> None:
        super().__init__(connection=bus.get_connection(), object_path=object_path)
        self._object_path = object_path
        RUNTIME.engines.append(self)
        try:
            self._bus = bus
        except Exception:
            pass

    def do_focus_in(self) -> None:  # ibus < 1.5.27
        self.do_focus_in_id("", "")

    def do_focus_in_id(self, object_path: str, client: str) -> None:
        RUNTIME.focused = self
        logger.info("focus-in path=%s client=%s", object_path, client)

    def do_focus_out(self) -> None:
        self.do_focus_out_id("")

    def do_focus_out_id(self, object_path: str) -> None:
        if RUNTIME.focused is self:
            RUNTIME.focused = None
        try:
            self.hide_preedit_text()
        except Exception:
            pass
        logger.info("focus-out path=%s", object_path)

    def do_reset(self, *_args: Any, **_kwargs: Any) -> None:
        try:
            self.hide_preedit_text()
        except Exception:
            pass

    def do_process_key_event(self, keyval: int, keycode: int, state: int) -> bool:
        # Never consume normal typing; voice is driven by the capsule over D-Bus.
        return False


class OpenDiveFactory(IBus.Factory):
    def __init__(self, bus: IBus.Bus) -> None:
        super().__init__(connection=bus.get_connection(), object_path=IBus.PATH_FACTORY)
        self.bus = bus
        self.engine_id = 0

    def do_create_engine(self, engine_name: str) -> Any:
        if engine_name != ENGINE_NAME:
            return None
        path = f"/org/opendive/IBus/Engine/{self.engine_id}"
        self.engine_id += 1
        logger.info("create engine %s at %s", engine_name, path)
        return OpenDiveEngine(self.bus, path)


def _dbus_status() -> str:
    return json.dumps(
        {
            "engine": ENGINE_NAME,
            "focused": RUNTIME.target() is not None,
            "preedit": RUNTIME.preedit,
            "pid": os.getpid(),
        },
        ensure_ascii=False,
    )


def _update_preedit(text: str) -> bool:
    eng = RUNTIME.target()
    if eng is None:
        return False
    try:
        ibus_text = IBus.Text.new_from_string(text)
        eng.update_preedit_text(ibus_text, len(text), True)
        RUNTIME.preedit = text
        return True
    except Exception as exc:
        logger.warning("update_preedit_text failed: %s", exc)
        return False


def _commit(text: str) -> bool:
    eng = RUNTIME.target()
    if eng is None:
        return False
    try:
        try:
            eng.hide_preedit_text()
        except Exception:
            pass
        eng.commit_text(IBus.Text.new_from_string(text))
        RUNTIME.preedit = ""
        return True
    except Exception as exc:
        logger.warning("commit_text failed: %s", exc)
        return False


def _clear() -> bool:
    eng = RUNTIME.target()
    RUNTIME.preedit = ""
    if eng is None:
        return False
    try:
        eng.hide_preedit_text()
        return True
    except Exception as exc:
        logger.debug("hide_preedit_text failed: %s", exc)
        return False


def _on_control_call(
    _conn: Any, _sender: str, _path: str, _iface: str, method: str, params: Any, invocation: Any
) -> None:
    try:
        if method == "Status":
            invocation.return_value(GLib.Variant("(s)", (_dbus_status(),)))
        elif method == "UpdatePreedit":
            (text,) = params.unpack()
            invocation.return_value(GLib.Variant("(b)", (_update_preedit(str(text)),)))
        elif method == "Commit":
            (text,) = params.unpack()
            invocation.return_value(GLib.Variant("(b)", (_commit(str(text)),)))
        elif method == "Clear":
            invocation.return_value(GLib.Variant("(b)", (_clear(),)))
        elif method == "End":
            invocation.return_value(GLib.Variant("(b)", (_clear(),)))
        else:
            invocation.return_value(GLib.Variant("(b)", (False,)))
    except Exception as exc:
        logger.warning("control method %s failed: %s", method, exc)
        invocation.return_value(GLib.Variant("(b)", (False,)))


def _start_control_service() -> None:
    def on_bus_acquired(conn: Gio.DBusConnection, _name: str) -> None:
        try:
            node = Gio.DBusNodeInfo.new_for_xml(CONTROL_XML)
            conn.register_object(OBJECT_PATH, node.interfaces[0], _on_control_call, None, None)
            logger.info("engine control service acquired on session bus")
        except Exception as exc:
            logger.warning("engine control service registration failed: %s", exc)

    def on_name_lost(_conn: Any, _name: str) -> None:
        logger.info("engine control bus name lost")

    Gio.bus_own_name(
        Gio.BusType.SESSION,
        SERVICE_NAME,
        Gio.BusNameOwnerFlags.REPLACE,
        on_bus_acquired,
        None,
        on_name_lost,
    )


def setup_logging() -> None:
    state_home = Path(os.environ.get("XDG_STATE_HOME") or (Path.home() / ".local" / "state"))
    log_path = state_home / "opendive" / "ime-ibus.log"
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


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    args = argv if argv is not None else sys.argv[1:]
    exec_by_ibus = "--ibus" in args
    logger.info("starting openDive IBus engine (exec_by_ibus=%s pid=%d)", exec_by_ibus, os.getpid())
    IBus.init()
    bus = IBus.Bus()
    if not bus.is_connected():
        logger.warning("IBus bus is not connected")
    loop = GLib.MainLoop()
    try:
        bus.connect("disconnected", lambda *_a: loop.quit())
    except Exception:
        pass
    factory = OpenDiveFactory(bus)
    try:
        bus.request_name(COMPONENT_NAME, 0)
    except Exception as exc:
        logger.warning("request_name(%s) failed: %s", COMPONENT_NAME, exc)
    _start_control_service()
    try:
        loop.run()
    except KeyboardInterrupt:
        pass
    logger.info("openDive IBus engine exiting")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
