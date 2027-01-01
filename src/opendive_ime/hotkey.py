"""GNOME global hotkey registration via org.gnome.settings-daemon custom keybindings.

Works on GNOME Wayland without root or a GNOME Shell extension: the keybinding
runs `opendive-ime toggle`, which calls the running capsule over D-Bus (and
starts it on demand when it is not running yet).
"""

from __future__ import annotations

import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

MEDIA_KEYS_SCHEMA = "org.gnome.settings-daemon.plugins.media-keys"
CUSTOM_KEY_SCHEMA = "org.gnome.settings-daemon.plugins.media-keys.custom-keybinding"
CUSTOM_BASE = "/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/"
BINDING_NAME = "openDive 语音输入"
OCR_BINDING_NAME = "openDive OCR 识别"
LIVE_CAPTION_BINDING_NAME = "openDive 实时字幕"

_MOD_ORDER = ("Control", "Alt", "Shift", "Super")
_MOD_ALIASES = {
    "primary": "Control",
    "ctrl": "Control",
    "control": "Control",
    "alt": "Alt",
    "mod1": "Alt",
    "shift": "Shift",
    "super": "Super",
    "mod4": "Super",
    "meta": "Super",
    "win": "Super",
}
_MOD_TOKEN_RE = re.compile(r"<([^>]+)>")


def normalize_accelerator(accel: str) -> str:
    """Canonicalize a GTK/GNOME accelerator string, e.g. '<Primary><Alt>v' -> '<Control><Alt>v'."""
    s = (accel or "").strip()
    if not s:
        return ""
    mods: set[str] = set()
    rest = s
    while True:
        m = _MOD_TOKEN_RE.match(rest)
        if not m:
            break
        mod = _MOD_ALIASES.get(m.group(1).lower())
        if mod:
            mods.add(mod)
        rest = rest[m.end() :]
    key = rest.strip()
    if not key:
        return ""
    # Normalize single-character keys to lowercase; keep named keys (F12, space, Return...)
    if len(key) == 1:
        key = key.lower()
    parts = [f"<{m}>" for m in _MOD_ORDER if m in mods]
    return "".join(parts) + key


def is_valid_accelerator(accel: str) -> bool:
    """Require at least one modifier (or an F-key) plus a non-modifier key."""
    s = normalize_accelerator(accel)
    if not s:
        return False
    key = _MOD_TOKEN_RE.sub("", s)
    if not key or key.lower() in {
        "control",
        "alt",
        "shift",
        "super",
        "control_l",
        "control_r",
        "alt_l",
        "alt_r",
        "shift_l",
        "shift_r",
        "super_l",
        "super_r",
        "iso_level3_shift",
        "caps_lock",
        "num_lock",
    }:
        return False
    has_mod = any(m in s for m in ("<Control>", "<Alt>", "<Shift>", "<Super>"))
    is_fn = bool(re.fullmatch(r"F([1-9]|1[0-2])", key, re.IGNORECASE))
    return has_mod or is_fn


def pretty_accelerator(accel: str) -> str:
    s = normalize_accelerator(accel)
    if not s:
        return "未设置"
    parts: list[str] = []
    rest = s
    while True:
        m = _MOD_TOKEN_RE.match(rest)
        if not m:
            break
        parts.append({"Control": "Ctrl", "Alt": "Alt", "Shift": "Shift", "Super": "Super"}.get(m.group(1), m.group(1)))
        rest = rest[m.end() :]
    key = rest
    if len(key) == 1:
        key = key.upper()
    parts.append(key)
    return " + ".join(parts)


def ime_command_prefix() -> str:
    """Absolute command used by GNOME keybindings and autostart to invoke this IME."""
    override = os.environ.get("OPENDIVE_IME_BIN")
    if override:
        return shlex.quote(override)
    # Use the venv bin dir as-is (do not resolve the python symlink) so the console script is found.
    exe_dir = Path(sys.executable).parent
    for cand in (exe_dir / "opendive-ime", Path(sys.argv[0]).resolve() if "opendive-ime" in Path(sys.argv[0]).name else None):
        if cand is not None and cand.is_file() and os.access(cand, os.X_OK):
            return shlex.quote(str(cand))
    found = shutil.which("opendive-ime")
    if found:
        return shlex.quote(found)
    return f"{shlex.quote(sys.executable)} -m opendive_ime.cli"


def hotkey_command(action: str = "toggle") -> str:
    return f"{ime_command_prefix()} {action}"


def _gio():
    import gi

    gi.require_version("Gio", "2.0")
    from gi.repository import Gio

    return Gio


def _find_slot(media: Any, custom_infos: list[str], name: str = BINDING_NAME) -> tuple[str, bool]:
    """Return (slot_path, already_registered) for our named binding, allocating a free customN slot."""
    for path in custom_infos:
        try:
            s = _Gio.Settings.new_with_path(CUSTOM_KEY_SCHEMA, path)
            if s.get_string("name") == name:
                return path, True
        except Exception:
            continue
    used = set(custom_infos)
    for i in range(64):
        p = f"{CUSTOM_BASE}custom{i}/"
        if p not in used:
            return p, False
    return f"{CUSTOM_BASE}opendive-ime-{abs(hash(name)) % 10000}/", False


_Gio: Any = None


def register_hotkey(accel: str, command: str | None = None, *, name: str = BINDING_NAME) -> dict[str, Any]:
    """Register/replace our GNOME custom keybinding. Empty accel unregisters it."""
    global _Gio
    try:
        Gio = _gio()
        _Gio = Gio
        media = Gio.Settings.new(MEDIA_KEYS_SCHEMA)
        current = [str(x) for x in media.get_strv("custom-keybindings")]
        slot, exists = _find_slot(media, current, name)
        key = Gio.Settings.new_with_path(CUSTOM_KEY_SCHEMA, slot)
        binding = normalize_accelerator(accel)

        if not binding:
            key.reset("name")
            key.reset("binding")
            key.reset("command")
            if slot in current:
                current.remove(slot)
                media.set_strv("custom-keybindings", current)
            Gio.Settings.sync()
            return {"ok": True, "registered": False, "slot": slot, "binding": "", "command": ""}

        if not is_valid_accelerator(binding):
            return {"ok": False, "registered": False, "slot": slot, "binding": binding, "error": "快捷键需要包含修饰键（或 F1–F12）"}

        cmd = command or hotkey_command()
        key.set_string("name", name)
        key.set_string("command", cmd)
        key.set_string("binding", binding)
        try:
            key.set_boolean("enable-in-lockscreen", False)
        except Exception:
            pass
        if slot not in current:
            current.append(slot)
            media.set_strv("custom-keybindings", current)
        Gio.Settings.sync()
        return {"ok": True, "registered": True, "slot": slot, "binding": binding, "command": cmd}
    except Exception as exc:
        logger.warning("Failed to register GNOME hotkey: %s", exc)
        return {"ok": False, "registered": False, "error": str(exc)}


def current_hotkey(name: str = BINDING_NAME) -> dict[str, Any]:
    """Read back our registered binding from GNOME settings."""
    global _Gio
    try:
        Gio = _gio()
        _Gio = Gio
        media = Gio.Settings.new(MEDIA_KEYS_SCHEMA)
        current = [str(x) for x in media.get_strv("custom-keybindings")]
        slot, exists = _find_slot(media, current, name)
        if not exists:
            return {"registered": False, "binding": "", "command": "", "slot": slot}
        key = Gio.Settings.new_with_path(CUSTOM_KEY_SCHEMA, slot)
        return {
            "registered": True,
            "binding": key.get_string("binding"),
            "command": key.get_string("command"),
            "slot": slot,
            "name": key.get_string("name"),
        }
    except Exception as exc:
        return {"registered": False, "error": str(exc)}


def register_ime_hotkeys(
    voice_accel: str, ocr_accel: str, live_caption_accel: str = ""
) -> dict[str, dict[str, Any]]:
    """Register independent global hotkeys (voice input, clipboard OCR, live captions)."""
    return {
        "voice": register_hotkey(voice_accel, hotkey_command("toggle"), name=BINDING_NAME),
        "ocr": register_hotkey(ocr_accel, hotkey_command("ocr"), name=OCR_BINDING_NAME),
        "live_captions": register_hotkey(
            live_caption_accel, hotkey_command("live-captions"), name=LIVE_CAPTION_BINDING_NAME
        ),
    }


def launch_detached(args: list[str]) -> subprocess.Popen[Any]:
    """Spawn a detached GUI process that survives the CLI/parent exit."""
    log_path = Path.home() / ".local" / "state" / "opendive" / "ime.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logf = open(log_path, "ab", buffering=0)
    env = os.environ.copy()
    env.pop("GDK_BACKEND", None)
    return subprocess.Popen(
        args,
        stdin=subprocess.DEVNULL,
        stdout=logf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        close_fds=True,
        env=env,
    )
