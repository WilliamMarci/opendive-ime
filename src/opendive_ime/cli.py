"""CLI entrypoint for openDive Voice IME (`opendive-ime`).

Typical usage:
  opendive-ime serve            # run the floating capsule (ball) in foreground
  opendive-ime toggle           # hotkey target: start/toggle recording (auto-starts capsule)
  opendive-ime settings         # open GTK4/libadwaita settings window
  opendive-ime status           # print daemon status JSON
  opendive-ime quit             # stop the capsule
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from opendive_ime.config import ImeConfig, config_path, load_config, portable_path, state_dir

BUS_NAME = "org.opendive.Ime"
OBJECT_PATH = "/org/opendive/Ime"
IFACE_NAME = "org.opendive.Ime"


def _gio() -> tuple[Any, Any]:
    import gi

    gi.require_version("Gio", "2.0")
    gi.require_version("GLib", "2.0")
    from gi.repository import Gio, GLib

    return Gio, GLib


def _conn() -> Any:
    Gio, _ = _gio()
    return Gio.bus_get_sync(Gio.BusType.SESSION, None)


def _name_has_owner(conn: Any) -> bool:
    Gio, GLib = _gio()
    try:
        res = conn.call_sync(
            "org.freedesktop.DBus",
            "/org/freedesktop/DBus",
            "org.freedesktop.DBus",
            "NameHasOwner",
            GLib.Variant("(s)", (BUS_NAME,)),
            GLib.VariantType.new("(b)"),
            Gio.DBusCallFlags.NONE,
            800,
            None,
        )
        return bool(res.unpack()[0])
    except Exception:
        return False


def _call(method: str, timeout_ms: int = 4000) -> str:
    Gio, _ = _gio()
    conn = _conn()
    res = conn.call_sync(
        BUS_NAME, OBJECT_PATH, IFACE_NAME, method, None, None,
        Gio.DBusCallFlags.NONE, timeout_ms, None,
    )
    return str(res.unpack()[0])


def _spawn_capsule() -> None:
    from opendive_ime.hotkey import launch_detached

    script = Path(sys.executable).parent / "opendive-ime"
    if script.is_file():
        launch_detached([str(script), "serve"])
    else:
        launch_detached([sys.executable, "-m", "opendive_ime.capsule"])


def _ensure_running(wait_s: float = 6.0) -> bool:
    try:
        conn = _conn()
    except Exception as exc:
        print(f"无法连接会话 D-Bus：{exc}", file=sys.stderr)
        return False
    if _name_has_owner(conn):
        return True
    try:
        _spawn_capsule()
    except Exception as exc:
        print(f"启动悬浮窗失败：{exc}", file=sys.stderr)
        return False
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        if _name_has_owner(conn):
            return True
        time.sleep(0.05)
    return False


def _cmd_trigger(method: str) -> int:
    if not _ensure_running():
        print("openDive 语音输入法启动超时，详见 ~/.local/state/opendive/ime.log", file=sys.stderr)
        return 1
    try:
        out = _call(method)
    except Exception as exc:
        print(f"{method} 失败：{exc}", file=sys.stderr)
        return 1
    if sys.stdout.isatty():
        print(out)
    return 0


def _cmd_toggle() -> int:
    return _cmd_trigger("Toggle")


def _cmd_ocr() -> int:
    return _cmd_trigger("Ocr")


def _cmd_live_captions() -> int:
    return _cmd_trigger("ToggleLiveCaptions")


def _cmd_record() -> int:
    return _cmd_trigger("ToggleCaptionRecording")


def _cmd_simple(method: str, ensure: bool = True) -> int:
    if ensure and not _ensure_running():
        print("openDive 语音输入法未运行或启动超时", file=sys.stderr)
        return 1
    try:
        out = _call(method)
    except Exception as exc:
        print(f"{method} 失败：{exc}", file=sys.stderr)
        return 1
    if sys.stdout.isatty():
        print(out)
    return 0


def _cmd_status() -> int:
    try:
        conn = _conn()
    except Exception as exc:
        print(json.dumps({"running": False, "error": str(exc)}, ensure_ascii=False))
        return 1
    if not _name_has_owner(conn):
        print(json.dumps({"running": False, "config": str(config_path())}, ensure_ascii=False))
        return 1
    try:
        out = _call("Status")
        data = json.loads(out)
        data["running"] = True
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"running": False, "error": str(exc)}, ensure_ascii=False))
        return 1


def _cmd_settings() -> int:
    from opendive_ime.hotkey import launch_detached

    # Make sure the tray/capsule daemon is running so the app feels like one product.
    try:
        _ensure_running()
    except Exception:
        pass
    launch_detached([sys.executable, "-m", "opendive_ime.settings"])
    return 0


def _cmd_download_models() -> int:
    from opendive_ime.config import load_config
    from opendive_ime.models_download import download_recommended_models

    def progress(subdir: str, name: str, done: int, total: int) -> None:
        if total > 0:
            pct = int(done * 100 / total)
            print(f"\r{subdir}/{name}: {pct:3d}% ({done // 1048576}/{total // 1048576} MB)", end="", flush=True)
        else:
            print(f"\r{subdir}/{name}: {done // 1048576} MB", end="", flush=True)

    try:
        res = download_recommended_models(progress=progress)
    except Exception as exc:
        print(f"\n模型下载失败：{exc}", file=sys.stderr)
        return 1
    print()
    try:
        cfg = load_config()
        cfg.asr_model_dir = portable_path(res["asr"])
        cfg.correction_model_dir = portable_path(res["corrector"])
        cfg.ocr_model_dir = portable_path(res["ocr"])
        if res.get("speaker"):
            cfg.speaker_model_dir = portable_path(res["speaker"])
        if res.get("translation"):
            cfg.translation_model_dir = portable_path(res["translation"])
        cfg.save()
    except Exception as exc:
        print(f"警告：模型已下载但保存配置失败：{exc}", file=sys.stderr)
    try:
        _call("Reload", timeout_ms=1500)
    except Exception:
        pass
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_serve() -> int:
    # Importing capsule sets GDK_BACKEND=x11 before Gtk is loaded.
    os.environ.pop("GDK_BACKEND", None)
    from opendive_ime import capsule

    capsule.main()
    return 0


def _cmd_cleanup() -> int:
    from opendive_ime.cleanup import run_auto_cleanup

    cfg = load_config()
    res = run_auto_cleanup(cfg)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_doctor() -> int:
    cfg = load_config()
    from opendive_ime.hotkey import (
        LIVE_CAPTION_BINDING_NAME,
        OCR_BINDING_NAME,
        current_hotkey,
        hotkey_command,
        ime_command_prefix,
    )
    from opendive_ime.models_download import model_status, recommended_status

    info: dict[str, Any] = {
        "config_path": str(config_path()),
        "config": cfg.to_dict(),
        "model_status": model_status(cfg),
        "resolved": {
            "asr_model_dir": str(cfg.resolved_asr_model_dir()),
            "asr_model_exists": (cfg.resolved_asr_model_dir() / "model.int8.onnx").is_file()
            or (cfg.resolved_asr_model_dir() / "model.onnx").is_file(),
            "corrector_model_dir": str(cfg.resolved_corrector_model_dir()),
            "corrector_model_exists": any(
                (cfg.resolved_corrector_model_dir() / n).is_file()
                for n in ("model.xml", "model.onnx", "model_int8.onnx")
            ),
            "corrector_vocab_exists": (cfg.resolved_corrector_model_dir() / "vocab.txt").is_file(),
            "ocr_model_dir": str(cfg.resolved_ocr_model_dir()),
            "ocr_det_exists": (cfg.resolved_ocr_model_dir() / "PP-OCRv6_det_small.onnx").is_file(),
            "ocr_rec_exists": (cfg.resolved_ocr_model_dir() / "PP-OCRv6_rec_small.onnx").is_file(),
            "llm_model": str(cfg.resolved_llm_model()),
            "llm_model_exists": cfg.resolved_llm_model().is_file(),
            "llm_server": cfg.resolved_llm_server(),
            "npu_lib_dir": cfg.npu_lib_dir,
        },
        "hotkey_command": hotkey_command("toggle"),
        "ocr_hotkey_command": hotkey_command("ocr"),
        "live_caption_hotkey_command": hotkey_command("live-captions"),
        "ime_command_prefix": ime_command_prefix(),
        "gnome_hotkey": current_hotkey(),
        "gnome_ocr_hotkey": current_hotkey(OCR_BINDING_NAME),
        "gnome_live_caption_hotkey": current_hotkey(LIVE_CAPTION_BINDING_NAME),
        "live_captions": {
            "hotkey": cfg.live_caption_hotkey,
            "font": cfg.live_caption_font,
            "font_size": cfg.live_caption_font_size,
            "source_mode": cfg.live_caption_source_mode,
            "source_id": cfg.live_caption_source_id,
            "source_name": cfg.live_caption_source_name,
        },
        "input_mode": cfg.input_mode,
        "inline_auto_switch": cfg.inline_auto_switch,
        "ui_language": cfg.ui_language,
        "show_tray": cfg.show_tray,
        "recommended_models": recommended_status(),
        "accent": {"accent_color": cfg.accent_color, "color_scheme": cfg.color_scheme},
        "ibus": {
            "engine": "opendive-voice",
            "component_registered": __import__("opendive_ime.ibus_inline", fromlist=["engine_registered"]).engine_registered(),
        },
        "state_dir": str(state_dir()),
    }
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


def _cmd_ibus_install(restart: bool = True) -> int:
    from opendive_ime.ibus_inline import (
        component_path,
        engine_registered,
        ensure_engine_registered,
        ensure_gnome_input_source,
        install_component,
    )

    install_component(force=True)
    added = ensure_gnome_input_source(True)
    ok = ensure_engine_registered(restart_if_missing=restart)
    print(json.dumps({
        "component": str(component_path()),
        "input_source_added": added,
        "engine_registered": ok,
        "engine_available": engine_registered(),
    }, ensure_ascii=False, indent=2))
    return 0 if ok else 1


def _cmd_hotkey(accel: str | None, *, ocr: bool = False, caption: bool = False) -> int:
    from opendive_ime.hotkey import (
        BINDING_NAME, LIVE_CAPTION_BINDING_NAME, OCR_BINDING_NAME, current_hotkey,
        hotkey_command, pretty_accelerator, register_hotkey,
    )

    if caption:
        name = LIVE_CAPTION_BINDING_NAME
        action = "live-captions"
    else:
        name = OCR_BINDING_NAME if ocr else BINDING_NAME
        action = "ocr" if ocr else "toggle"
    if accel is None or accel == "show":
        print(json.dumps(current_hotkey(name), ensure_ascii=False, indent=2))
        return 0
    if accel in ("unset", "clear", "none", ""):
        res = register_hotkey("", name=name)
    else:
        res = register_hotkey(accel, hotkey_command(action), name=name)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if res.get("ok") and res.get("binding"):
        print(f"已绑定全局热键：{pretty_accelerator(res['binding'])}")
    return 0 if res.get("ok") else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="opendive-ime", description="openDive 语音输入法（GNOME 悬浮胶囊 + NPU 语音识别 + 自动改正）")
    sub = p.add_subparsers(dest="command")
    for name, help_text in [
        ("serve", "前台运行悬浮胶囊"),
        ("toggle", "开始/结束听写（全局热键调用；未运行时自动启动）"),
        ("ocr", "识别剪贴板图片并把文字复制到剪贴板"),
        ("live-captions", "打开/关闭实时字幕悬浮窗（全局热键调用）"),
        ("record", "开始/结束录制实时字幕（结束时弹出保存对话框）"),
        ("start", "开始听写"),
        ("stop", "结束听写并输入"),
        ("cancel", "取消当前录音"),
        ("status", "查看运行状态 JSON"),
        ("reload", "重新加载配置"),
        ("settings", "打开设置窗口"),
        ("quit", "退出悬浮窗"),
        ("doctor", "检查模型路径与热键配置"),
        ("cleanup", "自动清理临时文件、过期编译缓存、日志和未启用功能的模型"),
        ("ibus-install", "安装/注册独立 IBus 引擎组件（内联模式）"),
        ("download-models", "从 Hugging Face 下载推荐模型到用户模型目录"),
    ]:
        sub.add_parser(name, help=help_text)
    hk = sub.add_parser("hotkey", help="查看或设置 GNOME 全局热键")
    hk.add_argument("accel", nargs="?", default=None, help="GTK 快捷键字符串，或 unset / show")
    hk.add_argument("--ocr", action="store_true", help="设置/查看 OCR 热键而不是语音热键")
    hk.add_argument("--caption", action="store_true", help="设置/查看实时字幕热键")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cmd = args.command or "serve"
    if cmd == "serve":
        return _cmd_serve()
    if cmd == "toggle":
        return _cmd_toggle()
    if cmd == "ocr":
        return _cmd_ocr()
    if cmd == "live-captions":
        return _cmd_live_captions()
    if cmd == "record":
        return _cmd_record()
    if cmd == "start":
        return _cmd_simple("Start")
    if cmd == "stop":
        return _cmd_simple("Stop", ensure=False)
    if cmd == "cancel":
        return _cmd_simple("Cancel", ensure=False)
    if cmd == "status":
        return _cmd_status()
    if cmd == "reload":
        return _cmd_simple("Reload")
    if cmd == "settings":
        return _cmd_settings()
    if cmd == "quit":
        return _cmd_simple("Quit", ensure=False)
    if cmd == "doctor":
        return _cmd_doctor()
    if cmd == "cleanup":
        return _cmd_cleanup()
    if cmd == "ibus-install":
        return _cmd_ibus_install(True)
    if cmd == "download-models":
        return _cmd_download_models()
    if cmd == "hotkey":
        return _cmd_hotkey(
            args.accel,
            ocr=bool(getattr(args, "ocr", False)),
            caption=bool(getattr(args, "caption", False)),
        )
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
