"""Lightweight JSON configuration for openDive Voice IME (no pydantic import at startup)."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
HOME = Path.home()

# Default lightweight, task-specific correction prompt (used only by optional LLM backend).
DEFAULT_CORRECTION_PROMPT = (
    "你是语音输入法纠错器：只修正同音错别字、重复、漏字和标点；"
    "保持原意，不改写不扩写，原文无误则原样输出；只输出结果，不解释。/no_think"
)

DEFAULT_HOTKEY = "<Control><Alt>v"
DEFAULT_OCR_HOTKEY = "<Control><Alt>o"


def config_dir() -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else HOME / ".config"
    return base / "opendive"


def config_path() -> Path:
    env = os.environ.get("OPENDIVE_IME_CONFIG")
    if env:
        return Path(env).expanduser()
    return config_dir() / "ime.json"


def state_dir() -> Path:
    xdg = os.environ.get("XDG_STATE_HOME")
    base = Path(xdg) if xdg else HOME / ".local" / "state"
    return base / "opendive"


def ime_state_path() -> Path:
    return state_dir() / "ime_state.json"


def cache_root() -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else HOME / ".cache"
    return base / "opendive"


def user_models_dir() -> Path:
    """Per-user model directory under ~/.config/opendive/models (XDG_CONFIG_HOME aware)."""
    env = os.environ.get("OPENDIVE_IME_MODELS_DIR")
    if env:
        return Path(env).expanduser()
    return config_dir() / "models"


def _rapidocr_models_dir() -> Path | None:
    try:
        spec = importlib.util.find_spec("rapidocr")
        if spec and spec.origin:
            p = Path(spec.origin).parent / "models"
            if p.is_dir():
                return p
    except Exception:
        pass
    return None


def _first_existing(candidates: list[Path]) -> str:
    for p in candidates:
        try:
            if p.exists():
                return str(p)
        except OSError:
            continue
    return ""


def default_asr_model_dir() -> str:
    env = os.environ.get("OPENDIVE_IME_ASR_MODEL_DIR")
    if env:
        return env
    return _first_existing(
        [
            user_models_dir() / "sensevoice",
            REPO_ROOT / "models" / "sensevoice",
            HOME / "models" / "sensevoice",
        ]
    ) or str(user_models_dir() / "sensevoice")


def default_corrector_model_dir() -> str:
    env = os.environ.get("OPENDIVE_IME_CORRECTOR_MODEL_DIR")
    if env:
        return env
    found = _first_existing(
        [
            user_models_dir() / "corrector-csc",
            REPO_ROOT / "models" / "corrector-csc",
            HOME / "models" / "corrector-csc",
        ]
    )
    return found or str(user_models_dir() / "corrector-csc")


def default_ocr_model_dir() -> str:
    env = os.environ.get("OPENDIVE_IME_OCR_MODEL_DIR")
    if env:
        return env
    rapid = _rapidocr_models_dir()
    cands = [
        user_models_dir() / "ocr-ppocrv6",
        REPO_ROOT / "models" / "ocr-ppocrv6",
        HOME / "models" / "ocr-ppocrv6",
    ]
    if rapid is not None:
        cands.append(rapid)
    return _first_existing(cands) or str(user_models_dir() / "ocr-ppocrv6")


def default_llm_model_path() -> str:
    env = os.environ.get("OPENDIVE_IME_CORRECTOR_GGUF")
    if env:
        return env
    return _first_existing(
        [
            user_models_dir() / "corrector" / "Qwen3-0.6B-Q4_K_M.gguf",
            REPO_ROOT / "models" / "corrector" / "Qwen3-0.6B-Q4_K_M.gguf",
            HOME / "models" / "Qwen3-0.6B-Q4_K_M.gguf",
        ]
    )


def default_llama_server_bin() -> str:
    env = os.environ.get("OPENDIVE_IME_LLAMA_SERVER") or os.environ.get("LLAMA_SERVER_BIN")
    if env and Path(env).exists():
        return env
    cands = [
        REPO_ROOT / "third_party" / "llama.cpp" / "build" / "bin" / "llama-server",
    ]
    hit = _first_existing(cands)
    if hit:
        return hit
    return shutil.which("llama-server") or ""


def default_npu_lib_dir() -> str:
    """System NPU driver is used by default; optional env override for a custom driver dir."""
    env = os.environ.get("OPENDIVE_NPU_LIB_DIR") or os.environ.get("OPENDIVE_IME_NPU_LIB_DIR")
    if env and Path(env).is_dir():
        return env
    return ""


@dataclass
class ImeConfig:
    # --- General ---
    hotkey: str = DEFAULT_HOTKEY
    ocr_hotkey: str = DEFAULT_OCR_HOTKEY
    autostart: bool = False
    model_idle_unload_s: float = 45.0  # 0 = unload models right after each use
    input_mode: str = "inline"  # inline (independent IBus engine) | capsule (no IBus switching)
    inline_auto_switch: bool = True  # True: temporarily switch IBus engine during dictation; False: manual input source
    accent_color: str = "system"  # system | GNOME accent name | #rrggbb
    color_scheme: str = "auto"  # auto | light | dark
    show_tray: bool = True
    ui_language: str = "zh"  # zh | en
    bottom_margin_px: int = 14
    auto_stop_silence_s: float = 1.2
    stream_partial_interval_s: float = 0.75
    vad_min_rms: float = 0.003
    max_record_s: float = 60.0
    idle_no_speech_s: float = 0.0  # 0 = never auto-cancel before speech; wait for manual stop or max_record_s
    collapse_delay_s: float = 1.6
    dot_linger_s: float = 3.0  # 10px dot stays visible this long after collapsing, then fades away
    capsule_width_px: int = 264

    # --- ASR (SenseVoice-Small via OpenVINO) ---
    asr_model_dir: str = field(default_factory=default_asr_model_dir)
    asr_device: str = "NPU"
    asr_language: str = "auto"
    asr_use_itn: bool = True
    asr_fixed_lfr_frames: int = 171
    asr_cache_dir: str = ""  # empty -> shared default cache

    # --- Auto correction ---
    correction_enabled: bool = True
    auto_punctuation: bool = True  # insert commas/periods between clauses automatically
    strip_final_punctuation: bool = True  # never leave punctuation at the very end of the final output
    correction_backend: str = "auto"  # auto | csc | llm | rules
    correction_model_dir: str = field(default_factory=default_corrector_model_dir)
    correction_llm_model: str = field(default_factory=default_llm_model_path)
    correction_llm_server: str = field(default_factory=default_llama_server_bin)
    correction_port: int = 18082
    correction_device: str = "NPU"
    correction_threshold: float = 0.70
    correction_timeout_s: float = 3.0
    correction_dictionary: str = ""
    correction_prompt: str = DEFAULT_CORRECTION_PROMPT

    # --- Input injection ---
    terminal_auto_paste: bool = True
    append_space: bool = False
    press_enter: bool = False
    restore_clipboard: bool = True

    # --- Shared runtime ---
    npu_lib_dir: str = field(default_factory=default_npu_lib_dir)

    # --- OCR (clipboard image -> text, PP-OCRv6 via OpenVINO) ---
    ocr_model_dir: str = field(default_factory=default_ocr_model_dir)
    ocr_device: str = "NPU"
    ocr_min_score: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ImeConfig":
        valid = {f.name for f in fields(cls)}
        defaults = cls()
        kwargs: dict[str, Any] = {}
        for f in fields(cls):
            if f.name not in data:
                continue
            val = data[f.name]
            try:
                if f.type in ("bool", bool):
                    val = bool(val)
                elif f.type in ("int", int):
                    val = int(val)
                elif f.type in ("float", float):
                    val = float(val)
                elif f.type in ("str", str):
                    val = str(val) if val is not None else ""
            except (TypeError, ValueError):
                val = getattr(defaults, f.name)
            kwargs[f.name] = val
        return cls(**kwargs)

    # --- Resolved helpers ---
    def resolved_asr_model_dir(self) -> Path:
        raw = (self.asr_model_dir or "").strip()
        return Path(raw).expanduser() if raw else Path(default_asr_model_dir())

    def resolved_corrector_model_dir(self) -> Path:
        raw = (self.correction_model_dir or "").strip()
        return Path(raw).expanduser() if raw else Path(default_corrector_model_dir())

    def resolved_ocr_model_dir(self) -> Path:
        raw = (self.ocr_model_dir or "").strip()
        return Path(raw).expanduser() if raw else Path(default_ocr_model_dir())

    def ocr_cache_path(self) -> Path:
        dev = self.ocr_device.strip().lower() or "cpu"
        return cache_root() / ("ov_ocr_npu" if dev == "npu" else f"ime_ocr_{dev}")

    def resolved_llm_model(self) -> Path:
        raw = (self.correction_llm_model or "").strip()
        return Path(raw).expanduser() if raw else Path(default_llm_model_path())

    def resolved_llm_server(self) -> str:
        raw = (self.correction_llm_server or "").strip()
        return raw or default_llama_server_bin()

    def asr_cache_path(self) -> Path:
        if self.asr_cache_dir.strip():
            return Path(self.asr_cache_dir).expanduser()
        dev = self.asr_device.strip().lower()
        sub = "ov_sensevoice_npu" if dev == "npu" else f"ov_sensevoice_{dev or 'cpu'}"
        return cache_root() / sub

    def corrector_cache_path(self) -> Path:
        return cache_root() / f"ime_corrector_{self.correction_device.strip().lower() or 'cpu'}"

    def normalize(self) -> "ImeConfig":
        """Return a cleaned copy with clamped ranges."""
        c = ImeConfig.from_dict(self.to_dict())
        c.auto_punctuation = bool(c.auto_punctuation)
        c.strip_final_punctuation = bool(c.strip_final_punctuation)
        c.hotkey = (c.hotkey or "").strip()
        c.ocr_hotkey = (c.ocr_hotkey or "").strip()
        c.model_idle_unload_s = max(0.0, min(3600.0, float(c.model_idle_unload_s)))
        c.ocr_device = (c.ocr_device or "NPU").strip().upper()
        if c.ocr_device not in ("NPU", "GPU", "CPU"):
            c.ocr_device = "NPU"
        c.ocr_min_score = max(0.1, min(0.99, float(c.ocr_min_score)))
        c.asr_device = (c.asr_device or "NPU").strip().upper()
        if c.asr_device not in ("NPU", "GPU", "CPU"):
            c.asr_device = "NPU"
        c.asr_language = (c.asr_language or "auto").strip()
        c.correction_backend = (c.correction_backend or "auto").strip().lower()
        if c.correction_backend not in ("auto", "csc", "llm", "rules"):
            c.correction_backend = "auto"
        c.correction_device = (c.correction_device or "NPU").strip().upper()
        if c.correction_device not in ("NPU", "GPU", "CPU"):
            c.correction_device = "NPU"
        c.bottom_margin_px = max(0, min(200, int(c.bottom_margin_px)))
        c.auto_stop_silence_s = max(0.3, min(4.0, float(c.auto_stop_silence_s)))
        c.stream_partial_interval_s = max(0.35, min(3.0, float(c.stream_partial_interval_s)))
        c.vad_min_rms = max(0.0005, min(0.1, float(c.vad_min_rms)))
        c.correction_port = max(1024, min(65535, int(c.correction_port)))
        c.max_record_s = max(3.0, min(600.0, float(c.max_record_s)))
        c.input_mode = (c.input_mode or "inline").strip().lower()
        if c.input_mode not in ("capsule", "inline"):
            c.input_mode = "inline"
        c.accent_color = (c.accent_color or "system").strip()
        c.color_scheme = (c.color_scheme or "auto").strip().lower()
        if c.color_scheme not in ("auto", "light", "dark"):
            c.color_scheme = "auto"
        c.ui_language = (c.ui_language or "zh").strip().lower()
        if c.ui_language not in ("zh", "en"):
            c.ui_language = "zh"
        c.idle_no_speech_s = max(2.0, min(60.0, float(c.idle_no_speech_s)))
        c.collapse_delay_s = max(0.4, min(10.0, float(c.collapse_delay_s)))
        c.dot_linger_s = max(0.0, min(120.0, float(c.dot_linger_s)))
        c.capsule_width_px = max(180, min(460, int(c.capsule_width_px)))
        c.asr_fixed_lfr_frames = max(8, min(1000, int(c.asr_fixed_lfr_frames)))
        c.correction_threshold = max(0.05, min(0.99, float(c.correction_threshold)))
        c.correction_timeout_s = max(0.3, min(60.0, float(c.correction_timeout_s)))
        return c

    def save(self, path: Path | None = None) -> Path:
        p = path or config_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(p)
        return p


def load_config(path: Path | None = None) -> ImeConfig:
    p = path or config_path()
    if p.is_file():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return ImeConfig.from_dict(data).normalize()
        except Exception:
            pass
    return ImeConfig().normalize()


def load_window_state() -> dict[str, Any]:
    p = ime_state_path()
    if p.is_file():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def save_window_state(**updates: Any) -> None:
    p = ime_state_path()
    data = load_window_state()
    data.update(updates)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(p)
    except Exception:
        pass


def write_autostart(enabled: bool, command: str) -> Path:
    """Create/remove ~/.config/autostart/opendive-ime.desktop."""
    p = config_dir() / "autostart" / "opendive-ime.desktop"
    if enabled:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            "[Desktop Entry]\n"
            "Type=Application\n"
            "Name=openDive 语音输入法\n"
            "Comment=GNOME 语音输入法悬浮球\n"
            f"Exec={command} serve\n"
            "Terminal=false\n"
            "NoDisplay=true\n"
            "X-GNOME-Autostart-enabled=true\n",
            encoding="utf-8",
        )
    else:
        try:
            p.unlink()
        except FileNotFoundError:
            pass
    return p
