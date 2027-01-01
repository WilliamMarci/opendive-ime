"""Automatic cleanup of temporary files, stale compile caches, logs and unused models."""

from __future__ import annotations

import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any

from opendive_ime.config import ImeConfig, cache_root, state_dir, user_models_dir

logger = logging.getLogger(__name__)

_LOG_NAMES = ("ime.log", "ime-worker.log", "ime-translator.log", "ime-ibus.log", "ime-settings.log")
_LOG_TRIM_THRESHOLD = 5 * 1024 * 1024
_LOG_TRIM_KEEP = 2 * 1024 * 1024


def _path_size(p: Path) -> int:
    try:
        if p.is_file() or p.is_symlink():
            return p.stat().st_size
        total = 0
        for root, dirs, files in os.walk(p):
            for f in files:
                try:
                    total += (Path(root) / f).stat().st_size
                except OSError:
                    pass
        return total
    except OSError:
        return 0


def _remove(p: Path) -> int:
    size = _path_size(p)
    try:
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p, ignore_errors=True)
        else:
            p.unlink(missing_ok=True)
    except Exception:
        return 0
    return size


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except Exception:
        return False


def _trim_log(path: Path) -> bool:
    try:
        size = path.stat().st_size
        if size <= _LOG_TRIM_THRESHOLD:
            return False
        with open(path, "rb") as f:
            f.seek(max(0, size - _LOG_TRIM_KEEP))
            tail = f.read()
        # Start from a clean line boundary if possible.
        nl = tail.find(b"\n")
        if nl >= 0 and nl + 1 < len(tail):
            tail = tail[nl + 1 :]
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(b"[log trimmed automatically]\n" + tail)
        tmp.replace(path)
        return True
    except Exception:
        return False


def run_auto_cleanup(cfg: ImeConfig, *, now: float | None = None) -> dict[str, Any]:
    """Safe automatic cleanup; returns removed item paths and reclaimed bytes."""
    ts = time.time() if now is None else float(now)
    cache = cache_root()
    models_dir = user_models_dir()
    state = state_dir()
    removed: list[str] = []
    freed = 0
    trimmed_logs: list[str] = []

    # 1) Clipboard OCR temp images: stale > 1 hour, or any from dead PID at startup.
    if cache.is_dir():
        for p in cache.glob("ime_ocr_clipboard_*.png"):
            try:
                age = ts - p.stat().st_mtime
                dead_pid = False
                parts = p.stem.split("_")
                if parts and parts[-1].isdigit():
                    dead_pid = not _pid_alive(int(parts[-1]))
                if age > 3600 or dead_pid:
                    freed += _remove(p)
                    removed.append(str(p))
            except Exception:
                pass

    # 2) Stale partial downloads (> 7 days).
    if models_dir.is_dir():
        for p in models_dir.rglob("*.part"):
            try:
                if ts - p.stat().st_mtime > 7 * 86400:
                    freed += _remove(p)
                    removed.append(str(p))
            except Exception:
                pass

    # 3) Trim oversized logs.
    if state.is_dir():
        for name in _LOG_NAMES:
            p = state / name
            if p.is_file() and _trim_log(p):
                trimmed_logs.append(str(p))

    # 4) Remove stale OpenVINO compile caches for non-active devices/models.
    active_compile = {
        cfg.asr_cache_path().name,
        cfg.corrector_cache_path().name,
        cfg.ocr_cache_path().name,
    }
    translation_cache_dir = f"ime_translation_{cfg.translation_device.lower()}"
    if cache.is_dir():
        for d in list(cache.iterdir()):
            try:
                if not d.is_dir():
                    continue
                name = d.name
                if name.startswith("ime_translation_"):
                    if not cfg.translation_enabled or name != translation_cache_dir:
                        freed += _remove(d)
                        removed.append(str(d))
                    continue
                if name.startswith(("ov_sensevoice_", "ime_corrector_", "ime_ocr_", "ov_ocr_")):
                    if name not in active_compile:
                        freed += _remove(d)
                        removed.append(str(d))
            except Exception:
                pass

    # 5) Remove obsolete/unused model payloads.
    # Old ONNX NLLB files are superseded by the CTranslate2 model.
    nllb_dir = cfg.resolved_translation_model_dir()
    old_onnx_dir = nllb_dir / "onnx"
    if old_onnx_dir.is_dir():
        freed += _remove(old_onnx_dir)
        removed.append(str(old_onnx_dir))
    # Optional extension models are deleted when their feature is explicitly disabled.
    if not cfg.translation_enabled:
        for cand in (user_models_dir() / "nllb-200-distilled-600M",):
            if cand.is_dir():
                freed += _remove(cand)
                removed.append(str(cand))
    if not cfg.speaker_diarization_enabled:
        for cand in (user_models_dir() / "speaker-campplus",):
            if cand.is_dir():
                freed += _remove(cand)
                removed.append(str(cand))

    result = {
        "removed": removed,
        "freed_bytes": freed,
        "trimmed_logs": trimmed_logs,
    }
    if removed or trimmed_logs:
        logger.info(
            "Auto cleanup removed %d items (%.1f MB), trimmed %d logs",
            len(removed), freed / 1048576.0, len(trimmed_logs),
        )
    return result
