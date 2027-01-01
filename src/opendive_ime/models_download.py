"""Download recommended Hugging Face models (or prepare bundled ones) for openDive IME."""

from __future__ import annotations

import importlib.util
import logging
import os
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from opendive_ime.config import ImeConfig, user_models_dir

logger = logging.getLogger(__name__)

HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")

# (subdir, filename, HF repo path)
RECOMMENDED_FILES: list[tuple[str, str, str]] = [
    (
        "sensevoice",
        "model.int8.onnx",
        "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/model.int8.onnx",
    ),
    (
        "sensevoice",
        "tokens.txt",
        "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/tokens.txt",
    ),
    (
        "corrector-csc",
        "model_fp16.onnx",
        "Xenova/macbert4csc-base-chinese/resolve/main/onnx/model_fp16.onnx",
    ),
    (
        "corrector-csc",
        "vocab.txt",
        "Xenova/macbert4csc-base-chinese/resolve/main/vocab.txt",
    ),
    (
        "speaker-campplus",
        "campplus.onnx",
        "csukuangfj/speaker-embedding-models/resolve/main/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
    ),
    (
        "nllb-200-distilled-600M",
        "model.bin",
        "JustFrederik/nllb-200-distilled-600M-ct2-int8/resolve/main/model.bin",
    ),
    (
        "nllb-200-distilled-600M",
        "shared_vocabulary.txt",
        "JustFrederik/nllb-200-distilled-600M-ct2-int8/resolve/main/shared_vocabulary.txt",
    ),
    (
        "nllb-200-distilled-600M",
        "config.json",
        "JustFrederik/nllb-200-distilled-600M-ct2-int8/resolve/main/config.json",
    ),
    (
        "nllb-200-distilled-600M",
        "tokenizer.json",
        "JustFrederik/nllb-200-distilled-600M-ct2-int8/resolve/main/tokenizer.json",
    ),
]

OCR_FILES = ("PP-OCRv6_det_small.onnx", "PP-OCRv6_rec_small.onnx")

ProgressFn = Callable[[str, str, int, int], None]


def _hf_url(path: str) -> str:
    return f"{HF_ENDPOINT}/{path.lstrip('/')}"


def _has_asr(d: Path) -> bool:
    return (d / "tokens.txt").is_file() and ((d / "model.int8.onnx").is_file() or (d / "model.onnx").is_file())


def _has_corrector(d: Path) -> bool:
    return (d / "vocab.txt").is_file() and any(
        (d / n).is_file() for n in ("model.xml", "model.onnx", "model_int8.onnx", "model_fp16.onnx", "model_quantized.onnx")
    )


def _has_ocr(d: Path) -> bool:
    return all((d / n).is_file() for n in OCR_FILES)


def _has_speaker(d: Path) -> bool:
    return any((d / n).is_file() for n in ("campplus.onnx", "model.onnx", "model_int8.onnx"))


def _has_translation(d: Path) -> bool:
    files = ("model.bin", "shared_vocabulary.txt", "tokenizer.json", "config.json")
    return all((d / n).is_file() for n in files)


def model_status(cfg: ImeConfig) -> dict[str, Any]:
    asr_dir = cfg.resolved_asr_model_dir()
    corr_dir = cfg.resolved_corrector_model_dir()
    ocr_dir = cfg.resolved_ocr_model_dir()
    spk_dir = cfg.resolved_speaker_model_dir()
    tr_dir = cfg.resolved_translation_model_dir()
    return {
        "asr": {"dir": str(asr_dir), "ready": _has_asr(asr_dir)},
        "corrector": {"dir": str(corr_dir), "ready": _has_corrector(corr_dir)},
        "ocr": {"dir": str(ocr_dir), "ready": _has_ocr(ocr_dir)},
        "speaker": {"dir": str(spk_dir), "ready": _has_speaker(spk_dir)},
        "translation": {"dir": str(tr_dir), "ready": _has_translation(tr_dir)},
    }


def recommended_status(root: Path | None = None) -> dict[str, Any]:
    base = root or user_models_dir()
    return {
        "root": str(base),
        "asr": _has_asr(base / "sensevoice"),
        "corrector": _has_corrector(base / "corrector-csc"),
        "ocr": _has_ocr(base / "ocr-ppocrv6"),
        "speaker": _has_speaker(base / "speaker-campplus"),
        "translation": _has_translation(base / "nllb-200-distilled-600M"),
    }


def _download_file(url: str, dest: Path, subdir: str, progress: ProgressFn | None = None, *, retries: int = 3) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            pos = part.stat().st_size if part.is_file() else 0
            headers = {"User-Agent": "openDive-IME/0.2 (+local voice input method)"}
            if pos > 0:
                headers["Range"] = f"bytes={pos}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=45) as resp:
                status = getattr(resp, "status", 200)
                if status == 206:
                    mode = "ab"
                else:
                    mode = "wb"
                    pos = 0
                clen = resp.headers.get("Content-Length")
                total = (int(clen) + pos) if clen and clen.isdigit() else 0
                if progress:
                    progress(subdir, dest.name, pos, total)
                last_report = time.monotonic()
                with open(part, mode) as f:
                    while True:
                        chunk = resp.read(256 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        pos += len(chunk)
                        now = time.monotonic()
                        if progress and (now - last_report >= 0.25):
                            last_report = now
                            progress(subdir, dest.name, pos, total)
                    f.flush()
                    os.fsync(f.fileno())
                if progress:
                    progress(subdir, dest.name, pos, total or pos)
            if not part.is_file() or part.stat().st_size < 1000:
                raise RuntimeError("下载文件不完整")
            part.replace(dest)
            return
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            logger.warning("Download attempt %d/%d failed for %s: %s", attempt, retries, url, exc)
            if attempt < retries:
                time.sleep(min(3.0, 0.8 * attempt))
    raise RuntimeError(f"下载失败：{dest.name}（{last_exc}）")


def _prepare_ocr(target: Path, progress: ProgressFn | None = None) -> None:
    target.mkdir(parents=True, exist_ok=True)
    if _has_ocr(target):
        return
    # Prefer local copies: repo models (dev) or rapidocr package models (installed venv).
    sources: list[Path] = []
    try:
        spec = importlib.util.find_spec("rapidocr")
        if spec and spec.origin:
            sources.append(Path(spec.origin).parent / "models")
    except Exception:
        pass
    sources.append(Path(__file__).resolve().parents[2] / "models" / "ocr-ppocrv6")
    for src in sources:
        if all((src / n).is_file() for n in OCR_FILES):
            for name in OCR_FILES:
                dst = target / name
                if not dst.is_file():
                    shutil.copy2(src / name, dst)
                    if progress:
                        size = dst.stat().st_size
                        progress("ocr-ppocrv6", name, size, size)
            return
    raise FileNotFoundError("未找到 OCR 模型（PP-OCRv6），请检查 rapidocr 安装或手动指定 OCR 模型目录")


def download_recommended_models(
    progress: ProgressFn | None = None,
    *,
    root: Path | None = None,
    include_asr: bool = True,
    include_corrector: bool = True,
    include_ocr: bool = True,
    include_speaker: bool = True,
    include_translation: bool = True,
) -> dict[str, Any]:
    """Ensure recommended models exist under the per-user model directory.

    Returns a dict with resolved directories (asr/corrector/ocr/speaker/translation).
    """
    base = root or user_models_dir()
    base.mkdir(parents=True, exist_ok=True)
    downloaded: list[str] = []
    if include_asr:
        asr_dir = base / "sensevoice"
        if not _has_asr(asr_dir):
            for sub, name, rel in RECOMMENDED_FILES:
                if sub != "sensevoice":
                    continue
                dest = asr_dir / name
                if dest.is_file() and dest.stat().st_size > 1000:
                    continue
                _download_file(_hf_url(rel), dest, sub, progress)
                downloaded.append(name)
    if include_corrector:
        corr_dir = base / "corrector-csc"
        if not _has_corrector(corr_dir):
            for sub, name, rel in RECOMMENDED_FILES:
                if sub != "corrector-csc":
                    continue
                dest = corr_dir / name
                if dest.is_file() and dest.stat().st_size > 1000:
                    continue
                _download_file(_hf_url(rel), dest, sub, progress)
                downloaded.append(name)
    ocr_dir = base / "ocr-ppocrv6"
    if include_ocr and not _has_ocr(ocr_dir):
        _prepare_ocr(ocr_dir, progress)
    speaker_dir = base / "speaker-campplus"
    if include_speaker and not _has_speaker(speaker_dir):
        for sub, name, rel in RECOMMENDED_FILES:
            if sub != "speaker-campplus":
                continue
            dest = speaker_dir / name
            if dest.is_file() and dest.stat().st_size > 1000:
                continue
            _download_file(_hf_url(rel), dest, sub, progress)
            downloaded.append(name)
    nllb_dir = base / "nllb-200-distilled-600M"
    if include_translation and not _has_translation(nllb_dir):
        for sub, name, rel in RECOMMENDED_FILES:
            if sub != "nllb-200-distilled-600M":
                continue
            dest = nllb_dir / name
            if dest.is_file() and dest.stat().st_size > 1000:
                continue
            _download_file(_hf_url(rel), dest, sub, progress)
            downloaded.append(name)
    return {
        "root": str(base),
        "asr": str(base / "sensevoice"),
        "corrector": str(base / "corrector-csc"),
        "ocr": str(base / "ocr-ppocrv6"),
        "speaker": str(speaker_dir),
        "translation": str(nllb_dir),
        "downloaded": downloaded,
    }
