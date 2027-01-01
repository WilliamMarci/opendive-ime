"""On-demand model worker process for openDive Voice IME.

The always-on GUI process stays tiny (no OpenVINO / cv2 / rapidocr imports). This
worker is spawned only when voice input or OCR is actually used, loads models
lazily, serves line-delimited JSON requests on stdin/stdout, and exits by itself
after `model_idle_unload_s` seconds of inactivity (or right after each request
when that setting is 0), releasing all model memory.
"""

from __future__ import annotations

import base64
import json
import logging
import select
import sys
import time
from typing import Any

import numpy as np

from opendive_ime.config import ImeConfig, load_config
from opendive_ime.corrector import TextCorrector
from opendive_ime.ocr_engine import ClipOcrEngine
from opendive_ime.asr import SenseVoiceNpuAsr
from opendive_ime.speaker import SpeakerEmbeddingEngine
from opendive_ime.translator import NllbTranslator

logger = logging.getLogger("opendive_ime.worker")


def stitch_asr_text(parts: list[str]) -> str:
    """Stitch overlapping ASR window outputs by finding the longest suffix/prefix text overlap."""
    out = ""
    for raw in parts:
        nxt = (raw or "").strip()
        if not nxt:
            continue
        if not out:
            out = nxt
            continue
        best = 0
        for k in range(min(len(out), len(nxt), 24), 1, -1):
            if out[-k:] == nxt[:k]:
                best = k
                break
        if best:
            out += nxt[best:]
        else:
            if out[-1].isascii() and out[-1].isalnum() and nxt[0].isascii() and nxt[0].isalnum():
                out += " " + nxt
            else:
                out += nxt
    return out.strip()


def transcribe_long(asr: Any, pcm: np.ndarray, sample_rate: int = 16000) -> tuple[str, float, str, float]:
    """Transcribe arbitrarily long audio using overlapping ~8.8s windows (ASR window is 10.26s)."""
    n = int(pcm.size)
    sr = max(1, int(sample_rate))
    if n <= int(9.5 * sr):
        res = asr.transcribe(pcm, sample_rate=sample_rate)
        return res.text, float(res.infer_ms), str(res.language), float(res.total_ms)
    chunk = int(8.8 * sr)
    step = int(8.2 * sr)  # 0.6s overlap
    parts: list[str] = []
    infer_ms = 0.0
    total_ms = 0.0
    language = ""
    pos = 0
    while pos < n:
        seg = pcm[pos : min(n, pos + chunk)]
        if seg.size >= int(0.3 * sr) or not parts:
            res = asr.transcribe(seg, sample_rate=sample_rate)
            if res.text and res.text.strip():
                parts.append(res.text)
            infer_ms += float(res.infer_ms)
            total_ms += float(res.total_ms)
            if not language and res.language:
                language = str(res.language)
        if pos + chunk >= n:
            break
        pos += step
    return stitch_asr_text(parts), infer_ms, language, total_ms


class ModelWorker:
    def __init__(self) -> None:
        self.cfg: ImeConfig | None = None
        self._cfg_dict: dict[str, Any] | None = None
        self.asr: SenseVoiceNpuAsr | None = None
        self.asr_state = "unloaded"
        self.asr_error: str | None = None
        self.asr_init_ms: float | None = None
        self.corrector: TextCorrector | None = None
        self.ocr: ClipOcrEngine | None = None
        self.speaker: SpeakerEmbeddingEngine | None = None
        self.idle_s = 45.0

    # ------------------------------------------------------------ engines
    def _apply_cfg(self, data: dict[str, Any] | None) -> ImeConfig:
        cfg = ImeConfig.from_dict(data or load_config().to_dict()).normalize()
        d = cfg.to_dict()
        if self._cfg_dict != d:
            self._reset_engines()
            self.cfg = cfg
            self._cfg_dict = d
            self.idle_s = float(cfg.model_idle_unload_s)
        return self.cfg  # type: ignore[return-value]

    def _reset_engines(self) -> None:
        if self.asr is not None:
            try:
                self.asr.unload()
            except Exception:
                pass
        if self.corrector is not None:
            try:
                self.corrector.stop()
            except Exception:
                pass
        if self.ocr is not None:
            try:
                self.ocr.unload()
            except Exception:
                pass
        if self.speaker is not None:
            try:
                self.speaker.unload()
            except Exception:
                pass
        self.asr = None
        self.corrector = None
        self.ocr = None
        self.speaker = None
        self.asr_state = "unloaded"
        self.asr_error = None
        self.asr_init_ms = None

    def _ensure_asr(self) -> SenseVoiceNpuAsr:
        cfg = self.cfg
        assert cfg is not None
        if self.asr is None:
            self.asr = SenseVoiceNpuAsr(
                model_dir=cfg.resolved_asr_model_dir(),
                preferred_device=cfg.asr_device,
                fallback_devices=[cfg.asr_device, "CPU"],
                npu_lib_dir=cfg.npu_lib_dir or None,
                cache_dir=cfg.asr_cache_path(),
                fixed_lfr_frames=cfg.asr_fixed_lfr_frames,
                default_language=cfg.asr_language,
                use_itn=cfg.asr_use_itn,
            )
        if self.asr_state == "ready":
            return self.asr
        self.asr_state = "loading"
        t0 = time.perf_counter()
        try:
            if not self.asr.is_available:
                raise FileNotFoundError(
                    f"未找到 SenseVoice 模型（目录：{cfg.resolved_asr_model_dir()}，需要 model.int8.onnx 与 tokens.txt）"
                )
            self.asr.initialize()
            self.asr_state = "ready"
            self.asr_error = None
            return self.asr
        except Exception as exc:
            self.asr_state = "error"
            self.asr_error = str(exc)
            raise
        finally:
            self.asr_init_ms = (time.perf_counter() - t0) * 1000.0

    def _get_corrector(self) -> TextCorrector:
        if self.corrector is None:
            assert self.cfg is not None
            self.corrector = TextCorrector(self.cfg)
        return self.corrector

    def _get_ocr(self) -> ClipOcrEngine:
        if self.ocr is None:
            assert self.cfg is not None
            self.ocr = ClipOcrEngine(self.cfg)
        return self.ocr

    def _get_speaker(self) -> SpeakerEmbeddingEngine:
        if self.speaker is None:
            assert self.cfg is not None
            self.speaker = SpeakerEmbeddingEngine(
                model_dir=self.cfg.resolved_speaker_model_dir(),
                device="CPU",
            )
        return self.speaker

    def status(self) -> dict[str, Any]:
        cfg = self.cfg or load_config()
        if self.asr is not None:
            ast = self.asr.status()
            ast.update({"state": self.asr_state, "error": self.asr_error, "init_ms": round(self.asr_init_ms, 1) if self.asr_init_ms else None})
        else:
            mdir = cfg.resolved_asr_model_dir()
            ast = {
                "available": (mdir / "model.int8.onnx").is_file() or (mdir / "model.onnx").is_file(),
                "model_path": str(mdir / "model.int8.onnx"),
                "active_device": "UNINITIALIZED",
                "preferred_device": cfg.asr_device,
                "fixed_lfr_frames": cfg.asr_fixed_lfr_frames,
                "compile_ms": None,
                "cmvn_loaded": False,
                "vocab_size": 0,
                "state": "unloaded",
                "error": None,
                "init_ms": None,
            }
        try:
            cst = (self.corrector or TextCorrector(cfg)).status()
        except Exception as exc:
            cst = {"enabled": cfg.correction_enabled, "selected_backend": "rules", "active": {"state": "rules", "device": "CPU", "error": str(exc)}}
        try:
            ost = (self.ocr or ClipOcrEngine(cfg)).status()
        except Exception as exc:
            ost = {"state": "error", "ready": False, "device": "UNAVAILABLE", "error": str(exc)}
        try:
            sst = (self.speaker or SpeakerEmbeddingEngine(
                model_dir=cfg.resolved_speaker_model_dir(), device="CPU"
            )).status()
        except Exception as exc:
            sst = {"state": "error", "ready": False, "available": False, "device": "UNAVAILABLE", "error": str(exc)}
        try:
            # Translation runs in its own dedicated process only while live captions are active.
            tst = NllbTranslator(
                model_dir=cfg.resolved_translation_model_dir(), device=cfg.translation_device
            ).status()
            tst["state"] = "unloaded"
            tst["ready"] = False
            tst["device"] = "UNINITIALIZED"
        except Exception as exc:
            tst = {"state": "error", "ready": False, "available": False, "device": "UNAVAILABLE", "error": str(exc)}
        return {"asr": ast, "corrector": cst, "ocr": ost, "speaker": sst, "translation": tst}

    # ----------------------------------------------------------- requests
    def handle(self, req: dict[str, Any]) -> dict[str, Any]:
        op = str(req.get("op") or "")
        cfg = self._apply_cfg(req.get("config"))
        if op == "ping":
            return {"ok": True, "pong": True, "models": self.status()}
        if op == "status":
            return {"ok": True, "models": self.status()}
        if op == "warm":
            warnings: list[str] = []
            try:
                self._ensure_asr()
            except Exception as exc:
                warnings.append(f"asr: {exc}")
            try:
                self._get_corrector().ensure_loaded_sync()
            except Exception as exc:
                warnings.append(f"corrector: {exc}")
            if cfg.speaker_diarization_enabled:
                try:
                    self._get_speaker().initialize()
                except Exception as exc:
                    warnings.append(f"speaker: {exc}")
            return {"ok": True, "warnings": warnings, "models": self.status()}
        if op == "transcribe":
            asr = self._ensure_asr()
            raw_bytes = base64.b64decode(str(req.get("audio") or ""))
            pcm = np.frombuffer(raw_bytes, dtype=np.float32).copy()
            sr = int(req.get("sample_rate", 16000))
            text, infer_ms, language, total_ms = transcribe_long(asr, pcm, sr)
            return {
                "ok": True,
                "text": text,
                "language": language,
                "device": asr.active_device,
                "infer_ms": infer_ms,
                "total_ms": total_ms,
                "models": self.status(),
            }
        if op == "correct":
            text, backend = self._get_corrector().correct(str(req.get("text") or ""))
            return {"ok": True, "text": text, "backend": backend, "models": self.status()}
        if op == "speaker_embed":
            speaker = self._get_speaker()
            if speaker.state != "ready":
                speaker.initialize()
            if speaker.state != "ready":
                raise RuntimeError(speaker.error or "声纹模型不可用")
            raw_bytes = base64.b64decode(str(req.get("audio") or ""))
            pcm = np.frombuffer(raw_bytes, dtype=np.float32).copy()
            sr = int(req.get("sample_rate", 16000))
            emb = speaker.embed(pcm, sr)
            return {
                "ok": True,
                "embedding": emb.astype(float).tolist(),
                "device": speaker.active_device,
                "models": self.status(),
            }
        if op == "ocr":
            ocr = self._get_ocr()
            if not ocr.ready and ocr.state != "error":
                ocr.initialize()
            if not ocr.ready:
                raise RuntimeError(ocr.error or "OCR 模型不可用")
            res = ocr.recognize_file(str(req.get("image_path") or ""))
            if not res.get("ok"):
                raise RuntimeError(str(res.get("error") or "OCR 失败"))
            return {
                "ok": True,
                "text": res.get("text", ""),
                "count": res.get("count", 0),
                "latency_ms": res.get("latency_ms", 0.0),
                "device": res.get("device", ""),
                "tiles": res.get("tiles", 1),
                "models": self.status(),
            }
        if op == "shutdown":
            return {"ok": True, "bye": True}
        raise ValueError(f"unknown op: {op!r}")


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        force=True,
    )
    worker = ModelWorker()
    last_activity = time.monotonic()
    had_request = False
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    while True:
        try:
            ready, _, _ = select.select([stdin], [], [], 0.25)
        except Exception:
            break
        if ready:
            line = stdin.readline()
            if not line:
                break
            try:
                req = json.loads(line.decode("utf-8"))
            except Exception as exc:
                resp: dict[str, Any] = {"id": None, "ok": False, "error": f"bad request: {exc}"}
                req = {}
            else:
                rid = req.get("id")
                op = req.get("op")
                try:
                    resp = worker.handle(req)
                    resp["id"] = rid
                except Exception as exc:
                    logger.warning("op %s failed: %s", op, exc)
                    try:
                        models = worker.status()
                    except Exception:
                        models = None
                    resp = {"id": rid, "ok": False, "error": str(exc), "models": models}
            try:
                stdout.write((json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8"))
                stdout.flush()
            except (BrokenPipeError, OSError):
                break
            last_activity = time.monotonic()
            had_request = True
            op_done = req.get("op")
            if op_done == "shutdown":
                break
            if worker.idle_s <= 0 and op_done in ("correct", "ocr"):
                break
        else:
            if had_request:
                # idle_s == 0: terminal ops exit immediately above; non-terminal ops get a 3s grace window
                limit = worker.idle_s if worker.idle_s > 0 else 3.0
                if (time.monotonic() - last_activity) >= limit:
                    break
    logger.info("model worker exiting")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
