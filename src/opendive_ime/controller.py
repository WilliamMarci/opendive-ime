"""Voice IME (streaming dictation) + clipboard OCR controller with on-demand model worker.

Voice input is fully streaming:
  - Hold/toggle hotkey -> microphone opens; models preload in the background while you speak.
  - While speaking, partial audio is transcribed + auto-corrected every ~0.75s and shown live
    in the capsule (corrected preview only).
  - At natural pauses (short VAD hangover) each phrase is finalized, auto-corrected, and pasted
    into the focused app immediately; then listening continues seamlessly.
  - Releasing the key / pressing again / trailing silence ends the session after the final
    phrase has been transcribed *and corrected*; raw uncorrected text is never injected.
  - OCR: reads a clipboard image, recognizes it on demand, and only copies the text back.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import select
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from opendive_ime.config import ImeConfig, state_dir
from opendive_ime.corrector import apply_punctuation, apply_rules, split_trailing_punctuation
from opendive_ime.injector import UInputInjector, detect_focused_app, is_terminal_app
from opendive_ime.audio import PipeWireMicStream
from opendive_ime.vad import AdaptiveVoiceVad

logger = logging.getLogger(__name__)

BUSY_STATES = ("transcribing", "correcting", "injecting", "copying")
PROCESSING_STATES = ("transcribing", "correcting", "injecting", "copying", "ocr")
ACTIVE_STATES = ("listening", "ocr") + BUSY_STATES

_PUNCT_ONLY = "，。！？、；：,.!?;: \t\r\n"

ClipboardSet = Callable[[str], tuple[bool, str | None]]
ClipboardRestore = Callable[[str], None]
StateCallback = Callable[[str, str, dict[str, Any]], None]


@dataclass(slots=True)
class HistoryItem:
    raw: str
    text: str
    backend: str
    total_ms: float
    kind: str = "voice"
    timestamp: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw": self.raw,
            "text": self.text,
            "backend": self.backend,
            "total_ms": round(self.total_ms, 1),
            "kind": self.kind,
            "timestamp": self.timestamp,
        }


class ModelWorkerClient:
    """Manages the short-lived model worker subprocess over stdin/stdout JSON lines."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._buf = b""
        self._req_id = 0
        self._last_models: dict[str, Any] | None = None
        self._last_error: str | None = None
        self._log_path = state_dir() / "ime-worker.log"

    def is_alive(self) -> bool:
        p = self._proc
        return p is not None and p.poll() is None

    def models(self) -> dict[str, Any] | None:
        return self._last_models if self.is_alive() else None

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def _spawn(self) -> None:
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        logf = open(self._log_path, "ab", buffering=0)
        env = os.environ.copy()
        env.pop("GDK_BACKEND", None)
        try:
            self._proc = subprocess.Popen(
                [sys.executable, "-m", "opendive_ime.worker"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=logf,
                bufsize=0,
                close_fds=True,
                env=env,
                start_new_session=True,
            )
        finally:
            logf.close()
        self._buf = b""
        logger.info("Spawned model worker pid=%s", self._proc.pid)

    def _close_proc(self, kill: bool = False) -> None:
        p = self._proc
        self._proc = None
        self._buf = b""
        if p is None:
            return
        try:
            if kill and p.poll() is None:
                p.kill()
        except Exception:
            pass
        for stream in (p.stdin, p.stdout):
            try:
                if stream is not None:
                    stream.close()
            except Exception:
                pass
        try:
            p.wait(timeout=1.0)
        except Exception:
            pass

    def _read_line(self, timeout: float) -> bytes:
        p = self._proc
        assert p is not None and p.stdout is not None
        fd = p.stdout.fileno()
        deadline = time.monotonic() + timeout
        while True:
            nl = self._buf.find(b"\n")
            if nl >= 0:
                line, self._buf = self._buf[:nl], self._buf[nl + 1 :]
                return line
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("模型响应超时")
            r, _, _ = select.select([fd], [], [], min(remaining, 0.5))
            if not r:
                if p.poll() is not None:
                    raise RuntimeError(f"模型进程已退出（code {p.returncode}）")
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                raise RuntimeError(f"模型进程已退出（code {p.poll()}）")
            self._buf += chunk

    def request(self, op: str, payload: dict[str, Any] | None = None, *, config: dict[str, Any], timeout: float = 240.0) -> dict[str, Any]:
        with self._lock:
            if self._proc is not None and self._proc.poll() is not None:
                self._close_proc(kill=False)
            if self._proc is None:
                self._spawn()
            p = self._proc
            assert p is not None and p.stdin is not None
            self._req_id += 1
            req: dict[str, Any] = {"id": self._req_id, "op": op, "config": config}
            if payload:
                req.update(payload)
            try:
                p.stdin.write((json.dumps(req, ensure_ascii=False) + "\n").encode("utf-8"))
                p.stdin.flush()
                resp = json.loads(self._read_line(timeout).decode("utf-8"))
            except Exception as exc:
                self._last_error = str(exc)
                logger.warning("Model worker request %s failed: %s", op, exc)
                self._close_proc(kill=True)
                raise
            if isinstance(resp.get("models"), dict):
                self._last_models = resp["models"]
            if not resp.get("ok", False):
                raise RuntimeError(str(resp.get("error") or "模型进程返回错误"))
            return resp

    def preload_async(self, config: dict[str, Any]) -> None:
        """Warm voice models in parallel with speech (reuses a worker already warm from OCR)."""
        def _run() -> None:
            try:
                self.request("warm", {}, config=config, timeout=300.0)
            except Exception as exc:
                logger.info("Model preload failed: %s", exc)

        threading.Thread(target=_run, name="opendive-ime-preload", daemon=True).start()

    def stop(self) -> None:
        p = self._proc
        self._proc = None
        self._buf = b""
        if p is None:
            return
        try:
            if p.poll() is None and p.stdin is not None:
                p.stdin.write((json.dumps({"id": 0, "op": "shutdown"}) + "\n").encode("utf-8"))
                p.stdin.flush()
        except Exception:
            pass
        try:
            if p.poll() is None:
                p.kill()
        except Exception:
            pass
        for stream in (p.stdin, p.stdout):
            try:
                if stream is not None:
                    stream.close()
            except Exception:
                pass
        try:
            p.wait(timeout=1.0)
        except Exception:
            pass


def _synthetic_unloaded_models(cfg: ImeConfig) -> dict[str, Any]:
    """Status shape for an idle IME with no worker process running (no model imports)."""
    mdir = cfg.resolved_asr_model_dir()
    cdir = cfg.resolved_corrector_model_dir()
    odir = cfg.resolved_ocr_model_dir()
    backend = "rules" if not cfg.correction_enabled else cfg.correction_backend
    if backend == "auto":
        if any((cdir / n).is_file() for n in ("model.xml", "model.onnx", "model_int8.onnx")):
            backend = "csc"
        elif cfg.resolved_llm_model().is_file() and cfg.resolved_llm_server():
            backend = "llm"
        else:
            backend = "csc"
    csc_state = "unloaded" if cfg.correction_enabled else "disabled"
    if not cfg.correction_enabled or backend == "rules":
        active: dict[str, Any] = {
            "backend": "rules" if cfg.correction_enabled else "disabled",
            "state": "unloaded" if cfg.correction_enabled else "disabled",
            "available": False, "device": "CPU", "error": None,
        }
    elif backend == "csc":
        active = {
            "backend": "csc", "state": csc_state, "available": False,
            "device": "UNINITIALIZED", "model_dir": str(cdir), "model_path": "",
            "threshold": cfg.correction_threshold, "compile_ms": None, "error": None,
        }
    else:
        active = {
            "backend": "llm", "state": "unloaded", "available": False,
            "device": cfg.correction_device, "model_path": str(cfg.resolved_llm_model()),
            "server": cfg.resolved_llm_server(), "error": None,
        }
    return {
        "asr": {
            "available": (mdir / "model.int8.onnx").is_file() or (mdir / "model.onnx").is_file(),
            "model_path": str(mdir / "model.int8.onnx"),
            "active_device": "UNINITIALIZED",
            "preferred_device": cfg.asr_device,
            "fixed_lfr_frames": cfg.asr_fixed_lfr_frames,
            "compile_ms": None, "cmvn_loaded": False, "vocab_size": 0,
            "state": "unloaded", "error": None, "init_ms": None,
        },
        "corrector": {
            "enabled": bool(cfg.correction_enabled),
            "selected_backend": backend,
            "active": active,
            "csc": {
                "backend": "csc", "state": csc_state, "available": False,
                "device": "UNINITIALIZED", "model_path": "", "model_dir": str(cdir),
                "threshold": cfg.correction_threshold, "compile_ms": None, "error": None,
            },
            "llm": {
                "backend": "llm", "state": "unloaded", "available": False,
                "device": cfg.correction_device, "model_path": str(cfg.resolved_llm_model()),
                "server": cfg.resolved_llm_server(), "error": None,
            },
        },
        "ocr": {
            "state": "unloaded", "ready": False, "device": "UNINITIALIZED",
            "model_dir": str(odir), "error": None,
        },
        "speaker": {
            "state": "unloaded", "ready": False, "available": False,
            "device": "UNINITIALIZED", "model_dir": str(cfg.resolved_speaker_model_dir()),
            "error": None,
        },
        "translation": {
            "state": "unloaded", "ready": False, "available": False,
            "device": "UNINITIALIZED", "model_dir": str(cfg.resolved_translation_model_dir()),
            "error": None,
        },
    }


class ImeController:
    """Thread-safe streaming voice pipeline + clipboard OCR with lazy model worker."""

    def __init__(
        self,
        cfg: ImeConfig,
        *,
        on_state: StateCallback | None = None,
        clipboard_set: ClipboardSet | None = None,
        clipboard_restore: ClipboardRestore | None = None,
        inline_sink: Any = None,
    ) -> None:
        self.cfg = cfg.normalize()
        self._on_state = on_state
        self._clipboard_set = clipboard_set
        self._clipboard_restore = clipboard_restore
        self.inline_sink = inline_sink

        self._lock = threading.RLock()
        self._state = "idle"
        self._text = ""
        self._level = 0.0
        # Streaming voice session state
        self._listening = False
        self._chunks: list[np.ndarray] = []
        self._vad: AdaptiveVoiceVad | None = None
        self._had_speech = False
        self._in_speech = False
        self._phrase_had_speech = False
        self._started_at = 0.0
        self._last_speech_end = 0.0
        self._phrase_seq = 0
        self._committed_seq = 0
        self._finish_requested = False
        self._finish_reason = "manual"
        self._committed_text = ""
        self._raw_text_all = ""
        self._pending_separator = ""
        self._session_partial = ""
        self._last_partial_at = 0.0
        self._session_prev_clip: str | None = None
        self._session_clip_captured = False
        self._session_terminal: bool | None = None
        self._session_app = ""
        self._last_backend = "rules"
        self._last_device = ""
        self._inline_session = False
        self._inline_started = False
        self._session_used_capsule_inject = False
        self._session = 0
        self._ocr_active = False
        self._history: deque[HistoryItem] = deque(maxlen=20)
        self._last_meta: dict[str, Any] = {}
        self._pending_cfg: ImeConfig | None = None

        self.worker = ModelWorkerClient()
        self.injector = UInputInjector()
        self.mic = PipeWireMicStream(sample_rate=16000, chunk_ms=30)
        self.mic.add_listener(self._on_chunk)

    def start_services(self) -> None:
        """Nothing is loaded at startup: all models live in the on-demand worker."""
        logger.info("Lazy model mode: no model loaded until hotkey use (idle unload %.0fs)", self.cfg.model_idle_unload_s)

    # ------------------------------------------------------------------ state
    def _emit(self, state: str, text: str = "", extra: dict[str, Any] | None = None) -> None:
        with self._lock:
            self._state = state
            self._text = text
            if extra:
                self._last_meta = dict(extra)
        if self._on_state is not None:
            try:
                self._on_state(state, text, extra or {})
            except Exception:
                logger.debug("state callback failed", exc_info=True)

    def mark_idle(self) -> None:
        with self._lock:
            if self._state not in ("result", "error"):
                return
        self._emit("idle", "")

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def level(self) -> float:
        with self._lock:
            return self._level

    def is_busy(self) -> bool:
        with self._lock:
            return self._listening or self._ocr_active or self._state in ACTIVE_STATES

    def is_listening(self) -> bool:
        with self._lock:
            return self._listening

    def status(self) -> dict[str, Any]:
        with self._lock:
            state = self._state
            text = self._text
            ocr_active = self._ocr_active
            listening = self._listening
            committed = self._committed_text
            history = [h.to_dict() for h in list(self._history)[-5:]]
            meta = dict(self._last_meta)
        worker_models = self.worker.models()
        models = worker_models if worker_models is not None else _synthetic_unloaded_models(self.cfg)
        return {
            "state": state,
            "text": text,
            "listening": listening,
            "committed_text": committed,
            "models": models,
            "asr": models["asr"],
            "corrector": models["corrector"],
            "ocr": models["ocr"],
            "worker": {
                "alive": self.worker.is_alive(),
                "pid": getattr(self.worker._proc, "pid", None) if self.worker.is_alive() else None,
                "last_error": self.worker.last_error,
                "idle_unload_s": self.cfg.model_idle_unload_s,
            },
            "ocr_active": ocr_active,
            "inline": {
                "active": self._inline_session,
                "started": self._inline_started,
                "mode": self.cfg.input_mode,
                "auto_switch": self.cfg.inline_auto_switch,
                "error": getattr(self.inline_sink, "error", None),
            },
            "injector": self.injector.status(),
            "mic": self.mic.status(),
            "last": meta,
            "history": history,
        }

    # ----------------------------------------------------------------- config
    def reload_config(self, cfg: ImeConfig) -> None:
        new_cfg = cfg.normalize()
        with self._lock:
            old = self.cfg
            busy = self._listening or self._ocr_active or self._state in ACTIVE_STATES
            if busy:
                self._pending_cfg = new_cfg
                return
            self.cfg = new_cfg
        model_keys = (
            "asr_model_dir", "asr_device", "asr_language", "asr_use_itn", "asr_fixed_lfr_frames",
            "asr_cache_dir", "correction_enabled", "correction_backend", "correction_model_dir",
            "correction_llm_model", "correction_llm_server", "correction_device", "correction_threshold",
            "correction_dictionary", "correction_prompt", "ocr_model_dir", "ocr_device",
            "ocr_min_score", "speaker_model_dir", "speaker_diarization_enabled",
            "speaker_max_speakers", "speaker_threshold", "translation_model_dir",
            "translation_enabled", "translation_device", "translation_target_lang",
            "npu_lib_dir", "model_idle_unload_s",
        )
        changed = any(getattr(old, k) != getattr(new_cfg, k) for k in model_keys)
        if changed:
            self.worker.stop()
            logger.info("IME config reloaded; model worker reset")

    def _flush_pending_config(self) -> None:
        with self._lock:
            pending = self._pending_cfg
            self._pending_cfg = None
        if pending is not None:
            self.reload_config(pending)

    # ---------------------------------------------------------------- control
    def toggle(self) -> str:
        with self._lock:
            st = self._state
            listening = self._listening
            busy = self._ocr_active or st in ACTIVE_STATES
        if listening:
            if self._request_finish("manual"):
                return "transcribing"
            return self._state
        if busy:
            return st
        self.start_listening()
        return "listening"

    def start_ptt(self, trigger: str = "assistant") -> str:
        """Assistant key press: start listening (ignore when already active)."""
        with self._lock:
            if self._listening:
                return "listening"
            busy = self._ocr_active or self._state in ACTIVE_STATES
        if busy:
            return self._state
        self.start_listening()
        return "listening"

    def stop_ptt(self, trigger: str = "assistant") -> str:
        """Assistant key release: finish recording and wait for final correction before pasting."""
        with self._lock:
            if not self._listening:
                return self._state
        self._request_finish("ptt_release")
        return "transcribing"

    def _request_finish(self, reason: str) -> bool:
        with self._lock:
            if not self._listening or self._finish_requested:
                return False
            self._finish_requested = True
            self._finish_reason = reason
            return True

    def cancel_listening(self) -> str:
        with self._lock:
            if not self._listening:
                return self._state
            self._listening = False
            self._finish_requested = False
            self._session += 1
            self._chunks.clear()
            self._vad = None
            self._level = 0.0
            self._session_partial = ""
        self._end_inline()
        threading.Thread(target=self._stop_mic_safe, name="opendive-ime-mic-stop", daemon=True).start()
        self._emit("idle", "")
        return "idle"

    def start_listening(self) -> None:
        cfg = self.cfg
        with self._lock:
            if self._listening:
                return
            self._session += 1
            sid = self._session
            self._listening = True
            self._chunks = []
            self._had_speech = False
            self._in_speech = False
            self._phrase_had_speech = False
            self._level = 0.0
            self._started_at = time.monotonic()
            self._last_speech_end = 0.0
            self._phrase_seq = 0
            self._committed_seq = 0
            self._finish_requested = False
            self._finish_reason = "manual"
            self._committed_text = ""
            self._raw_text_all = ""
            self._pending_separator = ""
            self._session_partial = ""
            self._last_partial_at = 0.0
            self._session_prev_clip = None
            self._session_clip_captured = False
            self._session_terminal = None
            self._session_app = ""
            self._last_backend = "rules"
            self._last_device = ""
            self._inline_session = False
            self._inline_started = False
            self._session_used_capsule_inject = False
            if cfg.input_mode == "inline" and self.inline_sink is not None:
                try:
                    if self.inline_sink.begin(cfg):
                        self._inline_session = True
                        self._inline_started = True
                except Exception as exc:
                    logger.warning("Inline IBus begin failed: %s", exc)
                    self._inline_session = False
                    self._inline_started = False
            # Long dictation: segment continuous speech into committed phrases every ~20s
            # instead of waiting for the (possibly unlimited) session limit.
            if cfg.max_record_s > 0:
                vad_max_utterance_s = max(4.0, min(20.0, float(cfg.max_record_s)))
            else:
                vad_max_utterance_s = 20.0
            self._vad = AdaptiveVoiceVad(
                sample_rate=16000,
                chunk_ms=30,
                min_speech_ms=140,
                silence_hangover_ms=650,
                pre_roll_ms=320,
                max_utterance_s=vad_max_utterance_s,
                energy_margin=2.5,
                min_rms_floor=cfg.vad_min_rms,
            )
        self._emit("listening", "")
        threading.Thread(target=self._start_mic_worker, args=(sid,), name="opendive-ime-mic-start", daemon=True).start()
        threading.Thread(target=self._stream_worker, args=(sid,), name="opendive-ime-stream", daemon=True).start()
        # Warm models in parallel with speech so the first partial is fast.
        if cfg.model_idle_unload_s > 0:
            self.worker.preload_async(cfg.to_dict())

    def _start_mic_worker(self, sid: int) -> None:
        if self.mic.is_running:
            return
        ok = False
        try:
            ok = self.mic.start(timeout_s=4.0)
        except Exception as exc:
            logger.warning("mic start failed: %s", exc)
        with self._lock:
            if sid != self._session or not self._listening:
                return
            if not ok:
                self._listening = False
                self._chunks.clear()
                self._vad = None
                err = self.mic.status().get("last_error") or "无法打开麦克风"
                self._emit("error", f"麦克风不可用：{err}")
        if not ok:
            self._end_inline()
            return

    def _stop_mic_safe(self) -> None:
        try:
            if self.mic.is_running:
                self.mic.stop()
        except Exception as exc:
            logger.debug("mic stop failed: %s", exc)

    def _on_chunk(self, chunk: np.ndarray) -> None:
        if not self._listening:
            return
        now = time.monotonic()
        cfg = self.cfg
        rms = float(np.sqrt(np.mean(chunk * chunk) + 1e-12))
        level = min(1.0, rms / 0.09)
        with self._lock:
            if not self._listening:
                return
            self._chunks.append(chunk)
            self._level = 0.55 * self._level + 0.45 * level
            vad = self._vad
            sid = self._session
            if (
                not self._finish_requested
                and cfg.max_record_s > 0
                and (now - self._started_at) >= cfg.max_record_s
            ):
                self._finish_requested = True
                self._finish_reason = "max_duration"
        if vad is None:
            return
        ev = vad.process_chunk(chunk)
        if ev is None:
            return
        if ev.kind == "speech_start":
            with self._lock:
                if sid == self._session:
                    self._had_speech = True
                    self._in_speech = True
                    self._phrase_had_speech = True
        elif ev.kind == "speech_end":
            with self._lock:
                if sid == self._session:
                    self._in_speech = False
                    self._last_speech_end = now
                    self._phrase_seq += 1
                    try:
                        vad.reset()
                    except Exception:
                        pass

    # -------------------------------------------------------- streaming loop
    def _snapshot_partial_locked(self, max_s: float = 9.5) -> np.ndarray:
        if not self._chunks:
            return np.empty(0, dtype=np.float32)
        pcm = np.concatenate(self._chunks).astype(np.float32, copy=False)
        limit = int(max_s * 16000)
        if pcm.size > limit:
            pcm = pcm[-limit:]
        return pcm

    def _take_chunks_locked(self) -> np.ndarray:
        if not self._chunks:
            return np.empty(0, dtype=np.float32)
        pcm = np.concatenate(self._chunks).astype(np.float32, copy=False)
        self._chunks = []
        return pcm

    @staticmethod
    def _audio_b64(pcm: np.ndarray) -> str:
        return base64.b64encode(np.ascontiguousarray(pcm, dtype="<f4").tobytes()).decode("ascii")

    def _asr_and_correct(self, pcm: np.ndarray) -> dict[str, Any]:
        cfg = self.cfg
        cfg_dict = cfg.to_dict()
        t0 = time.perf_counter()
        resp = self.worker.request(
            "transcribe",
            {"audio": self._audio_b64(pcm), "sample_rate": 16000},
            config=cfg_dict,
            timeout=300.0,
        )
        asr_ms = (time.perf_counter() - t0) * 1000.0
        raw = (resp.get("text") or "").strip()
        info: dict[str, Any] = {
            "text": "", "raw": raw, "backend": "rules", "device": str(resp.get("device") or ""),
            "asr_ms": asr_ms, "correct_ms": 0.0,
        }
        if not raw or not raw.strip(_PUNCT_ONLY):
            return info
        t1 = time.perf_counter()
        cresp = self.worker.request("correct", {"text": raw}, config=cfg_dict, timeout=60.0)
        info["correct_ms"] = (time.perf_counter() - t1) * 1000.0
        fixed = (cresp.get("text") or "").strip()
        if not fixed:
            fixed = apply_rules(raw, cfg)
            if cfg.auto_punctuation and fixed:
                fixed = apply_punctuation(fixed, cfg)
        info["text"] = fixed
        info["backend"] = str(cresp.get("backend") or "rules")
        return info

    def _stream_worker(self, sid: int) -> None:
        """Partial corrected previews while speaking; phrase commits at pauses; final flush on stop."""
        while True:
            now = time.monotonic()
            action: tuple[str, Any] | None = None
            with self._lock:
                if sid != self._session or not self._listening:
                    return
                cfg = self.cfg
                if self._inline_session and getattr(self.inline_sink, "failed", False):
                    self._inline_session = False
                    logger.info("Inline IBus unavailable: %s", getattr(self.inline_sink, "error", None))
                if self._finish_requested:
                    action = ("final", self._finish_reason)
                elif self._phrase_seq > self._committed_seq:
                    action = ("commit", None)
                elif (
                    self._had_speech
                    and not self._in_speech
                    and self._last_speech_end > 0.0
                    and (now - self._last_speech_end) >= float(cfg.auto_stop_silence_s)
                ):
                    self._finish_requested = True
                    self._finish_reason = "silence"
                    action = ("final", "silence")
                elif (
                    self._inline_session
                    and self._phrase_had_speech
                    and (now - self._last_partial_at) >= float(cfg.stream_partial_interval_s)
                ):
                    total = sum(len(c) for c in self._chunks)
                    if total >= 4800:  # >= 0.3s of audio
                        action = ("partial", None)
            if action is None:
                time.sleep(0.04)
                continue
            kind, arg = action
            try:
                if kind == "partial":
                    self._last_partial_at = time.monotonic()
                    try:
                        ready = bool(self.inline_sink.wait_ready(0.12))
                    except Exception:
                        ready = False
                    if not ready:
                        continue
                    with self._lock:
                        pcm = self._snapshot_partial_locked(9.5)
                    if pcm.size < 4800:
                        continue
                    info = self._asr_and_correct(pcm)
                    preview = " ".join(str(info["text"]).split())
                    if self.cfg.strip_final_punctuation:
                        body, _removed = split_trailing_punctuation(preview)
                        preview = body
                    with self._lock:
                        if sid != self._session or not self._listening or self._finish_requested:
                            continue
                        self._session_partial = preview
                    if preview:
                        ok = False
                        try:
                            ok = bool(self.inline_sink.preedit(preview))
                        except Exception as exc:
                            logger.debug("inline preedit failed: %s", exc)
                        if not ok and getattr(self.inline_sink, "failed", False):
                            with self._lock:
                                self._inline_session = False
                elif kind == "commit":
                    with self._lock:
                        if sid != self._session or not self._listening:
                            return
                        pcm = self._take_chunks_locked()
                        self._committed_seq = self._phrase_seq
                        had = self._phrase_had_speech
                        self._phrase_had_speech = False
                    if had and pcm.size >= 1600:
                        info = self._asr_and_correct(pcm)
                        if info["text"]:
                            self._commit_phrase(sid, info)
                            logger.info(
                                "Phrase committed [%s, asr %.0f ms, corr %.0f ms]: %r -> %r",
                                info["backend"], info["asr_ms"], info["correct_ms"], info["raw"], info["text"],
                            )
                    self._clear_preview(sid)
                elif kind == "final":
                    self._finalize(sid, str(arg))
                    return
            except Exception as exc:
                logger.warning("Streaming voice error (%s): %s", kind, exc)
                with self._lock:
                    if sid != self._session:
                        return
                self._finalize(sid, str(arg) if arg else "error", fatal=str(exc))
                return

    def _clear_preview(self, sid: int) -> None:
        with self._lock:
            if sid != self._session or not self._listening:
                return
            self._session_partial = ""
        self._emit("listening", "", {"kind": "voice", "partial": True})

    def _end_inline(self) -> None:
        sink = self.inline_sink
        started = self._inline_started
        self._inline_started = False
        self._inline_session = False
        if started and sink is not None:
            try:
                sink.end()
            except Exception as exc:
                logger.debug("inline end failed: %s", exc)

    @staticmethod
    def _join_separator(sep: str, body: str) -> str:
        if not sep:
            return body
        if not body:
            return sep
        if sep[-1].isascii() and sep[-1] in ",.!?;:" and body[0] not in " \t":
            return sep + " " + body
        return sep + body

    def _prepare_phrase_commit(
        self, sid: int, info: dict[str, Any], *, final_phrase: bool
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Apply 'no trailing punctuation' rule for a phrase.

        Intermediate phrases are committed without trailing punctuation; their separator is
        deferred and prepended to the next phrase, so the last phrase never ends with punctuation
        while boundaries between phrases still get punctuation. Returns (info_for_commit, new_pending)
        where new_pending=None means pending separator is unchanged.
        """
        text = str(info.get("text") or "").strip()
        if not text:
            return None, None
        cfg = self.cfg
        if not cfg.strip_final_punctuation:
            info2 = dict(info)
            info2["text"] = text
            return info2, None
        body, removed = split_trailing_punctuation(text)
        if not body:
            return None, None
        with self._lock:
            pending = self._pending_separator
        out_text = self._join_separator(pending, body)
        if final_phrase:
            new_pending: str | None = ""
        elif removed:
            new_pending = removed[0]
        elif cfg.auto_punctuation:
            # pause boundary inside the same dictation: default comma for CJK, comma+space for English
            new_pending = "，" if any("\u3400" <= ch <= "\u9fff" for ch in body) else ","
        else:
            new_pending = ""
        info2 = dict(info)
        info2["text"] = out_text
        return info2, new_pending

    def _commit_phrase(self, sid: int, info: dict[str, Any], *, final_phrase: bool = False) -> bool:
        """Commit one corrected phrase: inline IBus when ready, otherwise capsule paste fallback."""
        info2, new_pending = self._prepare_phrase_commit(sid, info, final_phrase=final_phrase)
        if info2 is None:
            return False
        fixed = str(info2.get("text") or "").strip()
        if not fixed:
            return False
        if self._inline_session and self.inline_sink is not None:
            with self._lock:
                if sid != self._session:
                    return False
                prev_committed = self._committed_text
                already_failed = bool(getattr(self.inline_sink, "failed", False))
            if not already_failed:
                prefix = ""
                if prev_committed and prev_committed[-1].isascii() and prev_committed[-1].isalnum() and fixed[0].isascii() and fixed[0].isalnum():
                    prefix = " "
                ok = False
                try:
                    ok = bool(self.inline_sink.wait_ready(0.9)) and bool(self.inline_sink.commit(prefix + fixed))
                except Exception as exc:
                    logger.warning("Inline IBus commit failed: %s", exc)
                    ok = False
                if ok:
                    with self._lock:
                        if sid == self._session:
                            self._committed_text = prev_committed + prefix + fixed
                            if new_pending is not None:
                                self._pending_separator = new_pending
                            raw = str(info2.get("raw") or "").strip()
                            if raw:
                                self._raw_text_all = (self._raw_text_all + " " + raw).strip() if self._raw_text_all else raw
                            self._last_backend = str(info2.get("backend") or "rules")
                            self._last_device = str(info2.get("device") or "")
                    return True
                logger.info("Inline IBus unavailable at commit (%s); falling back to capsule paste", getattr(self.inline_sink, "error", None))
            self._inline_session = False
            self._end_inline()
        self._inject_phrase(sid, info2)
        if new_pending is not None:
            with self._lock:
                if sid == self._session:
                    self._pending_separator = new_pending
        return True

    def _inject_phrase(self, sid: int, info: dict[str, Any]) -> None:
        """Paste one corrected phrase into the focused app (never raw uncorrected text)."""
        fixed = str(info.get("text") or "").strip()
        if not fixed:
            return
        cfg = self.cfg
        with self._lock:
            if sid != self._session:
                return
            prev_committed = self._committed_text
            terminal = self._session_terminal
        prefix = ""
        if prev_committed and prev_committed[-1].isascii() and prev_committed[-1].isalnum() and fixed[0].isascii() and fixed[0].isalnum():
            prefix = " "
        if terminal is None:
            app_name = detect_focused_app() if cfg.terminal_auto_paste else ""
            terminal = is_terminal_app(app_name)
            with self._lock:
                if sid == self._session:
                    self._session_terminal = bool(terminal)
                    self._session_app = app_name
        inject_text = prefix + fixed
        if self._clipboard_set is not None:
            try:
                ok, prev = self._clipboard_set(inject_text)
            except Exception as exc:
                logger.warning("clipboard set failed: %s", exc)
                ok, prev = False, None
            if not ok:
                raise RuntimeError("无法写入剪贴板")
            with self._lock:
                if not self._session_clip_captured:
                    self._session_clip_captured = True
                    self._session_prev_clip = prev if isinstance(prev, str) else None
            time.sleep(0.065)
        paste_res = self.injector.paste(terminal=bool(terminal), append_space=False, press_enter=False)
        if not paste_res.get("ok"):
            raise RuntimeError("已复制到剪贴板，请按 Ctrl+V 粘贴")
        with self._lock:
            if sid == self._session:
                self._session_used_capsule_inject = True
                self._committed_text = prev_committed + inject_text
                raw = str(info.get("raw") or "").strip()
                if raw:
                    self._raw_text_all = (self._raw_text_all + " " + raw).strip() if self._raw_text_all else raw
                self._last_backend = str(info.get("backend") or "rules")
                self._last_device = str(info.get("device") or "")

    def _finalize(self, sid: int, reason: str, fatal: str | None = None) -> None:
        t_final = time.perf_counter()
        with self._lock:
            if sid != self._session:
                return
            self._listening = False
            self._finish_requested = False
            self._vad = None
            self._level = 0.0
            chunks = list(self._chunks)
            self._chunks = []
            had_speech = self._had_speech
            flush_has_speech = self._phrase_had_speech
            self._phrase_had_speech = False
            started_at = self._started_at
        self._stop_mic_safe()
        pcm = np.concatenate(chunks).astype(np.float32, copy=False) if chunks else np.empty(0, dtype=np.float32)
        if fatal is None and flush_has_speech and pcm.size >= 1600:
            self._emit("transcribing", f"识别中 · {pcm.size / 16000.0:.1f}s")
            cfg = self.cfg
            cfg_dict = cfg.to_dict()
            try:
                t0 = time.perf_counter()
                resp = self.worker.request(
                    "transcribe",
                    {"audio": self._audio_b64(pcm), "sample_rate": 16000},
                    config=cfg_dict,
                    timeout=300.0,
                )
                asr_ms = (time.perf_counter() - t0) * 1000.0
                raw = (resp.get("text") or "").strip()
                if raw and raw.strip(_PUNCT_ONLY):
                    # Wait for correction to finish before injecting; capsule only shows status.
                    self._emit("correcting", "")
                    t1 = time.perf_counter()
                    cresp = self.worker.request("correct", {"text": raw}, config=cfg_dict, timeout=60.0)
                    correct_ms = (time.perf_counter() - t1) * 1000.0
                    fixed = (cresp.get("text") or "").strip()
                    if not fixed:
                        fixed = apply_rules(raw, cfg)
                        if cfg.auto_punctuation and fixed:
                            fixed = apply_punctuation(fixed, cfg)
                    backend = str(cresp.get("backend") or "rules")
                    if fixed:
                        self._emit("injecting", "")
                        self._commit_phrase(sid, {
                            "text": fixed, "raw": raw, "backend": backend,
                            "device": str(resp.get("device") or ""),
                            "asr_ms": asr_ms, "correct_ms": correct_ms,
                        }, final_phrase=True)
                        logger.info(
                            "Final phrase [%s, asr %.0f ms, corr %.0f ms]: %r -> %r",
                            backend, asr_ms, correct_ms, raw, fixed,
                        )
            except Exception as exc:
                logger.warning("Final voice flush failed: %s", exc)
                with self._lock:
                    has_committed = bool(self._committed_text)
                if not has_committed:
                    self._emit("error", str(exc) or "处理失败")
                    self._end_inline()
                    self._flush_pending_config()
                    return
                fatal = str(exc)
        elif fatal is not None:
            with self._lock:
                has_committed = bool(self._committed_text)
            if not has_committed:
                self._emit("error", fatal or "处理失败")
                self._end_inline()
                self._flush_pending_config()
                return

        with self._lock:
            committed = self._committed_text
            raw_all = self._raw_text_all
            backend = self._last_backend
            device = self._last_device
            prev_clip = self._session_prev_clip
            clip_captured = self._session_clip_captured
            terminal = bool(self._session_terminal)
            app_name = self._session_app
            used_inline = bool(self._inline_session)
            used_capsule_inject = bool(self._session_used_capsule_inject)
        if not committed:
            self._emit("error", "未识别到内容" if had_speech else "未检测到语音")
            self._end_inline()
            self._flush_pending_config()
            return

        cfg = self.cfg
        if cfg.append_space or cfg.press_enter:
            self.injector.finish_keys(append_space=cfg.append_space, press_enter=cfg.press_enter)
        if cfg.restore_clipboard and used_capsule_inject and clip_captured and isinstance(prev_clip, str) and self._clipboard_restore is not None:
            threading.Thread(
                target=self._restore_clipboard_later, args=(prev_clip, 0.9),
                name="opendive-ime-cliprestore", daemon=True,
            ).start()

        now = time.monotonic()
        total_ms = (now - started_at) * 1000.0
        flush_ms = (now - t_final) * 1000.0
        with self._lock:
            self._history.append(HistoryItem(
                raw=raw_all, text=committed, backend=backend, total_ms=total_ms,
                kind="voice", timestamp=time.time(),
            ))
        preview = " ".join(committed.split())
        if len(preview) > 80:
            preview = preview[:79] + "…"
        meta = {
            "kind": "voice",
            "text": committed,
            "raw": raw_all,
            "backend": backend,
            "device": device,
            "total_ms": round(total_ms, 1),
            "flush_ms": round(flush_ms, 1),
            "terminal": terminal,
            "app": app_name,
            "reason": reason,
            "inline": used_inline,
        }
        self._emit("result", preview, meta)
        self._end_inline()
        self._flush_pending_config()

    def _restore_clipboard_later(self, text: str, delay_s: float) -> None:
        time.sleep(delay_s)
        if self._clipboard_restore is not None:
            try:
                self._clipboard_restore(text)
            except Exception:
                pass

    # ------------------------------------------------------------------- OCR
    def start_ocr(self, image_path: str) -> bool:
        """OCR an image file (clipboard PNG) and put ONLY the recognized text on the clipboard."""
        with self._lock:
            if self._listening or self._ocr_active or self._state in ACTIVE_STATES:
                return False
            self._ocr_active = True
            self._session += 1
            sid = self._session
        self._emit("ocr", "识别图片…")
        threading.Thread(target=self._ocr_worker, args=(image_path, sid), name="opendive-ime-ocr", daemon=True).start()
        return True

    def _ocr_worker(self, image_path: str, sid: int) -> None:
        t_start = time.perf_counter()
        try:
            cfg = self.cfg
            resp = self.worker.request(
                "ocr",
                {"image_path": image_path},
                config=cfg.to_dict(),
                timeout=300.0,
            )
            text = str(resp.get("text") or "").strip()
            if not text:
                self._emit("error", "未识别到文字")
                return
            preview = " ".join(text.split())
            if len(preview) > 80:
                preview = preview[:79] + "…"
            self._emit("copying", "")
            ok = False
            if self._clipboard_set is not None:
                try:
                    ok, _prev = self._clipboard_set(text)
                except Exception as exc:
                    logger.warning("OCR clipboard set failed: %s", exc)
                    ok = False
            if not ok:
                raise RuntimeError("无法写入剪贴板")
            total_ms = (time.perf_counter() - t_start) * 1000.0
            logger.info(
                "OCR (%s, %.0f ms, %s tiles): %d chars copied to clipboard",
                resp.get("device"), float(resp.get("latency_ms") or 0.0), resp.get("tiles"), len(text),
            )
            with self._lock:
                self._history.append(HistoryItem(
                    raw="", text=text, backend="ocr", total_ms=total_ms,
                    kind="ocr", timestamp=time.time(),
                ))
            meta = {
                "kind": "ocr",
                "text": text,
                "count": resp.get("count", 0),
                "ocr_ms": round(float(resp.get("latency_ms") or 0.0), 1),
                "total_ms": round(total_ms, 1),
                "device": resp.get("device"),
                "tiles": resp.get("tiles", 1),
                "copied": True,
            }
            self._emit("result", "", meta)
        except Exception as exc:
            logger.warning("OCR failed: %s", exc)
            self._emit("error", str(exc) or "OCR 失败")
        finally:
            with self._lock:
                self._ocr_active = False
            self._flush_pending_config()

    def stop(self) -> None:
        self.cancel_listening()
        self._stop_mic_safe()
        self.worker.stop()
        self.injector.close()
