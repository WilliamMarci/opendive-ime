"""Live caption engine: capture system/app/microphone audio, VAD-segment and stream ASR text."""

from __future__ import annotations

import base64
import logging
import queue
import re
import threading
import time
from collections import deque
from typing import Any, Callable

import numpy as np

from opendive_ime.audio import create_caption_stream, list_caption_sources
from opendive_ime.corrector import normalize_ja_spacing
from opendive_ime.speaker import OnlineSpeakerClusterer
from opendive_ime.translator import detect_source_nllb
from opendive_ime.translator_worker import TranslationWorkerClient
from opendive_ime.translations import speaker_label, speaker_prefix
from opendive_ime.vad import AdaptiveVoiceVad

logger = logging.getLogger(__name__)

# Each update contains [(line_id, text, speaker, translation), ...].
# speaker: 0 = unknown; translation: "" when disabled/not ready.
CaptionUpdate = Callable[[list[tuple[int, str, int, str]]], None]
StatusUpdate = Callable[[str], None]

_COMMA_BREAK = set("，,、；;：:")
_STOP_BREAK = set("。.．")
_KEEP_END = set("！？!?")
_ULTRA_SHORT_LEN = 3


def _compact_len(text: str) -> int:
    return len(re.sub(r"\s+", "", text))


def split_caption_segments(text: str) -> list[str]:
    s = " ".join(str(text or "").split())
    if not s:
        return []
    segs: list[str] = []
    buf = ""
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch in _KEEP_END:
            while i < n and s[i] in _KEEP_END:
                buf += s[i]
                i += 1
            core = re.sub(r"\s+", " ", buf).strip()
            if core:
                segs.append(core)
            buf = ""
            continue
        if ch in _STOP_BREAK:
            core = re.sub(r"\s+", " ", buf).strip()
            if core:
                segs.append(core)
            buf = ""
            i += 1
            while i < n and s[i] in _STOP_BREAK:
                i += 1
            continue
        if ch in _COMMA_BREAK:
            core = re.sub(r"\s+", " ", buf).strip()
            remaining = any(c not in " \t" + "".join(_COMMA_BREAK | _STOP_BREAK) for c in s[i + 1 :])
            if core and _compact_len(core) <= _ULTRA_SHORT_LEN and remaining:
                buf = core + " "
            else:
                if core:
                    segs.append(core)
                buf = ""
            i += 1
            while i < n and s[i] in _COMMA_BREAK:
                i += 1
            continue
        buf += ch
        i += 1
    core = re.sub(r"\s+", " ", buf).strip()
    if core:
        segs.append(core)
    out: list[str] = []
    jp_chars = r"\u3040-\u30ff\u31f0-\u31ff\uff65-\uff9f\u3400-\u4dbf\u4e00-\u9fff々〆ヵヶー"
    for seg in segs:
        seg = re.sub(r"\s+([！？!?])", r"\1", seg).strip()
        if re.search(r"[\u3040-\u30ff]", seg):
            seg = re.sub(rf"(?<=[{jp_chars}])\s+(?=[{jp_chars}])", "", seg)
        if seg:
            out.append(seg)
    return out


def format_caption_text(text: str) -> str:
    """Single-line representation useful for tests/diagnostics."""
    return " ".join(split_caption_segments(text))


def split_translation_parts(text: str, n: int) -> list[str] | None:
    """Try to align a translated sentence back to n source caption lines."""
    s = " ".join(str(text or "").split()).strip()
    if not s:
        return None
    if n <= 1:
        return [s]
    for breaks in ("，,、；;：:。.!！?？", "，,、；;：:", "，,。"):
        parts: list[str] = []
        buf = ""
        for ch in s:
            buf += ch
            if ch in breaks:
                if buf.strip():
                    parts.append(buf.strip())
                    buf = ""
        if buf.strip():
            parts.append(buf.strip())
        if len(parts) == n:
            return parts
    return None


class LiveCaptionEngine:
    """Continuously listens to a chosen audio source and emits subtitle lines."""

    def __init__(
        self,
        *,
        get_config: Callable[[], Any],
        worker: Any,
        on_update: CaptionUpdate,
        on_status: StatusUpdate | None = None,
    ) -> None:
        self._get_config = get_config
        self._worker = worker
        self._on_update = on_update
        self._on_status = on_status
        self._lock = threading.Lock()
        self._lines_lock = threading.RLock()
        self._running = False
        self._stream: Any = None
        self._thread: threading.Thread | None = None
        self._translate_thread: threading.Thread | None = None
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=240)
        # (line_id, text, speaker_id, translation)
        self._lines: deque[tuple[int, str, int, str]] = deque(maxlen=60)
        self._utterance_ids: list[int] = []
        self._line_seq = 0
        self._clusterer = OnlineSpeakerClusterer(max_speakers=4, threshold=0.55)
        self._diar_history: deque[tuple[float, list[int]]] = deque(maxlen=80)
        self._last_recluster = 0.0
        self._record_lock = threading.Lock()
        self._recording = False
        self._record_order: list[int] = []
        self._record_map: dict[int, tuple[str, int, str]] = {}
        self._translate_queue: queue.Queue[tuple[list[int], str, str] | None] = queue.Queue()
        self._trans_client: TranslationWorkerClient | None = None
        self._source_info: dict[str, str] = {}
        self._last_error: str | None = None
        self._stop_event = threading.Event()

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    @property
    def source_info(self) -> dict[str, str]:
        return dict(self._source_info)

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def start(self, cfg: Any | None = None) -> None:
        with self._lock:
            if self._running:
                return
        cfg = cfg or self._get_config()
        stream, info = create_caption_stream(cfg)
        self._source_info = dict(info or {})
        self._last_error = None
        self._stop_event.clear()
        with self._lines_lock:
            self._lines.clear()
            self._utterance_ids = []
            self._line_seq = 0
        self._clusterer = OnlineSpeakerClusterer(
            max_speakers=int(getattr(cfg, "speaker_max_speakers", 4)),
            threshold=float(getattr(cfg, "speaker_threshold", 0.55)),
        )
        self._diar_history.clear()
        self._last_recluster = time.monotonic()
        with self._record_lock:
            self._recording = False
            self._record_order = []
            self._record_map = {}
        with self._translate_queue.mutex:
            self._translate_queue.queue.clear()
        with self._queue.mutex:
            self._queue.queue.clear()
        stream.add_listener(self._on_audio)
        if not stream.start(timeout_s=4.0):
            err = (stream.status() or {}).get("last_error") or "无法打开音频源"
            try:
                stream.stop()
            except Exception:
                pass
            self._last_error = str(err)
            raise RuntimeError(str(err))
        with self._lock:
            self._stream = stream
            self._running = True
        self._thread = threading.Thread(target=self._process_loop, name="opendive-live-caption", daemon=True)
        self._thread.start()
        self._trans_client = TranslationWorkerClient()
        self._translate_thread = threading.Thread(
            target=self._translate_loop, name="opendive-live-caption-translate", daemon=True
        )
        self._translate_thread.start()
        try:
            if self._worker is not None and float(getattr(cfg, "model_idle_unload_s", 45.0)) > 0:
                self._worker.preload_async(cfg.to_dict())
            if bool(getattr(cfg, "translation_enabled", False)):
                self._trans_client.preload_async(cfg.to_dict())
        except Exception:
            pass
        logger.info("Live captions started (source=%s, label=%s)", info.get("mode"), info.get("label"))
        if self._on_status is not None:
            try:
                self._on_status("on")
            except Exception:
                pass
        self._emit()

    def stop(self) -> None:
        with self._lock:
            was_running = self._running
            self._running = False
            stream = self._stream
            self._stream = None
            thread = self._thread
            self._thread = None
            tthread = self._translate_thread
            self._translate_thread = None
        self._stop_event.set()
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
        try:
            self._translate_queue.put_nowait(None)
        except Exception:
            pass
        if thread is not None and thread.is_alive() and threading.current_thread() is not thread:
            thread.join(timeout=1.5)
        if tthread is not None and tthread.is_alive() and threading.current_thread() is not tthread:
            tthread.join(timeout=1.0)
        client = self._trans_client
        self._trans_client = None
        if client is not None:
            try:
                client.stop()
            except Exception:
                pass
        if was_running:
            logger.info("Live captions stopped")
        if self._on_status is not None and was_running:
            try:
                self._on_status("off")
            except Exception:
                pass

    def reload_config(self, cfg: Any, old_cfg: Any | None = None) -> None:
        if not self.is_running:
            return
        if old_cfg is not None and (
            cfg.live_caption_source_mode != old_cfg.live_caption_source_mode
            or cfg.live_caption_source_id != old_cfg.live_caption_source_id
            or cfg.live_caption_source_name != old_cfg.live_caption_source_name
        ):
            self.stop()
            try:
                self.start(cfg)
            except Exception as exc:
                self._last_error = str(exc)
                logger.warning("Live caption source restart failed: %s", exc)
            return
        if bool(getattr(cfg, "translation_enabled", False)):
            if self._trans_client is None:
                self._trans_client = TranslationWorkerClient()
            if old_cfg is not None and not bool(getattr(old_cfg, "translation_enabled", False)):
                self._trans_client.preload_async(cfg.to_dict())
        elif self._trans_client is not None:
            self._trans_client.stop()
            self._trans_client = None

    def translation_status(self) -> dict[str, Any]:
        cfg = self._get_config()
        if not bool(getattr(cfg, "translation_enabled", False)):
            return {"state": "disabled", "ready": False, "device": "OFF",
                    "model_dir": str(cfg.resolved_translation_model_dir()), "error": None}
        st = self._trans_client.last_status if self._trans_client is not None else None
        if st:
            return st
        return {"state": "unloaded", "ready": False, "device": "UNINITIALIZED",
                "model_dir": str(cfg.resolved_translation_model_dir()), "error": None}

    def _on_audio(self, chunk: np.ndarray) -> None:
        try:
            self._queue.put_nowait(chunk)
        except queue.Full:
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(chunk)
            except Exception:
                pass

    def _emit(self) -> None:
        if not self._running:
            return
        with self._lines_lock:
            lines = list(self._lines)
        try:
            self._on_update(lines)
        except Exception:
            logger.debug("Live caption update callback failed", exc_info=True)

    def _replace_lines(self, new_lines: deque[tuple[int, str, int, str]]) -> None:
        with self._lines_lock:
            self._lines = new_lines

    def _set_utterance_text(self, raw_text: str, *, final: bool = False) -> None:
        segs = split_caption_segments(raw_text)
        with self._lines_lock:
            old_ids = list(self._utterance_ids)
            dropped: set[int] = set()
            lines = list(self._lines)
            if len(segs) < len(old_ids):
                dropped = set(old_ids[len(segs):])
                lines = [x for x in lines if x[0] not in dropped]
                old_ids = old_ids[: len(segs)]
                self._utterance_ids = list(old_ids)
            old_count = len(old_ids)
            updates: dict[int, str] = {}
            for i, lid in enumerate(old_ids):
                if final or i == old_count - 1:
                    updates[lid] = segs[i]
            if updates:
                lines = [(k, updates.get(k, t), sp, tr_) for (k, t, sp, tr_) in lines]
            new_updates: dict[int, str] = {}
            for i in range(old_count, len(segs)):
                self._line_seq += 1
                lid = self._line_seq
                lines.append((lid, segs[i], 0, ""))
                self._utterance_ids.append(lid)
                new_updates[lid] = segs[i]
            self._lines = deque(lines, maxlen=60)
        changed = set(updates) | set(new_updates)
        self._record_touch(changed, dropped)

    def _embed_speaker(self, pcm: np.ndarray) -> np.ndarray | None:
        cfg = self._get_config()
        if not bool(getattr(cfg, "speaker_diarization_enabled", False)):
            return None
        if pcm.size < int(0.4 * 16000):
            return None
        try:
            b64 = base64.b64encode(np.ascontiguousarray(pcm, dtype="<f4").tobytes()).decode("ascii")
            resp = self._worker.request(
                "speaker_embed",
                {"audio": b64, "sample_rate": 16000},
                config=cfg.to_dict(),
                timeout=60.0,
            )
            emb = np.asarray(resp.get("embedding") or [], dtype=np.float32)
            if emb.size == 0:
                return None
            return emb
        except Exception as exc:
            logger.warning("Speaker embedding failed: %s", exc)
            return None

    def _maybe_recluster_speakers(self, cfg: Any) -> None:
        interval = float(getattr(cfg, "speaker_recluster_interval_s", 15.0))
        if interval <= 0.0:
            return
        now = time.monotonic()
        if now - self._last_recluster < interval:
            return
        self._last_recluster = now
        try:
            labels = self._clusterer.recluster()
        except Exception as exc:
            logger.warning("Speaker re-cluster failed: %s", exc)
            return
        if not labels:
            return
        self._apply_speaker_labels(labels)

    def _apply_speaker_labels(self, labels: list[int]) -> None:
        hist = list(self._diar_history)
        if not hist or not labels:
            return
        if len(labels) != len(hist):
            if len(labels) > len(hist):
                labels = labels[-len(hist):]
            else:
                labels = labels + [0] * (len(hist) - len(labels))
        id_to_spk: dict[int, int] = {}
        for (_ts, ids), spk in zip(hist, labels):
            for lid in ids:
                id_to_spk[lid] = int(spk)
        changed_ids: set[int] = set()
        with self._lines_lock:
            new_lines: list[tuple[int, str, int, str]] = []
            for k, t, sp, tr_ in self._lines:
                new_sp = id_to_spk.get(k, sp)
                if new_sp != sp:
                    changed_ids.add(k)
                new_lines.append((k, t, new_sp, tr_))
            if changed_ids:
                self._lines = deque(new_lines, maxlen=60)
        if changed_ids:
            self._record_touch(changed_ids)
            logger.info("Speaker labels refreshed: %d lines relabeled", len(changed_ids))

    def _apply_utterance_speaker(self, ids: list[int], speaker: int) -> None:
        if not speaker or not ids:
            return
        idset = set(ids)
        with self._lines_lock:
            self._lines = deque(
                ((k, t, speaker if k in idset else sp, tr_) for (k, t, sp, tr_) in self._lines),
                maxlen=60,
            )
        self._record_touch(idset)

    def _enqueue_translation_group(self, ids: list[int], text: str, lang: str) -> None:
        cfg = self._get_config()
        if not bool(getattr(cfg, "translation_enabled", False)) or not ids:
            return
        sentence = " ".join(str(text or "").split()).strip()
        if not sentence:
            return
        target = str(getattr(cfg, "translation_target_lang", "zho_Hans") or "zho_Hans")
        if detect_source_nllb(lang, sentence) == target:
            return
        try:
            self._translate_queue.put_nowait((list(ids), sentence, lang))
        except Exception:
            pass

    def _apply_group_translation(self, ids: list[int], translation: str) -> bool:
        trans = " ".join(str(translation or "").split()).strip()
        if not trans or not ids:
            return False
        parts = split_translation_parts(trans, len(ids))
        if parts is not None and len(parts) == len(ids):
            mapping = {lid: part for lid, part in zip(ids, parts)}
        else:
            # Fallback: keep the full sentence translation under the last source line.
            mapping = {ids[-1]: trans}
        with self._lines_lock:
            changed = False
            new_lines: list[tuple[int, str, int, str]] = []
            for k, t, sp, tr_ in self._lines:
                if k in mapping:
                    new_tr = mapping[k]
                    if new_tr != tr_:
                        changed = True
                    new_lines.append((k, t, sp, new_tr))
                else:
                    new_lines.append((k, t, sp, tr_))
            if changed:
                self._lines = deque(new_lines, maxlen=60)
        if changed:
            self._record_touch(set(mapping.keys()))
        return changed

    def _translate_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self._translate_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if item is None:
                break
            with self._lock:
                if not self._running:
                    break
            g_ids, g_text, g_lang = item
            cfg = self._get_config()
            if not bool(getattr(cfg, "translation_enabled", False)):
                continue
            target = str(getattr(cfg, "translation_target_lang", "zho_Hans") or "zho_Hans")
            # Batch complete sentences/utterances from the queue.
            batch: list[tuple[list[int], str, str]] = [(g_ids, g_text, g_lang)]
            stop_after = False
            while len(batch) < 8:
                try:
                    nxt = self._translate_queue.get_nowait()
                except queue.Empty:
                    break
                if nxt is None:
                    stop_after = True
                    break
                n_ids, n_text, n_lang = nxt
                cfg_now = self._get_config()
                if not bool(getattr(cfg_now, "translation_enabled", False)):
                    continue
                batch.append((n_ids, n_text, n_lang))
            groups: dict[str, list[int]] = {}
            for i, (_ids, _text, lang) in enumerate(batch):
                groups.setdefault(lang, []).append(i)
            outs: list[str] = [""] * len(batch)
            try:
                client = self._trans_client
                if client is None:
                    continue
                for lang, group_indices in groups.items():
                    texts = [batch[i][1] for i in group_indices]
                    resp = client.request(
                        "translate_batch",
                        {
                            "texts": texts,
                            "source_lang": lang,
                            "target_lang": target,
                        },
                        config=cfg.to_dict(),
                        timeout=240.0,
                    )
                    group_outs = [str(x or "") for x in (resp.get("texts") or [])]
                    for i, out in zip(group_indices, group_outs):
                        outs[i] = out
            except Exception as exc:
                logger.warning("Live caption translation failed: %s", exc)
                if stop_after:
                    break
                continue
            changed = False
            if self.is_running:
                for (b_ids, _b_text, _b_lang), out in zip(batch, outs):
                    out = " ".join(out.split()).strip()
                    if out and self._apply_group_translation(b_ids, out):
                        changed = True
            if changed:
                self._emit()
            if stop_after:
                break

    @property
    def is_recording(self) -> bool:
        with self._record_lock:
            return self._recording

    def start_recording(self) -> None:
        with self._record_lock:
            self._recording = True
            self._record_order = []
            self._record_map = {}

    def stop_recording(self) -> list[str]:
        cfg = self._get_config()
        lang = getattr(cfg, "ui_language", "zh")
        with self._record_lock:
            self._recording = False
            order = list(self._record_order)
            data = dict(self._record_map)
            self._record_order = []
            self._record_map = {}
        out: list[str] = []
        for lid in order:
            item = data.get(lid)
            if not item:
                continue
            text, speaker, translation = item
            if not text.strip():
                continue
            prefix = ""
            if speaker:
                prefix = speaker_prefix(lang, speaker)
            out.append(prefix + text)
            if translation.strip():
                out.append(translation.strip())
        return out

    def _record_touch(self, ids: set[int] | None = None, removed: set[int] | None = None) -> None:
        with self._record_lock:
            if not self._recording:
                return
            if removed:
                self._record_order = [i for i in self._record_order if i not in removed]
                for lid in removed:
                    self._record_map.pop(lid, None)
            ids = ids or set()
            if not ids:
                return
            with self._lines_lock:
                data = {k: (t, sp, tr_) for (k, t, sp, tr_) in self._lines if k in ids}
            for lid in ids:
                if lid not in data:
                    continue
                if lid not in self._record_map:
                    self._record_order.append(lid)
                self._record_map[lid] = data[lid]

    def _transcribe(self, pcm: np.ndarray) -> tuple[str, str]:
        cfg = self._get_config()
        if pcm.size < int(0.25 * 16000):
            return "", ""
        b64 = base64.b64encode(np.ascontiguousarray(pcm, dtype="<f4").tobytes()).decode("ascii")
        resp = self._worker.request(
            "transcribe",
            {"audio": b64, "sample_rate": 16000},
            config=cfg.to_dict(),
            timeout=120.0,
        )
        text = " ".join(str(resp.get("text") or "").split())
        text = normalize_ja_spacing(text)
        lang = str(resp.get("language") or "")
        return text, lang

    def _process_loop(self) -> None:
        cfg = self._get_config()
        vad = AdaptiveVoiceVad(
            sample_rate=16000,
            chunk_ms=30,
            min_speech_ms=180,
            silence_hangover_ms=650,
            pre_roll_ms=300,
            max_utterance_s=12.0,
            energy_margin=2.0,
            min_rms_floor=max(0.001, min(0.02, float(cfg.vad_min_rms))),
        )
        pre_roll: deque[np.ndarray] = deque(maxlen=12)
        capturing = False
        seg_chunks: list[np.ndarray] = []
        last_partial_at = 0.0
        partial_interval = 0.55

        def concat_snapshot(max_s: float = 9.5) -> np.ndarray:
            if not seg_chunks:
                return np.empty(0, dtype=np.float32)
            pcm = np.concatenate(seg_chunks).astype(np.float32, copy=False)
            limit = int(max_s * 16000)
            if pcm.size > limit:
                pcm = pcm[-limit:]
            return pcm

        while not self._stop_event.is_set():
            with self._lock:
                if not self._running:
                    break
            try:
                chunk = self._queue.get(timeout=0.12)
            except queue.Empty:
                stream = self._stream
                if stream is not None and not self._stop_event.is_set() and not stream.is_running:
                    self._last_error = (stream.status() or {}).get("last_error") or "音频源已断开"
                    logger.warning("Live caption audio source ended: %s", self._last_error)
                    if self._on_status is not None:
                        try:
                            self._on_status("error")
                        except Exception:
                            pass
                    break
                continue
            if chunk.size == 0:
                continue

            if not capturing:
                pre_roll.append(chunk)
                try:
                    ev = vad.process_chunk(chunk)
                except Exception as exc:
                    logger.debug("Live caption VAD error: %s", exc)
                    ev = None
                if ev is not None and ev.kind == "speech_start":
                    capturing = True
                    seg_chunks = list(pre_roll)
                    pre_roll.clear()
                    self._utterance_ids = []
                    last_partial_at = time.monotonic()
                continue

            seg_chunks.append(chunk)
            try:
                ev = vad.process_chunk(chunk)
            except Exception as exc:
                logger.debug("Live caption VAD error: %s", exc)
                ev = None
            if ev is not None and ev.kind == "speech_end":
                pcm = ev.audio if isinstance(ev.audio, np.ndarray) else concat_snapshot(60.0)
                capturing = False
                seg_chunks = []
                pre_roll.clear()
                try:
                    vad.reset()
                except Exception:
                    pass
                try:
                    text, lang = self._transcribe(pcm)
                except Exception as exc:
                    logger.warning("Live caption ASR failed: %s", exc)
                    self._last_error = str(exc)
                    text, lang = "", ""
                if text:
                    raw_sentence = text
                    self._set_utterance_text(text, final=True)
                    final_ids = list(self._utterance_ids)
                    cur_cfg = self._get_config()
                    if final_ids and bool(getattr(cur_cfg, "speaker_diarization_enabled", False)):
                        emb = self._embed_speaker(pcm)
                        if emb is not None:
                            now_ts = time.time()
                            window_s = float(getattr(cur_cfg, "speaker_window_s", 120.0))
                            pruned = False
                            if window_s > 0.0:
                                cutoff = now_ts - window_s
                                while self._diar_history and self._diar_history[0][0] < cutoff:
                                    self._diar_history.popleft()
                                    pruned = True
                                if self._clusterer.prune_older_than(cutoff):
                                    pruned = True
                            self._clusterer.max_speakers = max(1, int(getattr(cur_cfg, "speaker_max_speakers", 4)))
                            self._clusterer.threshold = float(getattr(cur_cfg, "speaker_threshold", 0.55))
                            if pruned:
                                self._last_recluster = time.monotonic()
                                try:
                                    self._apply_speaker_labels(self._clusterer.recluster())
                                except Exception:
                                    pass
                            speaker = int(self._clusterer.assign(emb, timestamp=now_ts))
                            self._diar_history.append((now_ts, list(final_ids)))
                            if speaker:
                                self._apply_utterance_speaker(final_ids, speaker)
                            self._maybe_recluster_speakers(cur_cfg)
                    if final_ids and bool(getattr(cur_cfg, "translation_enabled", False)):
                        # Translate the complete utterance/sentence once (with punctuation
                        # and context), then align the translation back to caption lines.
                        self._enqueue_translation_group(final_ids, raw_sentence, lang)
                self._utterance_ids = []
                self._emit()
                continue
            now = time.monotonic()
            if now - last_partial_at >= partial_interval:
                last_partial_at = now
                pcm = concat_snapshot(9.5)
                if pcm.size >= int(0.6 * 16000):
                    try:
                        text, _lang = self._transcribe(pcm)
                    except Exception as exc:
                        logger.warning("Live caption partial ASR failed: %s", exc)
                        text = ""
                    if text:
                        self._set_utterance_text(text)
                        self._emit()


def caption_sources_summary() -> dict[str, Any]:
    """Small helper for diagnostics/doctor."""
    info = list_caption_sources()
    return {
        "apps": len(info.get("apps") or []),
        "mics": len(info.get("mics") or []),
        "default_sink": (info.get("default_sink") or {}).get("label", ""),
        "pw_record": info.get("has_pw_record", False),
    }
