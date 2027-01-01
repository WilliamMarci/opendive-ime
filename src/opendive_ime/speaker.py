"""Lightweight online speaker verification / clustering (CAM++ ONNX via OpenVINO)."""

from __future__ import annotations

import logging
import math
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Model needs at least ~400 feature frames due to its temporal average pooling.
_MIN_FRAMES = 400
_MAX_FRAMES = 1200


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray:
    return 1127.0 * np.log1p(np.asarray(hz, dtype=np.float64) / 700.0)


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray:
    return 700.0 * np.expm1(np.asarray(mel, dtype=np.float64) / 1127.0)


def _build_mel_filterbank(
    sample_rate: int = 16000,
    n_fft: int = 512,
    n_mels: int = 80,
    low_freq: float = 20.0,
    high_freq: float = 8000.0,
) -> np.ndarray:
    low_mel = float(_hz_to_mel(low_freq))
    high_mel = float(_hz_to_mel(high_freq))
    mel_pts = np.linspace(low_mel, high_mel, n_mels + 2)
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_fft // 2 + 1)
    fft_mels = _hz_to_mel(fft_freqs)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(n_mels):
        left, center, right = mel_pts[m], mel_pts[m + 1], mel_pts[m + 2]
        up = (fft_mels - left) / max(1e-12, center - left)
        down = (right - fft_mels) / max(1e-12, right - center)
        fb[m] = np.maximum(0.0, np.minimum(up, down)).astype(np.float32)
    return fb


_MEL_FB_80 = _build_mel_filterbank()


def compute_fbank80(pcm: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """Kaldi-style 80-dim log-mel filterbank features for 3D-Speaker CAM++ models."""
    sig = np.asarray(pcm, dtype=np.float32).reshape(-1)
    if sig.size == 0:
        sig = np.zeros(1600, dtype=np.float32)
    if sample_rate != 16000:
        n_out = max(1, int(round(sig.size * 16000.0 / sample_rate)))
        sig = np.interp(np.linspace(0, sig.size - 1, n_out), np.arange(sig.size), sig).astype(np.float32)
    frame_len = 400  # 25ms
    frame_shift = 160  # 10ms
    n_fft = 512
    if sig.size < frame_len:
        sig = np.pad(sig, (0, frame_len - sig.size))
    num_frames = 1 + (sig.size - frame_len) // frame_shift
    idx = np.arange(frame_len)[None, :] + np.arange(num_frames)[:, None] * frame_shift
    frames = sig[idx].copy()
    frames -= frames.mean(axis=1, keepdims=True)
    pre = np.empty_like(frames)
    pre[:, 0] = frames[:, 0] * (1.0 - 0.97)
    pre[:, 1:] = frames[:, 1:] - 0.97 * frames[:, :-1]
    n = np.arange(frame_len, dtype=np.float32)
    # Kaldi "povey" window
    win = np.power(np.maximum(0.0, 0.5 - 0.5 * np.cos(2.0 * np.pi * n / max(1, frame_len - 1))), 0.85)
    pre *= win[None, :]
    spec = np.fft.rfft(pre, n=n_fft, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    mel_e = np.maximum(power @ _MEL_FB_80.T, 1e-10)
    return np.log(mel_e).astype(np.float32)


class OnlineSpeakerClusterer:
    """Online cosine-similarity clustering with periodic full-history re-clustering."""

    def __init__(
        self, *, max_speakers: int = 4, threshold: float = 0.55, max_history: int = 80
    ) -> None:
        self.max_speakers = max(1, int(max_speakers))
        self.threshold = float(threshold)
        self.max_history = max(4, int(max_history))
        self._means: list[np.ndarray] = []
        self._counts: list[int] = []
        self._embeddings: list[np.ndarray] = []
        self._times: list[float] = []
        self._labels: list[int] = []

    def reset(self) -> None:
        self._means = []
        self._counts = []
        self._embeddings = []
        self._times = []
        self._labels = []

    @staticmethod
    def _norm(v: np.ndarray) -> np.ndarray:
        arr = np.asarray(v, dtype=np.float32).reshape(-1)
        n = float(np.linalg.norm(arr))
        if n > 1e-8:
            arr = arr / n
        return arr

    def prune_older_than(self, cutoff_ts: float) -> bool:
        """Drop embeddings older than cutoff_ts (sliding time window)."""
        if not self._times:
            return False
        keep = [i for i, t in enumerate(self._times) if t >= cutoff_ts]
        if len(keep) == len(self._embeddings):
            return False
        self._embeddings = [self._embeddings[i] for i in keep]
        self._times = [self._times[i] for i in keep]
        self._labels = [self._labels[i] for i in keep] if len(self._labels) == len(keep) else []
        return True

    def assign(self, embedding: np.ndarray, timestamp: float | None = None) -> int:
        """Add an embedding and return its provisional 1-based speaker id."""
        import time as _time

        emb = self._norm(embedding)
        if emb.size == 0:
            return 1
        self._embeddings.append(emb)
        self._times.append(_time.time() if timestamp is None else float(timestamp))
        if len(self._embeddings) > self.max_history:
            self._embeddings.pop(0)
            self._times.pop(0)
            if self._labels:
                self._labels.pop(0)
        best_idx = -1
        best_sim = -1.0
        for i, mean in enumerate(self._means):
            sim = float(np.dot(mean, emb))
            if sim > best_sim:
                best_sim = sim
                best_idx = i
        if best_idx >= 0 and (best_sim >= self.threshold or len(self._means) >= self.max_speakers):
            idx = best_idx
        else:
            idx = len(self._means)
            self._means.append(emb.copy())
            self._counts.append(1)
            self._labels.append(idx + 1)
            return idx + 1
        cnt = self._counts[idx]
        mean = self._means[idx] * cnt + emb
        self._means[idx] = self._norm(mean)
        self._counts[idx] = cnt + 1
        self._labels.append(idx + 1)
        return idx + 1

    def recluster(self) -> list[int]:
        """Re-cluster all stored embeddings; return 1-based ids aligned with history."""
        embs = list(self._embeddings)
        n = len(embs)
        if n == 0:
            self._means = []
            self._counts = []
            return []
        labels: list[int] = []
        means: list[np.ndarray] = []
        counts: list[int] = []
        for e in embs:
            sims = [float(np.dot(m, e)) for m in means]
            if sims:
                best = int(np.argmax(sims))
                if sims[best] >= self.threshold or len(means) >= self.max_speakers:
                    labels.append(best)
                    cnt = counts[best]
                    means[best] = self._norm(means[best] * cnt + e)
                    counts[best] = cnt + 1
                    continue
            labels.append(len(means))
            means.append(e.copy())
            counts.append(1)
        # A couple of cosine k-means refinement passes.
        for _ in range(2):
            k = len(means)
            sums = [np.zeros_like(embs[0]) for _ in range(k)]
            cnts = [0] * k
            for e, lab in zip(embs, labels):
                sums[lab] += e
                cnts[lab] += 1
            new_means = [self._norm(s) if c > 0 else means[i] for i, (s, c) in enumerate(zip(sums, cnts))]
            new_labels: list[int] = []
            for e in embs:
                sims = [float(np.dot(m, e)) for m in new_means]
                best = int(np.argmax(sims))
                if sims[best] >= self.threshold or len(new_means) >= self.max_speakers:
                    new_labels.append(best)
                else:
                    new_means.append(e.copy())
                    new_labels.append(len(new_means) - 1)
            means = new_means
            labels = new_labels
        # Renumber by first appearance so labels stay stable and chronological.
        remap: dict[int, int] = {}
        out: list[int] = []
        for lab in labels:
            if lab not in remap:
                remap[lab] = len(remap) + 1
            out.append(remap[lab])
        k = len(remap)
        sums = [np.zeros_like(embs[0]) for _ in range(k)]
        cnts = [0] * k
        for e, spk in zip(embs, out):
            sums[spk - 1] += e
            cnts[spk - 1] += 1
        self._means = [self._norm(s) if c else s for s, c in zip(sums, cnts)]
        self._counts = cnts
        self._labels = list(out)
        return out


class SpeakerEmbeddingEngine:
    """CAM++ 16k speaker embedding extractor running on OpenVINO (CPU default)."""

    def __init__(
        self,
        *,
        model_dir: Path,
        device: str = "CPU",
        cache_dir: Path | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.device = (device or "CPU").strip().upper()
        self.cache_dir = cache_dir
        self._lock = threading.Lock()
        self._req: Any = None
        self._compiled: Any = None
        self.model_path: Path | None = None
        self.active_device = "UNINITIALIZED"
        self.state = "unloaded"
        self.error: str | None = None
        self.compile_ms: float | None = None

    def _find_model(self) -> Path | None:
        if not self.model_dir.is_dir():
            return None
        for name in ("campplus.onnx", "model.onnx", "model_int8.onnx"):
            p = self.model_dir / name
            if p.is_file():
                return p
        return None

    @property
    def is_available(self) -> bool:
        return self._find_model() is not None

    def initialize(self) -> dict[str, Any]:
        with self._lock:
            if self._req is not None:
                return self.status()
            self.state = "loading"
            try:
                self.model_path = self._find_model()
                if self.model_path is None:
                    raise FileNotFoundError(f"未找到声纹模型 campplus.onnx（目录：{self.model_dir}）")
                import openvino as ov

                core = ov.Core()
                model = core.read_model(str(self.model_path))
                avail = list(core.available_devices)
                ordered: list[str] = []
                for dev in (self.device, "CPU"):
                    if dev in avail and dev not in ordered:
                        ordered.append(dev)
                last_err: Exception | None = None
                for dev in ordered:
                    t0 = time.perf_counter()
                    try:
                        compiled = core.compile_model(model, dev)
                        self._compiled = compiled
                        self._req = compiled.create_infer_request()
                        self.active_device = dev
                        self.compile_ms = (time.perf_counter() - t0) * 1000.0
                        break
                    except Exception as exc:
                        last_err = exc
                        logger.warning("Speaker embedding compile failed on %s: %s", dev, exc)
                if self._req is None:
                    raise RuntimeError(f"声纹模型编译失败：{last_err}")
                self.state = "ready"
                self.error = None
                logger.info("Speaker embedding model ready on %s in %.0f ms (%s)",
                            self.active_device, self.compile_ms or 0.0, self.model_path)
            except Exception as exc:
                self._req = None
                self._compiled = None
                self.state = "error"
                self.error = str(exc)
                logger.warning("Speaker embedding unavailable: %s", exc)
            return self.status()

    def embed(self, pcm: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        if self._req is None:
            self.initialize()
        if self._req is None:
            raise RuntimeError(self.error or "声纹模型不可用")
        feats = compute_fbank80(pcm, sample_rate)
        t = feats.shape[0]
        if t < _MIN_FRAMES:
            reps = int(math.ceil(_MIN_FRAMES / max(1, t)))
            feats = np.tile(feats, (reps, 1))[:_MIN_FRAMES]
        elif t > _MAX_FRAMES:
            feats = feats[:_MAX_FRAMES]
        x = np.ascontiguousarray(feats[None, :, :], dtype=np.float32)
        with self._lock:
            self._req.infer({"x": x})
            out = np.asarray(self._req.get_output_tensor(0).data, dtype=np.float32).reshape(-1)
        n = float(np.linalg.norm(out))
        if n > 1e-8:
            out = out / n
        return out

    def unload(self) -> None:
        with self._lock:
            self._req = None
            self._compiled = None
            self.state = "unloaded"
            self.active_device = "UNINITIALIZED"

    def status(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "ready": self.state == "ready",
            "available": self.is_available,
            "device": self.active_device,
            "model_dir": str(self.model_dir),
            "model_path": str(self.model_path or self._find_model() or ""),
            "compile_ms": round(self.compile_ms, 1) if self.compile_ms is not None else None,
            "error": self.error,
        }
