"""Local SenseVoice-Small ASR on Intel Meteor Lake NPU (OpenVINO) with CPU fallback.

Key engineering trick for Intel NPU:
  SenseVoice-Small's ONNX export uses a dynamic `x_length` input that builds a
  data-dependent sequence mask (`Range(0, x_length)`), which fails vpux-compiler
  shape inference. By constant-folding `x_length = T_FIXED` (default 171 LFR frames
  ~= 10.26 s) before `compile_model(..., "NPU")` and slicing CTC logits back to the
  actual LFR frame count in Python, 100% of SenseVoice-Small compiles and runs
  natively on Intel AI Boost NPU (~320 ms per 10s window, 0% iGPU usage!).
"""

from __future__ import annotations

import logging
import re
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from opendive_ime.npu_env import _ensure_npu_driver_env

logger = logging.getLogger(__name__)

# Language & ITN IDs matching sherpa-onnx SenseVoiceSmall export
LANG_IDS: dict[str, int] = {
    "auto": 0,
    "zh": 3,
    "en": 4,
    "yue": 7,
    "ja": 11,
    "ko": 12,
    "nospeech": 13,
}
TEXT_NORM_WITH_ITN = 14
TEXT_NORM_WITHOUT_ITN = 15

_SPECIAL_TAG_RE = re.compile(r"<\|[^|]+\|>")


@dataclass(slots=True)
class AsrResult:
    text: str
    raw_tokens: str
    language: str
    device: str
    audio_duration_s: float
    infer_ms: float
    total_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "language": self.language,
            "device": self.device,
            "audio_duration_s": round(self.audio_duration_s, 2),
            "infer_ms": round(self.infer_ms, 1),
            "total_ms": round(self.total_ms, 1),
        }


# --- Pure-Python ONNX metadata_props parser (zero `onnx` dependency required) ---

def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _extract_onnx_metadata(onnx_path: Path) -> dict[str, str]:
    """Read `metadata_props` (field 14 of onnx.ModelProto) directly from the ONNX file."""
    data = onnx_path.read_bytes()
    n = len(data)
    pos = 0
    meta: dict[str, str] = {}
    while pos < n:
        tag, pos = _read_varint(data, pos)
        field_no = tag >> 3
        wire_type = tag & 0x7
        if wire_type == 0:  # varint
            _, pos = _read_varint(data, pos)
        elif wire_type == 1:  # 64-bit
            pos += 8
        elif wire_type == 2:  # length-delimited
            length, pos = _read_varint(data, pos)
            end = pos + length
            if field_no == 14:  # StringStringEntryProto metadata_props
                k = ""
                v = ""
                p2 = pos
                while p2 < end:
                    t2, p2 = _read_varint(data, p2)
                    f2 = t2 >> 3
                    w2 = t2 & 0x7
                    if w2 == 2:
                        l2, p2 = _read_varint(data, p2)
                        s = data[p2 : p2 + l2].decode("utf-8", errors="replace")
                        p2 += l2
                        if f2 == 1:
                            k = s
                        elif f2 == 2:
                            v = s
                    else:
                        break
                if k:
                    meta[k] = v
            pos = end
        elif wire_type == 5:  # 32-bit
            pos += 4
        else:
            break
    return meta


# --- Kaldi-compatible 80-dim log-mel Fbank + LFR(7,6) + CMVN in pure NumPy ---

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


def compute_sensevoice_features(
    pcm_float: np.ndarray,
    *,
    sample_rate: int = 16000,
    neg_mean: np.ndarray | None = None,
    inv_stddev: np.ndarray | None = None,
    lfr_m: int = 7,
    lfr_n: int = 6,
) -> np.ndarray:
    """Compute SenseVoice LFR+CMVN features of shape (T_lfr, 560) float32 from mono 16kHz PCM.

    Accepts pcm_float normalized in [-1.0, 1.0] (automatically scaled to int16 range
    [-32768, 32767] as required by sherpa-onnx `normalize_samples=0`).
    """
    sig = np.asarray(pcm_float, dtype=np.float32).reshape(-1)
    if sig.size < 400:
        sig = np.pad(sig, (0, 400 - sig.size))
    # sherpa-onnx SenseVoice expects samples in int16 scale [-32768, 32767]
    if np.max(np.abs(sig)) <= 2.0:
        sig = sig * 32768.0

    frame_len = 400  # 25ms @ 16kHz
    frame_shift = 160  # 10ms @ 16kHz
    n_fft = 512

    num_frames = 1 + (sig.size - frame_len) // frame_shift
    if num_frames <= 0:
        num_frames = 1
        sig = np.pad(sig, (0, frame_len - sig.size))

    idx = np.arange(frame_len)[None, :] + np.arange(num_frames)[:, None] * frame_shift
    frames = sig[idx].copy()

    # Remove DC offset per frame + Kaldi pre-emphasis (0.97)
    frames -= frames.mean(axis=1, keepdims=True)
    pre = np.empty_like(frames)
    pre[:, 0] = frames[:, 0] * (1.0 - 0.97)
    pre[:, 1:] = frames[:, 1:] - 0.97 * frames[:, :-1]

    # Hamming window (Kaldi povey/hamming)
    win = np.hamming(frame_len).astype(np.float32)
    pre *= win[None, :]

    spec = np.fft.rfft(pre, n=n_fft, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    mel_e = np.maximum(power @ _MEL_FB_80.T, 1e-10)
    fbank = np.log(mel_e).astype(np.float32)  # (T, 80)

    # Apply LFR (m=7, n=6) matching FunASR / sherpa-onnx
    t_in = fbank.shape[0]
    t_lfr = int(np.ceil(t_in / lfr_n))
    left_pad = np.repeat(fbank[0:1], (lfr_m - 1) // 2, axis=0)
    padded = np.vstack([left_pad, fbank])
    t_pad = padded.shape[0]

    lfr_feats = np.empty((t_lfr, 80 * lfr_m), dtype=np.float32)
    for i in range(t_lfr):
        start = i * lfr_n
        end = start + lfr_m
        if end <= t_pad:
            chunk = padded[start:end]
        else:
            pad_tail = np.repeat(padded[-1:], end - t_pad, axis=0)
            chunk = np.vstack([padded[start:], pad_tail])
        lfr_feats[i] = chunk.reshape(-1)

    if neg_mean is not None and inv_stddev is not None:
        lfr_feats = (lfr_feats + neg_mean[None, :]) * inv_stddev[None, :]
    return np.ascontiguousarray(lfr_feats, dtype=np.float32)


def load_wav_16k_mono(path: Path) -> np.ndarray:
    """Load a 16kHz 16-bit PCM WAV file into float32 [-1.0, 1.0]."""
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sr = wf.getframerate()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got sample width {sw}")
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    if sr != 16000:
        # Simple linear resample fallback
        n_out = int(round(arr.size * 16000.0 / sr))
        arr = np.interp(
            np.linspace(0.0, arr.size - 1, n_out),
            np.arange(arr.size),
            arr,
        ).astype(np.float32)
    return arr


class SenseVoiceNpuAsr:
    """Static-shape OpenVINO SenseVoice-Small ASR running natively on Intel NPU."""

    def __init__(
        self,
        *,
        model_dir: Path,
        preferred_device: str = "NPU",
        fallback_devices: list[str] | None = None,
        npu_lib_dir: str | None = None,
        cache_dir: Path | None = None,
        fixed_lfr_frames: int = 171,  # ~10.26s static window
        default_language: str = "auto",
        use_itn: bool = True,
    ) -> None:
        self._model_dir = Path(model_dir)
        self._model_path = self._model_dir / "model.int8.onnx"
        if not self._model_path.exists():
            alt = self._model_dir / "model.onnx"
            if alt.exists():
                self._model_path = alt
        self._tokens_path = self._model_dir / "tokens.txt"

        self._preferred_device = preferred_device
        self._fallback_devices = fallback_devices or [preferred_device, "CPU"]
        self._npu_lib_dir = npu_lib_dir
        self._cache_dir = cache_dir
        self._t_fixed = int(fixed_lfr_frames)
        self._default_language = default_language
        self._use_itn = use_itn

        self._lock = threading.Lock()
        self._tokens: list[str] = []
        self._neg_mean: np.ndarray | None = None
        self._inv_stddev: np.ndarray | None = None
        self._lfr_m = 7
        self._lfr_n = 6

        self._compiled: Any = None
        self._infer_req: Any = None
        self._active_device: str = "UNINITIALIZED"
        self._compile_ms: float | None = None

    @property
    def active_device(self) -> str:
        return self._active_device

    @property
    def is_available(self) -> bool:
        return self._model_path.is_file() and self._tokens_path.is_file()

    def _load_metadata_and_tokens(self) -> None:
        if not self._model_path.is_file():
            raise FileNotFoundError(f"SenseVoice ONNX not found: {self._model_path}")
        if not self._tokens_path.is_file():
            raise FileNotFoundError(f"SenseVoice tokens.txt not found: {self._tokens_path}")

        meta = _extract_onnx_metadata(self._model_path)
        if "neg_mean" in meta and "inv_stddev" in meta:
            self._neg_mean = np.array([float(x) for x in meta["neg_mean"].split(",")], dtype=np.float32)
            self._inv_stddev = np.array([float(x) for x in meta["inv_stddev"].split(",")], dtype=np.float32)
        if "lfr_window_size" in meta:
            self._lfr_m = int(meta["lfr_window_size"])
        if "lfr_window_shift" in meta:
            self._lfr_n = int(meta["lfr_window_shift"])

        tokens: list[str] = []
        for line in self._tokens_path.read_text(encoding="utf-8").splitlines():
            parts = line.rstrip("\n").split(" ")
            if len(parts) >= 2:
                tok = " ".join(parts[:-1])
                idx = int(parts[-1])
                if idx >= len(tokens):
                    tokens.extend([""] * (idx - len(tokens) + 1))
                tokens[idx] = tok
        self._tokens = tokens

    def initialize(self) -> dict[str, Any]:
        """Compile constant-folded static SenseVoice-Small onto Intel NPU (with CPU fallback)."""
        with self._lock:
            if self._infer_req is not None:
                return self.status()

            self._load_metadata_and_tokens()
            _ensure_npu_driver_env(self._npu_lib_dir)

            import openvino as ov
            import openvino.opset13 as ops

            core = ov.Core()
            if self._cache_dir is not None:
                self._cache_dir.mkdir(parents=True, exist_ok=True)
                core.set_property({"CACHE_DIR": str(self._cache_dir)})

            raw_model = core.read_model(str(self._model_path))
            # Constant-fold x_length = T_FIXED so Intel NPU vpux-compiler resolves 100% static shapes
            new_params = []
            for p in list(raw_model.get_parameters()):
                if p.get_friendly_name() == "x_length":
                    c = ops.constant(np.array([self._t_fixed], dtype=np.int32), ov.Type.i32)
                    p.output(0).replace(c.output(0))
                else:
                    new_params.append(p)

            static_model = ov.Model(raw_model.get_results(), new_params, "sensevoice_static_npu")
            static_model.reshape({"x": [1, self._t_fixed, 560], "language": [1], "text_norm": [1]})
            static_model.validate_nodes_and_infer_types()

            # Only try the configured device and CPU fallback; never initialize GPU unless configured.
            ordered: list[str] = []
            for d in [self._preferred_device, *self._fallback_devices, "CPU"]:
                if d and d not in ordered:
                    ordered.append(d)

            last_err: Exception | None = None
            for dev in ordered:
                t0 = time.perf_counter()
                try:
                    compiled = core.compile_model(static_model, dev)
                    self._compiled = compiled
                    self._infer_req = compiled.create_infer_request()
                    self._active_device = dev
                    self._compile_ms = (time.perf_counter() - t0) * 1000.0
                    logger.info(
                        "Compiled SenseVoice-Small on %s in %.1f ms (T_fixed=%d)",
                        dev,
                        self._compile_ms,
                        self._t_fixed,
                    )
                    return self.status()
                except Exception as exc:
                    logger.warning("SenseVoice compile failed on %s: %s", dev, exc)
                    last_err = exc

            raise RuntimeError(f"Failed to compile SenseVoice-Small on {ordered}: {last_err}")

    def _ctc_decode(self, logits_2d: np.ndarray) -> tuple[str, str]:
        """Greedy CTC decode skipping the 4 leading SenseVoice meta tokens."""
        # Meta prefix: [0]=lang, [1]=emotion, [2]=event, [3]=itn
        ids = np.argmax(logits_2d, axis=-1).tolist()
        meta_toks = [self._tokens[i] for i in ids[:4] if 0 <= i < len(self._tokens)]
        lang_tag = meta_toks[0] if meta_toks else ""

        prev = -1
        pieces: list[str] = []
        for idx in ids[4:]:
            if idx != prev and idx != 0:
                if 0 <= idx < len(self._tokens):
                    pieces.append(self._tokens[idx])
            prev = idx

        raw = "".join(pieces)
        text = raw.replace("\u2581", " ").strip()
        text = _SPECIAL_TAG_RE.sub("", text).strip()
        # Clean stray spaces around CJK punctuation
        text = re.sub(r"\s+([，。！？、；：,.!?;:])", r"\1", text)
        # Japanese/Chinese have no word spaces (SenseVoice sentencepiece tokens add them).
        if lang_tag and ("ja" in lang_tag.lower() or "zh" in lang_tag.lower() or "yue" in lang_tag.lower()):
            from opendive_ime.corrector import normalize_ja_spacing

            text = normalize_ja_spacing(text)
        return text, lang_tag

    def transcribe(
        self,
        pcm_float: np.ndarray,
        *,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> AsrResult:
        """Transcribe 16kHz mono audio on Intel NPU (chunks longer utterances automatically)."""
        t_start = time.perf_counter()
        if self._infer_req is None:
            self.initialize()

        duration_s = float(len(pcm_float)) / float(sample_rate)
        feats = compute_sensevoice_features(
            pcm_float,
            sample_rate=sample_rate,
            neg_mean=self._neg_mean,
            inv_stddev=self._inv_stddev,
            lfr_m=self._lfr_m,
            lfr_n=self._lfr_n,
        )

        lang_key = (language or self._default_language).lower()
        lang_id = np.array([LANG_IDS.get(lang_key, 0)], dtype=np.int32)
        tn_id = np.array([TEXT_NORM_WITH_ITN if self._use_itn else TEXT_NORM_WITHOUT_ITN], dtype=np.int32)

        total_lfr = feats.shape[0]
        chunks_text: list[str] = []
        detected_lang = lang_key
        infer_ms = 0.0

        with self._lock:
            if self._neg_mean is not None and self._inv_stddev is not None:
                sil_vec = (
                    (np.full((1, 560), -11.5, dtype=np.float32) + self._neg_mean[None, :])
                    * self._inv_stddev[None, :]
                )
            else:
                sil_vec = np.zeros((1, 560), dtype=np.float32)

            for offset in range(0, total_lfr, self._t_fixed):
                sub = feats[offset : offset + self._t_fixed]
                valid_len = sub.shape[0]
                if valid_len < self._t_fixed:
                    pad = np.repeat(sil_vec, self._t_fixed - valid_len, axis=0)
                    x_in = np.vstack([sub, pad])[None, ...]
                else:
                    x_in = sub[None, ...]

                t_inf = time.perf_counter()
                self._infer_req.infer({"x": x_in, "language": lang_id, "text_norm": tn_id})
                logits = np.asarray(self._infer_req.get_output_tensor(0).data, dtype=np.float32)[0]
                infer_ms += (time.perf_counter() - t_inf) * 1000.0

                # Slice strictly to the actual non-padded frames (+ 4 meta prefix frames)
                txt, ltag = self._ctc_decode(logits[: valid_len + 4])
                if txt:
                    chunks_text.append(txt)
                if ltag:
                    detected_lang = ltag.strip("<|>")

        final_text = " ".join(chunks_text).strip()
        total_ms = (time.perf_counter() - t_start) * 1000.0
        return AsrResult(
            text=final_text,
            raw_tokens=final_text,
            language=detected_lang,
            device=self._active_device,
            audio_duration_s=duration_s,
            infer_ms=infer_ms,
            total_ms=total_ms,
        )

    def unload(self) -> None:
        """Release the compiled NPU/GPU model so an idle process can free its memory."""
        with self._lock:
            self._infer_req = None
            self._compiled = None
            self._active_device = "UNINITIALIZED"
            self._compile_ms = None

    def status(self) -> dict[str, Any]:
        return {
            "available": self.is_available,
            "model_path": str(self._model_path),
            "active_device": self._active_device,
            "preferred_device": self._preferred_device,
            "fixed_lfr_frames": self._t_fixed,
            "compile_ms": round(self._compile_ms, 1) if self._compile_ms is not None else None,
            "cmvn_loaded": self._neg_mean is not None,
            "vocab_size": len(self._tokens),
        }
