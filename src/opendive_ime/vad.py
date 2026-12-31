"""Lightweight adaptive Voice Activity Detector (VAD) for Duplex mode & barge-in."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class VadEvent:
    kind: str  # "speech_start" | "speech_end"
    audio: np.ndarray | None = None
    rms_db: float = -60.0


class AdaptiveVoiceVad:
    """Ultra-light (<0.1ms/frame) adaptive energy + ZCR VAD with pre-roll & hangover.

    Designed to run continuously in Duplex mode with negligible CPU cost while
    filtering short mechanical keyboard clicks (<120ms) as in openSkydive's voice_overlap.
    """

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        chunk_ms: int = 30,
        min_speech_ms: int = 180,
        silence_hangover_ms: int = 650,
        pre_roll_ms: int = 240,
        max_utterance_s: float = 12.0,
        energy_margin: float = 3.2,
        min_rms_floor: float = 0.012,
    ) -> None:
        self._sr = sample_rate
        self._chunk_ms = chunk_ms
        self._min_speech_frames = max(2, int(round(min_speech_ms / chunk_ms)))
        self._hangover_frames = max(4, int(round(silence_hangover_ms / chunk_ms)))
        self._max_frames = max(20, int(round(max_utterance_s * 1000.0 / chunk_ms)))
        self._energy_margin = energy_margin
        self._min_rms_floor = min_rms_floor

        pre_roll_frames = max(2, int(round(pre_roll_ms / chunk_ms)))
        self._pre_roll: deque[np.ndarray] = deque(maxlen=pre_roll_frames)
        self._noise_rms: float = min_rms_floor * 0.6

        self._in_speech = False
        self._speech_streak = 0
        self._silence_streak = 0
        self._speech_buf: list[np.ndarray] = []

    def reset(self) -> None:
        self._pre_roll.clear()
        self._in_speech = False
        self._speech_streak = 0
        self._silence_streak = 0
        self._speech_buf.clear()

    def process_chunk(self, chunk: np.ndarray) -> VadEvent | None:
        """Feed one 30ms float32 mono chunk; emits `speech_start` or `speech_end`."""
        rms = float(np.sqrt(np.mean(chunk * chunk) + 1e-12))
        rms_db = float(20.0 * np.log10(max(rms, 1e-6)))
        # Zero-crossing rate helps separate speech from steady low-frequency hum
        zcr = float(np.mean(np.abs(np.diff(np.signbit(chunk)))))
        threshold = max(self._min_rms_floor, self._noise_rms * self._energy_margin)
        is_voiced = rms >= threshold and 0.01 <= zcr <= 0.45

        if not self._in_speech:
            self._pre_roll.append(chunk)
            if is_voiced:
                self._speech_streak += 1
                if self._speech_streak >= self._min_speech_frames:
                    self._in_speech = True
                    self._silence_streak = 0
                    self._speech_buf = list(self._pre_roll)
                    self._pre_roll.clear()
                    return VadEvent(kind="speech_start", rms_db=rms_db)
            else:
                self._speech_streak = 0
                # Slow EMA noise floor adaptation during silence
                self._noise_rms = 0.96 * self._noise_rms + 0.04 * min(rms, 0.04)
            return None

        # Currently inside an utterance
        self._speech_buf.append(chunk)
        if is_voiced:
            self._silence_streak = 0
        else:
            self._silence_streak += 1

        if self._silence_streak >= self._hangover_frames or len(self._speech_buf) >= self._max_frames:
            audio = np.concatenate(self._speech_buf) if self._speech_buf else np.empty(0, dtype=np.float32)
            self._in_speech = False
            self._speech_streak = 0
            self._silence_streak = 0
            self._speech_buf.clear()
            return VadEvent(kind="speech_end", audio=audio, rms_db=rms_db)

        return None
