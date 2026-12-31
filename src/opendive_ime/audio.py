"""PipeWire / PulseAudio 16kHz mono microphone capture via GStreamer."""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable

import numpy as np

logger = logging.getLogger(__name__)


class PipeWireMicStream:
    """Low-latency 16kHz mono S16LE -> float32 microphone stream using GStreamer + PipeWire.

    Automatically uses `pulsesrc` (PipeWire-Pulse, which honors GNOME's default
    microphone & echo-cancel source seamlessly) with fallback to `pipewiresrc`.
    """

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        chunk_ms: int = 30,
        device: str | None = None,
    ) -> None:
        self._sample_rate = int(sample_rate)
        self._chunk_samples = int(self._sample_rate * chunk_ms / 1000)
        self._device = device

        self._lock = threading.Lock()
        self._running = False
        self._callbacks: list[Callable[[np.ndarray], None]] = []
        self._thread: threading.Thread | None = None
        self._loop: Any = None
        self._pipeline: Any = None
        self._pending = np.empty(0, dtype=np.float32)
        self._last_error: str | None = None
        self._ready = threading.Event()

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def add_listener(self, cb: Callable[[np.ndarray], None]) -> None:
        with self._lock:
            if cb not in self._callbacks:
                self._callbacks.append(cb)

    def remove_listener(self, cb: Callable[[np.ndarray], None]) -> None:
        with self._lock:
            if cb in self._callbacks:
                self._callbacks.remove(cb)

    def start(self, timeout_s: float = 5.0) -> bool:
        with self._lock:
            if self._running:
                return True
        self._ready.clear()
        self._last_error = None
        self._thread = threading.Thread(target=self._run, name="opendive-mic", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=timeout_s)
        return self.is_running

    def stop(self) -> None:
        with self._lock:
            self._running = False
            pipeline = self._pipeline
            loop = self._loop
            self._pipeline = None
        if pipeline is not None:
            try:
                import gi

                gi.require_version("Gst", "1.0")
                from gi.repository import Gst

                pipeline.set_state(Gst.State.NULL)
            except Exception:
                pass
        if loop is not None:
            try:
                loop.quit()
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=2.0)
        self._thread = None

    def _run(self) -> None:
        try:
            import gi

            gi.require_version("GLib", "2.0")
            gi.require_version("Gst", "1.0")
            from gi.repository import GLib, Gst

            Gst.init(None)
            self._loop = GLib.MainLoop()

            src_name = "pulsesrc" if Gst.ElementFactory.find("pulsesrc") else "pipewiresrc"
            dev_arg = f' device="{self._device}"' if self._device and src_name == "pulsesrc" else ""
            pipe_desc = (
                f"{src_name}{dev_arg} ! audioconvert ! audioresample ! "
                f"audio/x-raw,format=S16LE,channels=1,rate={self._sample_rate} ! "
                f"appsink name=asink emit-signals=true max-buffers=8 drop=true sync=false"
            )
            pipeline = Gst.parse_launch(pipe_desc)
            sink = pipeline.get_by_name("asink")
            sink.connect("new-sample", self._on_sample, Gst)

            self._pipeline = pipeline
            ret = pipeline.set_state(Gst.State.PLAYING)
            if ret == Gst.StateChangeReturn.FAILURE:
                raise RuntimeError(f"Failed to start GStreamer audio pipeline ({src_name})")

            with self._lock:
                self._running = True
            self._ready.set()
            logger.info("PipeWire microphone stream started (%s, %d Hz)", src_name, self._sample_rate)
            self._loop.run()
        except Exception as exc:
            logger.warning("Microphone stream error: %s", exc)
            with self._lock:
                self._running = False
                self._last_error = str(exc)
            self._ready.set()

    def _on_sample(self, sink: Any, Gst: Any) -> Any:
        sample = sink.emit("pull-sample")
        if sample is None:
            return Gst.FlowReturn.OK
        buf = sample.get_buffer()
        ok, info = buf.map(Gst.MapFlags.READ)
        if not ok:
            return Gst.FlowReturn.OK
        try:
            samples = np.frombuffer(bytes(info.data), dtype=np.int16).astype(np.float32) / 32768.0
        finally:
            buf.unmap(info)

        if samples.size == 0:
            return Gst.FlowReturn.OK

        with self._lock:
            self._pending = np.concatenate([self._pending, samples])
            callbacks = list(self._callbacks)
            chunks: list[np.ndarray] = []
            while self._pending.size >= self._chunk_samples:
                chunks.append(self._pending[: self._chunk_samples].copy())
                self._pending = self._pending[self._chunk_samples :]

        for ch in chunks:
            for cb in callbacks:
                try:
                    cb(ch)
                except Exception as exc:
                    logger.debug("Mic listener error: %s", exc)
        return Gst.FlowReturn.OK

    def status(self) -> dict[str, Any]:
        return {
            "running": self.is_running,
            "sample_rate": self._sample_rate,
            "device": self._device,
            "last_error": self._last_error,
        }
