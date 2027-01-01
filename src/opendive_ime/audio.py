"""PipeWire / PulseAudio 16kHz mono microphone capture via GStreamer."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import threading
from typing import Any, Callable

import numpy as np

logger = logging.getLogger(__name__)


def list_caption_sources() -> dict[str, Any]:
    """Enumerate selectable live-caption sources: apps currently playing audio + microphones."""
    apps: list[dict[str, str]] = []
    mics: list[dict[str, str]] = []
    sinks: list[dict[str, str]] = []
    sees_target = False
    try:
        raw = subprocess.check_output(["pw-dump"], text=True, timeout=2.5, stderr=subprocess.DEVNULL)
        data = json.loads(raw)
    except Exception as exc:
        logger.debug("pw-dump unavailable: %s", exc)
        data = []
    for obj in data if isinstance(data, list) else []:
        if obj.get("type") != "PipeWire:Interface:Node":
            continue
        info = obj.get("info") or {}
        props = info.get("props") or {}
        mc = str(props.get("media.class") or "")
        target = str(props.get("object.serial") or obj.get("id") or "")
        node_name = str(props.get("node.name") or "")
        desc = str(props.get("node.description") or node_name)
        if not target:
            continue
        if mc == "Audio/Sink":
            sinks.append({"id": node_name, "name": desc, "label": desc, "target": target})
        elif mc.startswith("Audio/Source"):
            low = node_name.lower()
            if "monitor" in low or low.startswith("auto_null"):
                continue
            if node_name:
                mics.append({"id": node_name, "name": desc, "label": desc, "target": target})
        elif mc == "Stream/Output/Audio":
            sees_target = True
            app = str(
                props.get("application.name")
                or props.get("application.process.binary")
                or props.get("node.name")
                or "应用"
            )
            media = str(props.get("media.name") or "")
            label = f"{app} — {media}" if media and media not in ("playback", app) else app
            apps.append({
                "id": target,
                "name": label,
                "label": label,
                "app": app,
                "target": target,
                "node_name": node_name,
            })
    default_sink: dict[str, str] | None = None
    try:
        default_name = subprocess.check_output(
            ["pactl", "get-default-sink"], text=True, timeout=1.5, stderr=subprocess.DEVNULL
        ).strip()
        for s in sinks:
            if s["id"] == default_name:
                default_sink = s
                break
    except Exception:
        default_name = ""
    if default_sink is None and sinks:
        # Prefer an actual ALSA sink over a virtual one if the default cannot be resolved.
        default_sink = sinks[0]
    # Stable ordering for the settings dropdown.
    apps.sort(key=lambda x: x["label"].lower())
    mics.sort(key=lambda x: x["label"].lower())
    return {
        "apps": apps,
        "mics": mics,
        "default_sink": default_sink,
        "has_pw_record": bool(shutil.which("pw-record")),
        "has_pw_dump": bool(data),
    }


def resolve_caption_source(cfg: Any) -> dict[str, str]:
    """Resolve the configured live-caption source to a PipeWire target serial + fallback device."""
    mode = str(getattr(cfg, "live_caption_source_mode", "system") or "system").strip().lower()
    src_id = str(getattr(cfg, "live_caption_source_id", "") or "").strip()
    src_name = str(getattr(cfg, "live_caption_source_name", "") or "").strip()
    info = list_caption_sources()
    if mode == "system":
        sink = info.get("default_sink")
        target = str(sink.get("target") or "") if sink else ""
        label = str(sink.get("label") or "系统音频") if sink else "系统音频"
        return {"mode": "system", "target": target, "fallback_device": "@DEFAULT_MONITOR@", "label": label}
    if mode == "app":
        apps = info.get("apps") or []
        hit = None
        for a in apps:
            if src_id and a.get("target") == src_id:
                hit = a
                break
        if hit is None and (src_name or src_id):
            for a in apps:
                if (src_name and a.get("label") == src_name) or (src_name and a.get("app") == src_name) or (src_id and a.get("app") == src_id):
                    hit = a
                    break
        if hit is None:
            raise RuntimeError("未找到所选应用音频（请确认该应用正在播放声音后重试）")
        return {
            "mode": "app",
            "target": str(hit.get("target") or ""),
            "fallback_device": "@DEFAULT_MONITOR@",
            "label": str(hit.get("label") or hit.get("name") or "应用"),
        }
    if mode == "mic":
        mics = info.get("mics") or []
        hit = None
        for m in mics:
            if src_id and (m.get("id") == src_id or m.get("target") == src_id):
                hit = m
                break
        if hit is None and src_name:
            for m in mics:
                if m.get("label") == src_name or m.get("name") == src_name:
                    hit = m
                    break
        if hit is not None:
            return {
                "mode": "mic",
                "target": str(hit.get("target") or ""),
                "fallback_device": str(hit.get("id") or src_id),
                "label": str(hit.get("label") or hit.get("name") or "麦克风"),
            }
        if src_id:
            # Keep working with GStreamer pulsesrc even if pw-dump enumeration failed.
            return {"mode": "mic", "target": "", "fallback_device": src_id, "label": src_name or src_id}
        raise RuntimeError("未选择麦克风音频源")
    raise RuntimeError(f"未知音频来源模式：{mode}")


class PwRecordStream:
    """Capture any PipeWire node (sink monitor, app stream, or microphone) via `pw-record`."""

    def __init__(
        self,
        *,
        target: str,
        sample_rate: int = 16000,
        chunk_ms: int = 30,
    ) -> None:
        self._target = str(target)
        self._sample_rate = int(sample_rate)
        self._chunk_samples = int(self._sample_rate * chunk_ms / 1000)
        self._lock = threading.Lock()
        self._running = False
        self._callbacks: list[Callable[[np.ndarray], None]] = []
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen[bytes] | None = None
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
        self._thread = threading.Thread(target=self._run, name="opendive-caption-audio", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=timeout_s)
        with self._lock:
            return self._running

    def stop(self) -> None:
        with self._lock:
            self._running = False
            proc = self._proc
            self._proc = None
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
            except Exception:
                pass
            try:
                if proc.poll() is None:
                    proc.wait(timeout=0.8)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=1.5)
        self._thread = None

    def _run(self) -> None:
        cmd = [
            "pw-record",
            "--target", self._target,
            "--rate", str(self._sample_rate),
            "--channels", "1",
            "--format", "s16",
            "--raw", "-",
        ]
        proc: subprocess.Popen[bytes] | None = None
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
                close_fds=True,
            )
            with self._lock:
                self._proc = proc
                self._running = True
            logger.info("Live caption audio stream started (pw-record target=%s)", self._target)
            first = True
            assert proc.stdout is not None
            while True:
                with self._lock:
                    if not self._running or self._proc is not proc:
                        break
                data = os.read(proc.stdout.fileno(), 8192)
                if not data:
                    break
                samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
                with self._lock:
                    if not self._running:
                        break
                    self._pending = np.concatenate([self._pending, samples])
                    callbacks = list(self._callbacks)
                    chunks: list[np.ndarray] = []
                    while self._pending.size >= self._chunk_samples:
                        chunks.append(self._pending[: self._chunk_samples].copy())
                        self._pending = self._pending[self._chunk_samples :]
                if first:
                    first = False
                    self._ready.set()
                for ch in chunks:
                    for cb in callbacks:
                        try:
                            cb(ch)
                        except Exception as exc:
                            logger.debug("Caption audio listener error: %s", exc)
            code = proc.poll()
            with self._lock:
                still_wanted = self._running
                if still_wanted:
                    self._running = False
                    self._last_error = f"音频源不可用（pw-record 退出 code={code}）"
                self._proc = None
        except Exception as exc:
            logger.warning("Live caption audio stream error: %s", exc)
            with self._lock:
                self._running = False
                self._last_error = str(exc)
                self._proc = None
        finally:
            with self._lock:
                if self._proc is proc:
                    self._proc = None
                    self._running = False
            if proc is not None:
                try:
                    if proc.poll() is None:
                        proc.kill()
                except Exception:
                    pass
                try:
                    if proc.stdout is not None:
                        proc.stdout.close()
                except Exception:
                    pass
            self._ready.set()

    def status(self) -> dict[str, Any]:
        return {
            "running": self.is_running,
            "sample_rate": self._sample_rate,
            "device": self._target,
            "backend": "pw-record",
            "last_error": self._last_error,
        }


def create_caption_stream(cfg: Any) -> tuple[Any, dict[str, str]]:
    """Create the audio capture stream for live captions according to config."""
    res = resolve_caption_source(cfg)
    if shutil.which("pw-record") and res.get("target"):
        stream = PwRecordStream(target=res["target"], sample_rate=16000, chunk_ms=30)
        return stream, res
    fallback_dev = res.get("fallback_device") or "@DEFAULT_MONITOR@"
    if res.get("mode") == "app":
        logger.warning("pw-record unavailable; falling back to default monitor for app caption source")
    stream = PipeWireMicStream(sample_rate=16000, chunk_ms=30, device=fallback_dev)
    return stream, res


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
