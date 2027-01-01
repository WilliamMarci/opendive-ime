"""Dedicated on-demand NLLB translation worker process (keeps ASR captions responsive)."""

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
from pathlib import Path
from typing import Any

from opendive_ime.config import ImeConfig, cache_root, load_config, state_dir
from opendive_ime.translator import NllbTranslator

logger = logging.getLogger("opendive_ime.translator_worker")


def _run_worker() -> int:
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        force=True,
    )
    translator: NllbTranslator | None = None
    cfg_key: tuple[str, str, str] | None = None
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    while True:
        try:
            ready, _, _ = select.select([stdin], [], [], 0.5)
        except Exception:
            break
        if not ready:
            continue
        line = stdin.readline()
        if not line:
            break
        try:
            req = json.loads(line.decode("utf-8"))
        except Exception as exc:
            resp = {"id": None, "ok": False, "error": f"bad request: {exc}"}
            stdout.write((json.dumps(resp) + "\n").encode("utf-8"))
            stdout.flush()
            continue
        rid = req.get("id")
        op = str(req.get("op") or "")
        try:
            if op == "shutdown":
                resp = {"id": rid, "ok": True, "bye": True}
            else:
                cfg = ImeConfig.from_dict(req.get("config") or load_config().to_dict()).normalize()
                device = cfg.translation_device
                model_dir = cfg.resolved_translation_model_dir()
                cache_key = (str(model_dir), device, str(cache_root() / f"ime_translation_{device.lower()}"))
                if translator is None or cfg_key != cache_key:
                    if translator is not None:
                        translator.unload()
                    translator = NllbTranslator(
                        model_dir=model_dir,
                        device=device,
                        cache_dir=Path(cache_key[2]),
                    )
                    cfg_key = cache_key
                if op in ("warm", "translate", "translate_batch"):
                    if translator.state != "ready":
                        translator.initialize()
                    if translator.state != "ready":
                        raise RuntimeError(translator.error or "NLLB 翻译模型不可用")
                if op == "warm":
                    st = translator.status()
                    st["state"] = translator.state
                    st["ready"] = translator.state == "ready"
                    st["device"] = translator.active_device
                    resp = {"id": rid, "ok": True, "translation": st}
                elif op == "status":
                    st = translator.status()
                    st["state"] = translator.state
                    st["ready"] = translator.state == "ready"
                    st["device"] = translator.active_device
                    resp = {"id": rid, "ok": True, "translation": st}
                elif op == "translate":
                    text = str(req.get("text") or "")
                    src = str(req.get("source_lang") or "")
                    tgt = str(req.get("target_lang") or cfg.translation_target_lang)
                    out = translator.translate(text, src, tgt)
                    st = translator.status()
                    st["state"] = translator.state
                    st["ready"] = True
                    st["device"] = translator.active_device
                    resp = {"id": rid, "ok": True, "text": out, "translation": st}
                elif op == "translate_batch":
                    texts = [str(x or "") for x in (req.get("texts") or [])]
                    src = str(req.get("source_lang") or "")
                    tgt = str(req.get("target_lang") or cfg.translation_target_lang)
                    outs = translator.translate_batch(texts, src, tgt)
                    st = translator.status()
                    st["state"] = translator.state
                    st["ready"] = True
                    st["device"] = translator.active_device
                    resp = {"id": rid, "ok": True, "texts": outs, "translation": st}
                else:
                    raise ValueError(f"unknown op: {op!r}")
        except Exception as exc:
            logger.warning("op %s failed: %s", op, exc)
            try:
                st = translator.status() if translator is not None else None
            except Exception:
                st = None
            resp = {"id": rid, "ok": False, "error": str(exc), "translation": st}
        try:
            stdout.write((json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8"))
            stdout.flush()
        except (BrokenPipeError, OSError):
            break
        if op == "shutdown":
            break
    if translator is not None:
        try:
            translator.unload()
        except Exception:
            pass
    return 0


class TranslationWorkerClient:
    """Line-delimited JSON client for a separate NLLB translation worker process."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._buf = b""
        self._req_id = 0
        self._last_status: dict[str, Any] | None = None
        self._last_error: str | None = None
        self._log_path = state_dir() / "ime-translator.log"

    def is_alive(self) -> bool:
        p = self._proc
        return p is not None and p.poll() is None

    @property
    def last_status(self) -> dict[str, Any] | None:
        return dict(self._last_status) if isinstance(self._last_status, dict) else None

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
                [sys.executable, "-m", "opendive_ime.translator_worker"],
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
        self._last_status = {"state": "loading", "ready": False, "device": "", "error": None}
        logger.info("Spawned translation worker pid=%s", self._proc.pid)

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
                raise TimeoutError("翻译模型响应超时")
            r, _, _ = select.select([fd], [], [], min(remaining, 0.5))
            if not r:
                if p.poll() is not None:
                    raise RuntimeError(f"翻译进程已退出（code {p.returncode}）")
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                raise RuntimeError(f"翻译进程已退出（code {p.poll()}）")
            self._buf += chunk

    def request(
        self,
        op: str,
        payload: dict[str, Any] | None = None,
        *,
        config: dict[str, Any],
        timeout: float = 240.0,
    ) -> dict[str, Any]:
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
                self._last_status = {"state": "error", "ready": False, "error": str(exc)}
                logger.warning("Translation worker request %s failed: %s", op, exc)
                self._close_proc(kill=True)
                raise
            if isinstance(resp.get("translation"), dict):
                self._last_status = dict(resp["translation"])
            if not resp.get("ok", False):
                raise RuntimeError(str(resp.get("error") or "翻译进程返回错误"))
            return resp

    def preload_async(self, config: dict[str, Any]) -> None:
        def _run() -> None:
            try:
                self.request("warm", {}, config=config, timeout=300.0)
            except Exception as exc:
                logger.info("Translation preload failed: %s", exc)

        threading.Thread(target=_run, name="opendive-ime-translate-preload", daemon=True).start()

    def stop(self) -> None:
        with self._lock:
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
                    p.wait(timeout=1.5)
            except Exception:
                try:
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


def main() -> int:
    return _run_worker()


if __name__ == "__main__":
    raise SystemExit(main())
