"""Intel NPU driver environment helper (self-contained copy)."""

from __future__ import annotations

import os
from pathlib import Path


def _ensure_npu_driver_env(npu_lib_dir: str | None) -> None:
    """Ensure local Intel Level Zero NPU driver path is discoverable before OpenVINO Core()."""
    if not npu_lib_dir:
        return
    p = Path(npu_lib_dir)
    if not p.is_dir():
        return
    cur = os.environ.get("LD_LIBRARY_PATH", "")
    parts = [x for x in cur.split(":") if x]
    if str(p) not in parts:
        os.environ["LD_LIBRARY_PATH"] = f"{p}:{cur}" if cur else str(p)
    # Hint Level Zero loader directly when libze_intel_npu.so lives in a non-system directory
    npu_so = p / "libze_intel_npu.so"
    if not npu_so.exists():
        candidates = sorted(p.glob("libze_intel_npu.so*"))
        if candidates:
            npu_so = candidates[0]
    if npu_so.exists() and not os.environ.get("ZE_ENABLE_ALT_DRIVERS"):
        os.environ["ZE_ENABLE_ALT_DRIVERS"] = str(npu_so)
