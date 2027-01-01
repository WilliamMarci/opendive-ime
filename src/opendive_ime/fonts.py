"""Register bundled fonts with Fontconfig so Pango can use them without system packages."""

from __future__ import annotations

import ctypes
import ctypes.util
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

_REGISTERED = False


def ensure_bundled_fonts() -> bool:
    """Add bundled Unifont OTF to this process's Fontconfig configuration (idempotent)."""
    global _REGISTERED
    if _REGISTERED:
        return True
    font_path = Path(__file__).resolve().parent / "fonts" / "unifont.otf"
    if not font_path.is_file():
        return False
    try:
        lib_name = ctypes.util.find_library("fontconfig") or "libfontconfig.so.1"
        lib = ctypes.CDLL(lib_name)
        fn = lib.FcConfigAppFontAddFile
        fn.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        fn.restype = ctypes.c_int
        ok = bool(fn(None, str(font_path).encode("utf-8")))
        if ok:
            _REGISTERED = True
            logger.info("Registered bundled font: %s", font_path)
        else:
            logger.warning("Failed to register bundled font: %s", font_path)
        return ok
    except Exception as exc:
        logger.debug("Bundled font registration unavailable: %s", exc)
        return False
