"""XML-based UI translations for openDive IME (`locale/zh.xml`, `locale/en.xml`).

All user-visible strings live in XML resources keyed by semantic ids; code never
hardcodes display text.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

LOCALE_DIR = Path(__file__).resolve().parent / "locale"
DEFAULT_LANG = "zh"


def normalize_lang(lang: str | None) -> str:
    raw = str(lang or DEFAULT_LANG).strip().lower().replace("-", "_")
    if raw.startswith("en"):
        return "en"
    return "zh"


def available_languages() -> list[str]:
    try:
        return sorted(p.stem for p in LOCALE_DIR.glob("*.xml"))
    except Exception:
        return [DEFAULT_LANG]


@lru_cache(maxsize=8)
def _load_table(lang: str) -> dict[str, str]:
    p = LOCALE_DIR / f"{normalize_lang(lang)}.xml"
    if not p.is_file():
        p = LOCALE_DIR / f"{DEFAULT_LANG}.xml"
    table: dict[str, str] = {}
    if not p.is_file():
        return table
    try:
        root = ET.parse(p).getroot()
        for el in root.findall("string"):
            k = el.get("name")
            if k:
                table[k] = (el.text or "").strip()
    except Exception:
        return {}
    return table


_SPEAKER_NAMES_ZH = list("甲乙丙丁戊己庚辛壬癸子丑寅卯")
_SPEAKER_NAMES_EN = [
    "Alice", "Bob", "Charlie", "David", "Emma", "Frank", "Grace", "Henry",
    "Ivy", "Jack", "Kate", "Leo", "Mia", "Noah", "Olivia", "Paul",
]


def speaker_label(lang: str | None, n: int) -> str:
    """Compact speaker label following the UI language: 甲/乙/丙 or Alice/Bob/Charlie."""
    idx = max(1, int(n)) - 1
    names = _SPEAKER_NAMES_ZH if normalize_lang(lang) == "zh" else _SPEAKER_NAMES_EN
    if idx < len(names):
        return names[idx]
    return f"{names[idx % len(names)]}{idx // len(names) + 1}"


def speaker_prefix(lang: str | None, n: int) -> str:
    """Compact label prefix with colon and one space: '甲: ' / 'Alice: '."""
    return f"{speaker_label(lang, n)}: "


def tr(lang: str, key: str, **kwargs: object) -> str:
    table = _load_table(normalize_lang(lang))
    val = table.get(key)
    if val is None:
        val = _load_table(DEFAULT_LANG).get(key, key)
    if kwargs:
        try:
            return val.format(**kwargs)
        except Exception:
            return val
    return val
