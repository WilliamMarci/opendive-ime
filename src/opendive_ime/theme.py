"""GNOME accent/color-scheme palette shared by the capsule and the settings preview."""

from __future__ import annotations

from typing import Any

# Official GNOME 47+ accent palette (libadwaita named colors)
GNOME_ACCENTS: dict[str, str] = {
    "blue": "#3584e4",
    "teal": "#2190a4",
    "green": "#3a944a",
    "yellow": "#c88800",
    "orange": "#ed5b00",
    "red": "#e62d42",
    "pink": "#d56199",
    "purple": "#9141ac",
    "slate": "#6f8396",
}
GNOME_ACCENT_LABELS: list[tuple[str, str]] = [
    ("blue", "蓝"),
    ("teal", "青"),
    ("green", "绿"),
    ("yellow", "黄"),
    ("orange", "橙"),
    ("red", "红"),
    ("pink", "粉"),
    ("purple", "紫"),
    ("slate", "灰蓝"),
]

_COLOR_CACHE: dict[str, Any] = {}


def _interface_settings() -> Any | None:
    if "iface" in _COLOR_CACHE:
        return _COLOR_CACHE["iface"]
    try:
        import gi

        gi.require_version("Gio", "2.0")
        from gi.repository import Gio

        s = Gio.Settings.new("org.gnome.desktop.interface")
    except Exception:
        s = None
    _COLOR_CACHE["iface"] = s
    return s


def read_gnome_accent() -> str:
    s = _interface_settings()
    if s is not None:
        try:
            raw = str(s.get_string("accent-color") or "").strip().lower()
            if raw in GNOME_ACCENTS:
                return raw
        except Exception:
            pass
    return "blue"


def read_gnome_scheme() -> str:
    """Return 'dark' or 'light' from GNOME color-scheme (falls back to gtk-theme)."""
    s = _interface_settings()
    if s is not None:
        try:
            raw = str(s.get_string("color-scheme") or "").strip().lower()
            if raw == "prefer-dark":
                return "dark"
            if raw == "prefer-light":
                return "light"
            try:
                theme = str(s.get_string("gtk-theme") or "").lower()
                if theme.endswith("-dark") or "-dark-" in theme:
                    return "dark"
            except Exception:
                pass
            return "light"
        except Exception:
            pass
    return "dark"


def parse_hex_color(raw: str) -> tuple[float, float, float] | None:
    s = (raw or "").strip()
    if not s.startswith("#"):
        return None
    h = s[1:]
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        return None
    try:
        return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)
    except ValueError:
        return None


def rgb_to_hex(rgb: tuple[float, float, float]) -> str:
    return "#%02x%02x%02x" % tuple(max(0, min(255, int(round(c * 255)))) for c in rgb)


def resolve_accent_rgb(accent: str) -> tuple[float, float, float]:
    raw = (accent or "system").strip()
    name = raw.lower()
    if name in ("", "system", "gnome", "auto"):
        name = read_gnome_accent()
    if name in GNOME_ACCENTS:
        rgb = parse_hex_color(GNOME_ACCENTS[name])
        if rgb:
            return rgb
    rgb = parse_hex_color(raw)
    if rgb:
        return rgb
    rgb = parse_hex_color(GNOME_ACCENTS["blue"])
    return rgb or (0.208, 0.518, 0.894)


def resolve_dark(scheme: str) -> bool:
    s = (scheme or "auto").strip().lower()
    if s == "dark":
        return True
    if s == "light":
        return False
    return read_gnome_scheme() == "dark"


def resolve_palette(accent: str = "system", scheme: str = "auto") -> dict[str, Any]:
    """Resolve all Capsule colors for the current GNOME/theme configuration."""
    accent_rgb = resolve_accent_rgb(accent)
    dark = resolve_dark(scheme)
    if dark:
        surface = (0.125, 0.125, 0.133, 0.94)
        border = (1.0, 1.0, 1.0, 0.14)
        text = (0.965, 0.965, 0.973, 0.96)
        text_dim = (0.82, 0.82, 0.85, 0.92)
        amber = (0.961, 0.761, 0.067)
        green = (0.180, 0.761, 0.494)
        red = (0.878, 0.106, 0.141)
        error_text = (1.0, 0.62, 0.56)
    else:
        surface = (0.975, 0.976, 0.98, 0.96)
        border = (0.0, 0.0, 0.0, 0.12)
        text = (0.12, 0.12, 0.14, 0.96)
        text_dim = (0.30, 0.30, 0.34, 0.90)
        amber = (0.78, 0.55, 0.0)
        green = (0.15, 0.63, 0.38)
        red = (0.85, 0.10, 0.13)
        error_text = (0.78, 0.10, 0.13)
    return {
        "dark": dark,
        "accent": accent_rgb,
        "accent_hex": rgb_to_hex(accent_rgb),
        "surface": surface,
        "border": border,
        "text": text,
        "text_dim": text_dim,
        "amber": amber,
        "green": green,
        "red": red,
        "error_text": error_text,
    }
