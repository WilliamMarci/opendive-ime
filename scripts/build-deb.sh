#!/usr/bin/env bash
# Build a portable amd64 .deb for openDive Voice IME (Ubuntu 26.04 / Python 3.14 GNOME).
# Bundles a slim relocatable runtime under /opt/opendive-ime (no personal home paths; config stores {HOME} placeholders),
# desktop entry + icon, and the small PP-OCRv6 models. ASR/corrector models are fetched
# on first use from Hugging Face (or set manually in Settings).
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"
VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml | head -1)"
ARCH="amd64"
PKG_NAME="opendive-ime"
DIST_DIR="$ROOT_DIR/dist"
WORK="$(mktemp -d /tmp/opendive-deb.XXXXXX)"
trap 'rm -rf "$WORK"' EXIT
PKG="$WORK/${PKG_NAME}_${VERSION}_${ARCH}"
OPT="$PKG/opt/opendive-ime"

need_cmd() { command -v "$1" >/dev/null 2>&1 || { echo "ERROR: missing command: $1" >&2; exit 1; }; }
need_cmd dpkg-deb
need_cmd uv
need_cmd python3
# OCR model source: repo models/ if present, else rapidocr package in dev venv, else ~/.config/opendive/models
OCR_SRC=""
for cand in "$ROOT_DIR/models/ocr-ppocrv6" "$HOME/.config/opendive/models/ocr-ppocrv6"; do
    if [[ -f "$cand/PP-OCRv6_det_small.onnx" && -f "$cand/PP-OCRv6_rec_small.onnx" ]]; then OCR_SRC="$cand"; break; fi
done
if [[ -z "$OCR_SRC" && -x "$ROOT_DIR/.venv/bin/python" ]]; then
    RAPID=$("$ROOT_DIR/.venv/bin/python" -c 'import rapidocr,pathlib;print(pathlib.Path(rapidocr.__file__).parent/"models")' 2>/dev/null || true)
    if [[ -n "$RAPID" && -f "$RAPID/PP-OCRv6_det_small.onnx" && -f "$RAPID/PP-OCRv6_rec_small.onnx" ]]; then OCR_SRC="$RAPID"; fi
fi
[[ -n "$OCR_SRC" ]] || { echo "ERROR: PP-OCRv6 models not found (place in packaging or run download-ime-models)" >&2; exit 1; }

echo "==> Building $PKG_NAME $VERSION ($ARCH)"
mkdir -p "$OPT/src" "$OPT/models/ocr-ppocrv6" "$PKG/usr/bin" "$PKG/usr/share/applications" \
         "$PKG/usr/share/icons/hicolor/scalable/apps" "$PKG/usr/share/doc/$PKG_NAME" "$PKG/DEBIAN"

# 1) Application source (pure Python, no models)
cp -a "$ROOT_DIR/src/opendive_ime" "$OPT/src/"
find "$OPT/src" -type d -name '__pycache__' -prune -exec rm -rf {} +
find "$OPT/src" -type f -name '*.pyc' -delete

# 2) Small OCR models (works out of the box; no download needed)
cp -a "$OCR_SRC/PP-OCRv6_det_small.onnx" "$OCR_SRC/PP-OCRv6_rec_small.onnx" "$OPT/models/ocr-ppocrv6/"

# 3) Slim runtime venv (system GTK/GStreamer/IBus typelibs come from apt Depends)
VENV="$OPT/venv"
echo "==> Creating slim runtime venv"
uv venv --python /usr/bin/python3 --system-site-packages --clear "$VENV" >/dev/null
uv pip install --python "$VENV/bin/python" -q numpy openvino rapidocr evdev 'tokenizers>=0.20,<0.23' 'ctranslate2>=4.5.0' >/dev/null
PY_VER="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
SITE="$VENV/lib/python${PY_VER}/site-packages"
# OCR models are bundled separately, drop the duplicate copy inside rapidocr wheel
rm -rf "$SITE/rapidocr/models"
# Point the venv at the installed application source
printf '/opt/opendive-ime/src\n' > "$SITE/opendive.pth"
# Clean extra console scripts / activation helpers, keep only python + our launchers
for f in "$VENV/bin"/*; do
    b="$(basename "$f")"
    case "$b" in
        python|python3|python3.*|opendive-ime|opendive-ime-settings) ;;
        *) rm -rf "$f" ;;
    esac
done
cat > "$VENV/bin/opendive-ime" <<'PYEOF'
#!/opt/opendive-ime/venv/bin/python
import sys
from opendive_ime.cli import main
if __name__ == "__main__":
    sys.exit(main())
PYEOF
cat > "$VENV/bin/opendive-ime-settings" <<'PYEOF'
#!/opt/opendive-ime/venv/bin/python
import sys
from opendive_ime.settings import main
if __name__ == "__main__":
    main()
PYEOF
chmod 755 "$VENV/bin/opendive-ime" "$VENV/bin/opendive-ime-settings"
# Remove build-time metadata/caches that hurt relocatability or size
find "$SITE" -type d -name '__pycache__' -prune -exec rm -rf {} + 2>/dev/null || true
find "$SITE" -type f -name '*.pyc' -delete 2>/dev/null || true
rm -rf "$VENV"/lib/python*/site-packages/*.dist-info/RECORD.bak 2>/dev/null || true

# 4) System launchers
ln -sf /opt/opendive-ime/venv/bin/opendive-ime "$PKG/usr/bin/opendive-ime"
ln -sf /opt/opendive-ime/venv/bin/opendive-ime-settings "$PKG/usr/bin/opendive-ime-settings"

# 5) Desktop entry, icons, docs
install -m 644 "$ROOT_DIR/packaging/opendive-ime.desktop" "$PKG/usr/share/applications/opendive-ime.desktop"
install -m 644 "$ROOT_DIR/packaging/opendive-ime.svg" "$PKG/usr/share/icons/hicolor/scalable/apps/opendive-ime.svg"
if command -v convert >/dev/null 2>&1 || command -v magick >/dev/null 2>&1; then
    CONVERT="$(command -v magick || command -v convert)"
    for s in 48 64 128 256; do
        mkdir -p "$PKG/usr/share/icons/hicolor/${s}x${s}/apps"
        if ! "$CONVERT" -background none "$ROOT_DIR/packaging/opendive-ime.svg" -resize "${s}x${s}" "$PKG/usr/share/icons/hicolor/${s}x${s}/apps/opendive-ime.png" 2>/dev/null; then
            rmdir "$PKG/usr/share/icons/hicolor/${s}x${s}/apps" "$PKG/usr/share/icons/hicolor/${s}x${s}" 2>/dev/null || true
        fi
    done
fi
install -m 644 "$ROOT_DIR/README.md" "$PKG/usr/share/doc/$PKG_NAME/README.md"
if [[ -f "$ROOT_DIR/LICENSE" ]]; then install -m 644 "$ROOT_DIR/LICENSE" "$PKG/usr/share/doc/$PKG_NAME/copyright"; fi

# 6) Debian control & maintainer scripts
INSTALLED_SIZE="$(du -sk "$PKG" | cut -f1)"
cat > "$PKG/DEBIAN/control" <<EOF
Package: $PKG_NAME
Version: $VERSION
Section: utils
Priority: optional
Architecture: $ARCH
Installed-Size: $INSTALLED_SIZE
Depends: python3 (>= ${PY_VER}), python3 (<< 3.15), python3-gi, python3-gi-cairo, python3-cairo, gir1.2-gtk-3.0, gir1.2-gtk-4.0, gir1.2-adw-1, gir1.2-pango-1.0, gir1.2-ayatanaappindicator3-0.1, gir1.2-ibus-1.0, gir1.2-gstreamer-1.0, gir1.2-gst-plugins-base-1.0, gstreamer1.0-pulseaudio | gstreamer1.0-pipewire, pipewire-bin, pulseaudio-utils, fonts-unifont, ibus, ca-certificates
Recommends: wl-clipboard, intel-level-zero-npu, intel-driver-compiler-npu, intel-fw-npu
Maintainer: openDive <opendive@localhost>
Homepage: https://github.com/WilliamMarci/opendive-ime
Description: Local NPU voice input method, live captions and clipboard OCR for GNOME
 openDive Voice IME provides a lightweight GNOME-style voice input method
 with local NPU SenseVoice ASR, MacBERT spelling auto-correction,
 PP-OCRv6 clipboard OCR and draggable always-on-top live captions fed by
 system audio, a specific app or a microphone. Live captions support
 online speaker diarization, multilingual NLLB translation on CPU and
 caption recording with system save dialog. It runs as a tray service
 with an independent IBus inline engine (auto-switches during dictation
 and restores Rime) or a compact floating capsule mode. Models are
 independent and can be downloaded from Hugging Face or configured
 manually in Settings.
EOF
install -m 755 "$ROOT_DIR/packaging/postinst" "$PKG/DEBIAN/postinst"
install -m 755 "$ROOT_DIR/packaging/postrm" "$PKG/DEBIAN/postrm"
chmod 755 "$PKG/opt/opendive-ime/venv/bin/python"* 2>/dev/null || true

# 7) Build
mkdir -p "$DIST_DIR"
OUT="$DIST_DIR/${PKG_NAME}_${VERSION}_${ARCH}.deb"
echo "==> Packaging with dpkg-deb (Installed-Size: ${INSTALLED_SIZE} kB)"
dpkg-deb --root-owner-group -Zxz --build "$PKG" "$OUT" >/dev/null
(cd "$DIST_DIR" && sha256sum "$(basename "$OUT")" | tee "$(basename "$OUT").sha256")
ls -lh "$OUT"
