#!/usr/bin/env bash
# Download recommended models from Hugging Face into ~/.config/opendive/models
# (OCR models are copied from the rapidocr package / bundled models).
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
exec "$ROOT_DIR/.venv/bin/opendive-ime" download-models "$@"
