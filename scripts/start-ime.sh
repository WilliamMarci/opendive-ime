#!/usr/bin/env bash
# Launch openDive Voice IME capsule (on-demand NPU worker: SenseVoice ASR + MacBERT-CSC + PP-OCRv6).
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
exec "$ROOT_DIR/.venv/bin/opendive-ime" "$@"
