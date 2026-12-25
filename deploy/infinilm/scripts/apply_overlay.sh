#!/usr/bin/env bash
# Apply the validated InfiniLM source overlay to an upstream checkout.
set -euo pipefail
INFINILM_HOME="${1:-/data/InfiniLM}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[[ -d "$INFINILM_HOME" ]] || { echo "missing INFINILM_HOME: $INFINILM_HOME" >&2; exit 1; }
cp -a "$HERE/overlay/." "$INFINILM_HOME/"
echo "[apply_overlay] applied overlay to $INFINILM_HOME"
