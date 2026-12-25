#!/usr/bin/env bash
# Unpack vendored sources needed by offline InfiniOps builds.
set -euo pipefail
DEPS="${1:-/data/deps}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$DEPS/nlohmann_json" "$DEPS/vllm_marlin" "$DEPS/cutlass_42/cutlass_library/source"
tar xzf "$HERE/vendor/nlohmann_json.tar.gz" -C "$DEPS/nlohmann_json"
tar xzf "$HERE/vendor/vllm_minimal.tar.gz" -C "$DEPS/vllm_marlin"
tar xzf "$HERE/vendor/cutlass.tar.gz" -C "$DEPS/cutlass_42/cutlass_library/source"
cp -f "$HERE/scripts/infiniops_ops_nvidia_infinilm_marlin.json" "$DEPS/"
echo "[prepare_vendor_deps] prepared $DEPS"
