#!/usr/bin/env bash
# Agent unified entrypoint. Three arguments are mandatory:
#   ./run_agent.sh --repo-path <dir> --task-file <file> --output-dir <dir>
# Accepts InfiniCoder-compatible flags: --config --model-config --prompts-config
#   --mock --mock-script <json>
# Probes /health before launching (skipped for mock backends), then execs the
# orchestrator so its exit code is passed through verbatim (0/1/2/3/4).
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Windows Python cannot read MSYS-style /d/... paths in PYTHONPATH; use pwd -W.
if command -v pwd >/dev/null 2>&1 && PY_WIN="$(cd "$SCRIPT_DIR" && pwd -W 2>/dev/null)"; then
  SCRIPT_DIR="$PY_WIN"
fi
ORIGINAL_ARGS=("$@")   # preserve for the final exec (the parse loop shifts)

# Teammate's .env style (exported lines) is accepted too.
if [[ -f "$SCRIPT_DIR/.env" ]]; then
  set -a
  # shellcheck disable=SC1090
  source <(tr -d '\r' < "$SCRIPT_DIR/.env")
  set +a
fi

repo_path=""
task_file=""
output_dir=""
use_mock=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo-path)     repo_path="${2:-}";  shift 2 ;;
    --task-file)     task_file="${2:-}";  shift 2 ;;
    --output-dir)    output_dir="${2:-}"; shift 2 ;;
    --mock)          use_mock=1; shift ;;
    --mock-script)   use_mock=1; shift 2 ;;
    *) shift ;;
  esac
done

usage() {
  echo "usage: ./run_agent.sh --repo-path <dir> --task-file <file> --output-dir <dir> [--mock|--mock-script <json>]" >&2
}

if [[ -z "$repo_path" || -z "$task_file" || -z "$output_dir" ]]; then
  usage
  exit 1
fi
if [[ ! -d "$repo_path" ]]; then
  echo "error: repo-path is not a directory: $repo_path" >&2
  exit 1
fi
if [[ ! -f "$task_file" ]]; then
  echo "error: task-file not found: $task_file" >&2
  exit 1
fi
mkdir -p "$output_dir" || exit 1

# Env aliases: this chain's AGENT_* first, then InfiniCoder's INFINILM_*/CLOUD_*.
BASE_URL="${AGENT_BASE_URL:-${INFINILM_BASE_URL:-${CLOUD_API_BASE_URL:-http://127.0.0.1:8000}}}"
# Normalize trailing /v1 or /chat/completions for the health probe.
BASE_URL="${BASE_URL%/}"
BASE_URL="${BASE_URL%/chat/completions}"
BASE_URL="${BASE_URL%/v1}"

if [[ "$use_mock" -eq 0 ]]; then
  # Health probe against the same endpoint InfiniLM exposes.
  if ! python - "$BASE_URL" <<'PY'
import json, sys, urllib.request
base = sys.argv[1].rstrip("/")
try:
    with urllib.request.urlopen(base + "/health", timeout=5) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
        sys.exit(0 if payload.get("status") == "healthy" else 1)
except Exception:
    sys.exit(1)
PY
  then
    echo "error: inference service unavailable at $BASE_URL/health (exit 2)" >&2
    exit 2
  fi
fi

export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export AGENT_BASE_URL="$BASE_URL"

# exec preserves the orchestrator's exit code exactly.
# Respect PYTHON_BIN (e.g. the D-drive conda env) so ML deps resolve correctly.
AGENT_PY="${PYTHON_BIN:-python}"
exec "$AGENT_PY" -m agent.main "${ORIGINAL_ARGS[@]}"
