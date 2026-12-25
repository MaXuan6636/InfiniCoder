#!/usr/bin/env bash
# Agent 统一运行入口（成员 A 维护）
# 用法：
#   ./run_agent.sh --repo-path /workspace/repo --task-file /workspace/task.md --output-dir /workspace/output
# 可选参数：--config <agent.yaml> --model-config <model.yaml> --mock [--mock-script <json>]
#           --backend infinilm|cloud|mock
# 使用 InfiniLM 后端时启动前探测 /health；设置 SKIP_HEALTH_CHECK=1 可跳过。
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$ROOT_DIR/.env" ]]; then
    set -a
    # shellcheck disable=SC1090
    source <(tr -d '\r' < "$ROOT_DIR/.env")
    set +a
fi

if [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
    PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
elif [[ -x "$ROOT_DIR/.venv/Scripts/python.exe" ]]; then
    PYTHON_BIN="$ROOT_DIR/.venv/Scripts/python.exe"
else
    REQUESTED_PYTHON="${PYTHON_BIN:-}"
    PYTHON_BIN=""
    for candidate in "$REQUESTED_PYTHON" python3 python; do
        [[ -n "$candidate" ]] || continue
        if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c "import sys" >/dev/null 2>&1; then
            PYTHON_BIN="$candidate"
            break
        fi
    done
    if [[ -z "$PYTHON_BIN" ]]; then
        echo "[run_agent] 未找到可用的 Python 3 解释器，请设置 PYTHON_BIN 或运行 ./install.sh" >&2
        exit 127
    fi
fi

export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

# 使用 InfiniLM 后端时探测服务健康状态（mock / cloud 后端不探测）
USE_MOCK=0
REQUESTED_BACKEND=""
EXPECT_BACKEND=0
for arg in "$@"; do
    if [[ "$EXPECT_BACKEND" -eq 1 ]]; then
        REQUESTED_BACKEND="$arg"
        EXPECT_BACKEND=0
        continue
    fi
    case "$arg" in
        --mock|--mock-script|--mock-script=*) USE_MOCK=1 ;;
        --backend) EXPECT_BACKEND=1 ;;
        --backend=*) REQUESTED_BACKEND="${arg#--backend=}" ;;
    esac
done
BACKEND="$(printf '%s' "${REQUESTED_BACKEND:-${AGENT_LLM_BACKEND:-infinilm}}" | tr '[:upper:]' '[:lower:]')"
if [[ "$USE_MOCK" -eq 0 && "$BACKEND" != "mock" && "$BACKEND" != "cloud" && "${SKIP_HEALTH_CHECK:-0}" != "1" && ( "$BACKEND" == "infinilm" || "$BACKEND" == "local_infinilm" ) ]]; then
    BASE_URL="${INFINILM_BASE_URL:-http://127.0.0.1:8000/v1}"
    BASE_URL="${BASE_URL%/}"
    BASE_URL="${BASE_URL%/chat/completions}"
    BASE_URL="${BASE_URL%/v1}"
    if ! "$PYTHON_BIN" - "$BASE_URL" <<'PY'
import json
import sys
import urllib.request

base = sys.argv[1].rstrip("/")
try:
    with urllib.request.urlopen(base + "/health", timeout=5) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
        sys.exit(0 if payload.get("status") == "healthy" else 1)
except Exception:
    sys.exit(1)
PY
    then
        echo "[run_agent] InfiniLM 推理服务不可用: $BASE_URL/health（退出码 2；开发期可用 --mock 或设置 SKIP_HEALTH_CHECK=1）" >&2
        exit 2
    fi
fi

exec "$PYTHON_BIN" -m agent.main \
    --config "$ROOT_DIR/configs/agent.yaml" \
    --model-config "$ROOT_DIR/configs/model.yaml" \
    --prompts-config "$ROOT_DIR/configs/prompts.yaml" \
    "$@"
