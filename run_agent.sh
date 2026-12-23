#!/usr/bin/env bash
# Agent 统一运行入口（成员 A 维护）
# 用法：
#   ./run_agent.sh --repo-path /workspace/repo --task-file /workspace/task.md --output-dir /workspace/output
# 可选参数：--config <agent.yaml> --model-config <model.yaml> --mock [--mock-script <json>]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Windows Git Bash 下将路径转为原生格式并使用 ';' 分隔 PYTHONPATH，保证统一入口可复现
if command -v cygpath >/dev/null 2>&1; then
    ROOT_DIR_PY="$(cygpath -w "$ROOT_DIR")"
    PATH_SEP=";"
else
    ROOT_DIR_PY="$ROOT_DIR"
    PATH_SEP=":"
fi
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

export PYTHONPATH="$ROOT_DIR_PY${PYTHONPATH:+${PATH_SEP}${PYTHONPATH}}"
exec "$PYTHON_BIN" -m agent.main \
    --config "$ROOT_DIR/configs/agent.yaml" \
    --model-config "$ROOT_DIR/configs/model.yaml" \
    --prompts-config "$ROOT_DIR/configs/prompts.yaml" \
    "$@"
