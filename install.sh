#!/usr/bin/env bash
# 运行环境准备脚本（成员 C 维护）
# 负责安装 Agent 所需依赖，并在提供 INFINILM_HOME 时准备 InfiniLM 推理环境。
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"
if [[ -f "$ROOT_DIR/.env" ]]; then
    set -a
    # shellcheck disable=SC1090
    source <(tr -d '\r' < "$ROOT_DIR/.env")
    set +a
fi

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "$PYTHON_BIN" ]]; then
    for candidate in python3 python; do
        if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c "import sys" >/dev/null 2>&1; then
            PYTHON_BIN="$candidate"
            break
        fi
    done
fi
if [[ -z "$PYTHON_BIN" ]]; then
    echo "[install] 未找到可用的 Python 3 解释器，请设置 PYTHON_BIN" >&2
    exit 127
fi

echo "[install] 检查并安装 Agent 依赖..."
if "$PYTHON_BIN" -c "import yaml" >/dev/null 2>&1; then
    echo "[install] PyYAML 已安装，跳过。"
else
    "$PYTHON_BIN" -m pip install --no-cache-dir -r requirements.txt
fi

if [[ -n "${INFINILM_HOME:-}" ]]; then
    if [[ ! -d "$INFINILM_HOME" ]]; then
        echo "[install] INFINILM_HOME 不存在: $INFINILM_HOME" >&2
        exit 1
    fi
    echo "[install] 检测到 INFINILM_HOME=$INFINILM_HOME"
    if [[ -f "$INFINILM_HOME/install.sh" ]]; then
        echo "[install] 执行 InfiniLM 安装脚本（如环境已就绪可设置 SKIP_INFINILM_INSTALL=1 跳过）..."
        if [[ "${SKIP_INFINILM_INSTALL:-0}" != "1" ]]; then
            (cd "$INFINILM_HOME" && bash install.sh)
        fi
    else
        echo "[install] InfiniLM 仓库内未找到 install.sh，请按官方文档手动准备（详见 docs/deployment.md）。"
    fi
else
    echo "[install] 未设置 INFINILM_HOME：仅安装 Agent 依赖，跳过 InfiniLM 环境准备。"
fi

echo "[install] 完成。"
