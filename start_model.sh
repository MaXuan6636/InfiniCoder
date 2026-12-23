#!/usr/bin/env bash
# InfiniLM 模型服务启动脚本（成员 C 维护）
# 通过环境变量配置：MODEL_PATH（必需）、INFINILM_HOME（必需）、DEVICE、PORT、TP_SIZE、MAX_NEW_TOKENS
# 启动参数已按 RTX 5090 32GB 开发服务器验证；入口文件名与参数仍以组委会最终环境中的 InfiniLM 版本为准。
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$ROOT_DIR/.env" ]]; then
    set -a
    # shellcheck disable=SC1090
    source <(tr -d '\r' < "$ROOT_DIR/.env")
    set +a
fi

: "${MODEL_PATH:?MODEL_PATH is required}"
: "${INFINILM_HOME:?INFINILM_HOME is required}"

DEVICE="${DEVICE:-nvidia}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
TP_SIZE="${TP_SIZE:-1}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"
MAX_CACHE_LEN="${MAX_CACHE_LEN:-8192}"
TEMPERATURE="${TEMPERATURE:-0.0}"
INFINILM_SERVER_ENTRY="${INFINILM_SERVER_ENTRY:-python/infinilm/server/inference_server.py}"
INFINILM_PYTHON="${INFINILM_PYTHON:-python}"

if [[ ! -d "$INFINILM_HOME" ]]; then
    echo "[start_model] INFINILM_HOME 不存在: $INFINILM_HOME" >&2
    exit 1
fi
if [[ ! -e "$INFINILM_HOME/$INFINILM_SERVER_ENTRY" ]]; then
    echo "[start_model] 未找到推理服务入口: $INFINILM_HOME/$INFINILM_SERVER_ENTRY" >&2
    echo "[start_model] 请通过 INFINILM_SERVER_ENTRY 指定当前版本的实际入口。" >&2
    exit 1
fi

cd "$INFINILM_HOME"
echo "[start_model] device=$DEVICE host=$HOST port=$PORT tp=$TP_SIZE max_new_tokens=$MAX_NEW_TOKENS max_cache_len=$MAX_CACHE_LEN temperature=$TEMPERATURE"
exec "$INFINILM_PYTHON" "$INFINILM_SERVER_ENTRY" \
    --device "$DEVICE" \
    --model "$MODEL_PATH" \
    --host "$HOST" \
    --port "$PORT" \
    --tp "$TP_SIZE" \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    --max-cache-len "$MAX_CACHE_LEN" \
    --temperature "$TEMPERATURE" \
    --dtype bfloat16 \
    --tool-call-parser qwen3_coder \
    --disable-prefix-caching
