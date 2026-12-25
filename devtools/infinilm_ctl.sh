#!/usr/bin/env bash
# InfiniLM 推理服务生命周期管理（在运行推理服务的机器上执行）
#
# 用法：
#   devtools/infinilm_ctl.sh status|health|start|stop|restart|ensure-healthy|logs [N]
#
# 环境变量（均有默认值，可按实际环境覆盖）：
#   INFINILM_HOME（默认 /data/InfiniLM）、MODEL_PATH（必需）、INFINILM_PYTHON、
#   INFINILM_SERVER_ENTRY、HOST、PORT、TP_SIZE、MAX_NEW_TOKENS、MAX_CACHE_LEN、
#   TEMPERATURE、STARTUP_TIMEOUT、LOG_FILE、PID_FILE、HEALTH_URL
#
# 注意：脚本不包含任何账号、密码或主机信息。
set -euo pipefail

INFINILM_HOME="${INFINILM_HOME:-/data/InfiniLM}"
MODEL_PATH="${MODEL_PATH:-}"
INFINILM_PYTHON="${INFINILM_PYTHON:-python3}"
INFINILM_SERVER_ENTRY="${INFINILM_SERVER_ENTRY:-python/infinilm/server/inference_server.py}"
DEVICE="${DEVICE:-nvidia}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
TP_SIZE="${TP_SIZE:-1}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"
MAX_CACHE_LEN="${MAX_CACHE_LEN:-8192}"
TEMPERATURE="${TEMPERATURE:-0.0}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-300}"
LOG_FILE="${LOG_FILE:-/tmp/infinilm_server.log}"
PID_FILE="${PID_FILE:-/tmp/infinilm_server.pid}"
HEALTH_URL="${HEALTH_URL:-http://127.0.0.1:${PORT}/health}"
LD_LIBRARY_PATH_VAL="${LD_LIBRARY_PATH:-/opt/infini/lib}"

is_healthy() {
    if command -v curl >/dev/null 2>&1; then
        local out
        out="$(curl -sS --max-time 3 "$HEALTH_URL" 2>/dev/null || true)"
        [[ "$out" == *'"status":"healthy"'* || "$out" == *'"status": "healthy"'* ]]
    else
        "$INFINILM_PYTHON" - "$HEALTH_URL" <<'PY' >/dev/null 2>&1
import json, sys, urllib.request
with urllib.request.urlopen(sys.argv[1], timeout=3) as resp:
    print(json.loads(resp.read().decode()).get("status"))
PY
    fi
}

read_pid() {
    [[ -f "$PID_FILE" ]] && tr -d '[:space:]' < "$PID_FILE" || true
}

pid_alive() {
    local pid="$1"
    [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null
}

gpu_memory_line() {
    if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null | head -1 || true
    fi
}

cmd_health() {
    if is_healthy; then
        echo "healthy: $HEALTH_URL"
        return 0
    fi
    echo "unhealthy: $HEALTH_URL" >&2
    return 1
}

cmd_status() {
    local pid; pid="$(read_pid)"
    echo "pid_file=$PID_FILE pid=${pid:-none} alive=$(pid_alive "$pid" && echo yes || echo no)"
    echo "health=$(is_healthy && echo healthy || echo unhealthy) url=$HEALTH_URL"
    echo "gpu_memory=$(gpu_memory_line)"
    if [[ -f "$LOG_FILE" ]]; then
        echo "log_tail:"
        tail -n 3 "$LOG_FILE" 2>/dev/null || true
    fi
    if is_healthy; then return 0; fi
    return 1
}

cmd_start() {
    if is_healthy; then
        echo "[infinilm_ctl] already healthy: $HEALTH_URL"
        return 0
    fi
    : "${MODEL_PATH:?MODEL_PATH is required to start InfiniLM}"
    if [[ ! -d "$INFINILM_HOME" ]]; then
        echo "[infinilm_ctl] INFINILM_HOME does not exist: $INFINILM_HOME" >&2
        return 1
    fi
    if [[ ! -e "$INFINILM_HOME/$INFINILM_SERVER_ENTRY" ]]; then
        echo "[infinilm_ctl] server entry not found: $INFINILM_HOME/$INFINILM_SERVER_ENTRY" >&2
        return 1
    fi
    local old_pid; old_pid="$(read_pid)"
    if pid_alive "$old_pid"; then
        echo "[infinilm_ctl] process $old_pid exists but service unhealthy; stopping first" >&2
        cmd_stop
    fi
    rm -f "$PID_FILE"
    cd "$INFINILM_HOME"
    export PATH="/usr/local/cuda/bin:${PATH:-}"
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH_VAL}:${LD_LIBRARY_PATH:-}"
    nohup "$INFINILM_PYTHON" "$INFINILM_SERVER_ENTRY" \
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
        --disable-prefix-caching \
        > "$LOG_FILE" 2>&1 < /dev/null &
    local new_pid=$!
    echo "$new_pid" > "$PID_FILE"
    echo "[infinilm_ctl] starting pid=$new_pid log=$LOG_FILE timeout=${STARTUP_TIMEOUT}s"
    local waited=0
    while (( waited < STARTUP_TIMEOUT )); do
        if ! kill -0 "$new_pid" 2>/dev/null; then
            echo "[infinilm_ctl] process exited during startup; log tail:" >&2
            tail -n 20 "$LOG_FILE" >&2 || true
            return 1
        fi
        if is_healthy; then
            echo "[infinilm_ctl] healthy after ${waited}s pid=$new_pid gpu_memory=$(gpu_memory_line)"
            return 0
        fi
        sleep 2
        waited=$((waited + 2))
    done
    echo "[infinilm_ctl] startup timed out after ${STARTUP_TIMEOUT}s; log tail:" >&2
    tail -n 20 "$LOG_FILE" >&2 || true
    return 1
}

cmd_stop() {
    local pid; pid="$(read_pid)"
    if ! pid_alive "$pid"; then
        # 兜底：按 server entry + model 参数匹配残留进程（避免误杀其他 python 服务）
        if pgrep -f "$INFINILM_SERVER_ENTRY.*--model" >/dev/null 2>&1; then
            pid="$(pgrep -f "$INFINILM_SERVER_ENTRY.*--model" | head -1)"
        else
            echo "[infinilm_ctl] no running process recorded"
            rm -f "$PID_FILE"
            return 0
        fi
    fi
    echo "[infinilm_ctl] stopping pid=$pid"
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 30); do
        if ! kill -0 "$pid" 2>/dev/null; then break; fi
        sleep 1
    done
    if kill -0 "$pid" 2>/dev/null; then
        echo "[infinilm_ctl] process still alive after 30s; sending SIGKILL" >&2
        kill -9 "$pid" 2>/dev/null || true
        sleep 2
    fi
    rm -f "$PID_FILE"
    echo "[infinilm_ctl] stopped; gpu_memory=$(gpu_memory_line)"
}

cmd_restart() {
    cmd_stop
    cmd_start
}

cmd_ensure_healthy() {
    if is_healthy; then
        echo "[infinilm_ctl] healthy"
        return 0
    fi
    echo "[infinilm_ctl] unhealthy; restarting..." >&2
    cmd_restart
}

cmd_logs() {
    local n="${1:-50}"
    [[ -f "$LOG_FILE" ]] || { echo "log not found: $LOG_FILE" >&2; return 1; }
    tail -n "$n" "$LOG_FILE"
}

case "${1:-}" in
    health) cmd_health ;;
    status) cmd_status ;;
    start) cmd_start ;;
    stop) cmd_stop ;;
    restart) cmd_restart ;;
    ensure-healthy) cmd_ensure_healthy ;;
    logs) cmd_logs "${2:-50}" ;;
    *)
        echo "usage: $0 {status|health|start|stop|restart|ensure-healthy|logs [N]}" >&2
        exit 2
        ;;
esac
