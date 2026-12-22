#!/usr/bin/env bash
# 真实案例一键运行：复制原始案例 -> 调用 Agent -> 跑验收 -> 汇总证据
#
# 用法：
#   ./run_case.sh                          # 用 env 里配置的后端（mock / infinilm / cloud）
#   ./run_case.sh --case <dir> --agent <run_agent.sh> --workdir <dir>
#
# 设计要点：
#   1. 原始案例只读，每次运行复制到 workdir，绝不污染 golden case。
#   2. 后端可切换：mock 验证流程；真实 InfiniLM 联调只改 env（INFINILM_BASE_URL/MODEL）。
#   3. 验收独立于 Agent，用案例自带的 test.sh，不依赖 Agent 是否自称成功。
#   4. 证据集中到 workdir/evidence，方便打包进报告。

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CASE_DIR="$SCRIPT_DIR/cases/textkit-truncate-feature"
AGENT_SH="$SCRIPT_DIR/run_agent.sh"
# Each run goes to a fresh timestamped dir; never delete anything.
RUN_ID="$(date +%Y%m%d_%H%M%S)"
WORKDIR="$SCRIPT_DIR/case_runs/run_$RUN_ID"
MOCK_SCRIPT=""
EXTRA_AGENT_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --case) CASE_DIR="$2"; shift 2 ;;
    --agent) AGENT_SH="$2"; shift 2 ;;
    --workdir) WORKDIR="$2"; shift 2 ;;
    --mock-script) MOCK_SCRIPT="$2"; shift 2 ;;
    --) shift; EXTRA_AGENT_ARGS+=("$@"); break ;;
    *) shift ;;
  esac
done

if [[ ! -f "$CASE_DIR/task.md" ]]; then
  echo "[run_case] case task.md not found: $CASE_DIR" >&2
  exit 1
fi
if [[ ! -f "$CASE_DIR/test.sh" ]]; then
  echo "[run_case] case test.sh not found: $CASE_DIR" >&2
  exit 1
fi
if [[ ! -f "$AGENT_SH" ]]; then
  echo "[run_case] agent entry not found: $AGENT_SH" >&2
  exit 1
fi

REPO="$WORKDIR/repo"
OUT="$WORKDIR/output"
EV="$WORKDIR/evidence"
mkdir -p "$REPO" "$OUT" "$EV"

# 1. 复制原始案例仓库（保留隐藏文件，排除 .git）
cp -r "$CASE_DIR/repo/." "$REPO/"
cp "$CASE_DIR/task.md" "$WORKDIR/task.md"
cp "$CASE_DIR/test.sh" "$WORKDIR/test.sh"

# 初始化 git 便于 final.patch / diff 留痕（若无 git）
if [[ ! -d "$REPO/.git" ]]; then
  git -C "$REPO" init -q
  git -C "$REPO" add -A
  git -C "$REPO" -c user.email=case@local -c user.name=case commit -q -m "case baseline"
fi

echo "[run_case] case=$CASE_DIR"
echo "[run_case] agent=$AGENT_SH"
echo "[run_case] backend=${AGENT_LLM_BACKEND:-infinilm} base=${AGENT_BASE_URL:-${INFINILM_BASE_URL:-http://127.0.0.1:8000}}"

# 2. 运行 Agent（其退出码单独记录，不因 set -e 中断）
AGENT_ARGS=(--repo-path "$REPO" --task-file "$WORKDIR/task.md" --output-dir "$OUT")
if [[ -n "$MOCK_SCRIPT" ]]; then
  AGENT_ARGS+=(--mock-script "$MOCK_SCRIPT")
fi
AGENT_ARGS+=("${EXTRA_AGENT_ARGS[@]}")
bash "$AGENT_SH" "${AGENT_ARGS[@]}" > "$EV/agent_stdout.txt" 2>&1
AGENT_RC=$?
echo "$AGENT_RC" > "$EV/agent_exit_code.txt"

# 3. 独立验收（与 Agent 自报结果无关）
if bash "$CASE_DIR/test.sh" "$REPO" > "$EV/acceptance.txt" 2>&1; then
  ACCEPT_RC=0
else
  ACCEPT_RC=$?
fi
echo "$ACCEPT_RC" > "$EV/acceptance_exit_code.txt"

# 4. 汇总证据
git -C "$REPO" diff > "$EV/final.diff" 2>/dev/null || true
cp "$CASE_DIR/meta.json" "$EV/case_meta.json"
for f in agent.log trajectory.jsonl metrics.json result.json test_report.json final.patch; do
  [[ -f "$OUT/$f" ]] && cp "$OUT/$f" "$EV/$f"
done

python - "$EV/summary.json" "$AGENT_RC" "$ACCEPT_RC" <<'PY'
import json, sys
path, agent_rc, accept_rc = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
summary = {
    "case": "textkit-truncate-feature",
    "agent_exit_code": agent_rc,
    "acceptance_exit_code": accept_rc,
    "case_passed": accept_rc == 0,
    "note": "acceptance_exit_code==0 is the authoritative success signal",
}
with open(path, "w", encoding="utf-8") as fh:
    json.dump(summary, fh, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False))
PY

echo "[run_case] agent_exit=$AGENT_RC acceptance_exit=$ACCEPT_RC evidence=$EV"
# 验收通过才返回 0（Agent 自报成功不作数）
exit "$ACCEPT_RC"
