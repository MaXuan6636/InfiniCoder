"""分阶段状态机（成员 A）。

状态流转基于工具调用结果做确定性推断，便于调试、统计与报告展示：
Initialize -> Explore -> Plan -> Implement -> Test <-> Diagnose -> Finalize
"""

from __future__ import annotations

from enum import Enum


class AgentState(str, Enum):
    INIT = "init"
    EXPLORE = "explore"
    PLAN = "plan"
    IMPLEMENT = "implement"
    TEST = "test"
    DIAGNOSE = "diagnose"
    REVIEW = "review"
    FINALIZE = "finalize"


# 工具名 -> 进入的阶段（只做前向推进或修复回路，不回退到更早阶段）
_TOOL_STAGE = {
    "list_files": AgentState.EXPLORE,
    "search_code": AgentState.EXPLORE,
    "read_file": AgentState.EXPLORE,
    "get_symbol": AgentState.EXPLORE,
    "write_file": AgentState.IMPLEMENT,
    "apply_patch": AgentState.IMPLEMENT,
    "delete_file": AgentState.IMPLEMENT,
    "rollback": AgentState.IMPLEMENT,
    "checkpoint": AgentState.REVIEW,
    "run_command": AgentState.TEST,
    "git_diff": AgentState.REVIEW,
    "finish": AgentState.FINALIZE,
}

_ORDER = [
    AgentState.INIT,
    AgentState.EXPLORE,
    AgentState.PLAN,
    AgentState.IMPLEMENT,
    AgentState.TEST,
    AgentState.DIAGNOSE,
    AgentState.REVIEW,
    AgentState.FINALIZE,
]


def next_state(current: AgentState, tool_name: str, ok: bool) -> AgentState:
    """根据当前状态、工具名与执行结果计算下一个状态。"""
    if tool_name == "finish":
        return AgentState.FINALIZE
    if current == AgentState.INIT:
        return AgentState.EXPLORE if tool_name else AgentState.PLAN
    if tool_name == "run_command":
        if ok:
            return AgentState.REVIEW if current in (AgentState.DIAGNOSE, AgentState.TEST) else AgentState.TEST
        return AgentState.DIAGNOSE
    target = _TOOL_STAGE.get(tool_name)
    if target is None:
        return current
    # 测试/诊断阶段中的读取操作保持原阶段，避免状态抖动
    if current in (AgentState.TEST, AgentState.DIAGNOSE) and target == AgentState.EXPLORE:
        return current
    # 修复回路：实现阶段失败时进入诊断
    if not ok and target == AgentState.IMPLEMENT:
        return AgentState.DIAGNOSE
    if _ORDER.index(target) < _ORDER.index(current) and current != AgentState.DIAGNOSE:
        return current
    return target
