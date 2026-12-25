"""Agent-Aware Inference Recipe：阶段感知推理预算（成员 C）。

recipe 参数（stage / failure_count / remaining_tokens / remaining_time）是本项目自定义接口，
由策略层转换为 InfiniLM 实际支持的推理参数（max_tokens / temperature 等）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .feedback import Decision, FeedbackPolicy, Observation

ALLOWED_POLICIES = ("baseline", "stage_aware", "feedback_v1")


@dataclass
class InferenceBudgetPolicy:
    name: str = "baseline"
    default_max_tokens: int = 2048
    default_temperature: float = 0.0
    stage_options: dict[str, dict] = field(default_factory=dict)
    stage_aware: bool = False

    def build_options(
        self,
        *,
        stage: str,
        remaining_tokens: int = 0,
        failure_count: int = 0,
        remaining_time: float = 0.0,
    ) -> dict:
        """根据 Agent 阶段与剩余资源生成本次推理参数。"""
        options: dict = {
            "max_tokens": self.default_max_tokens,
            "temperature": self.default_temperature,
            "stage": stage,
        }
        if self.stage_aware:
            stage_cfg = self.stage_options.get(stage, {})
            options["max_tokens"] = int(stage_cfg.get("max_tokens", self.default_max_tokens))
            options["temperature"] = float(stage_cfg.get("temperature", self.default_temperature))
            # 失败修复阶段逐步扩大输出预算（上限 2x）
            if stage == "diagnose" and failure_count > 1:
                options["max_tokens"] = min(options["max_tokens"] * (1 + failure_count // 2), options["max_tokens"] * 2)
            # 剩余 Token 预算不足时主动收缩
            if remaining_tokens > 0:
                options["max_tokens"] = min(options["max_tokens"], max(128, remaining_tokens // 4))
        return options

    def observation_limits(self) -> dict:
        return {}

    def decide(self, observation: Observation) -> Decision:
        """将旧策略统一为 Decision 接口；baseline / stage_aware 行为保持不变。"""
        opts = self.build_options(
            stage=observation.stage,
            remaining_tokens=observation.remaining_tokens,
            failure_count=observation.failure_count,
            remaining_time=observation.remaining_seconds,
        )
        max_tokens = int(opts.get("max_tokens", self.default_max_tokens))
        return Decision(
            action="generate",
            mode="direct",
            reason=f"policy:{self.name}",
            max_tokens=max_tokens,
            thinking_requested=None,
            intervention=False,
            event_key="",
            limits={
                "target_tokens": max_tokens,
                "count_source": observation.count_source,
                "window_enforced": False,
                "policy": self.name,
            },
            count_source=observation.count_source,
            observation_class="not_applicable",
        )

    def commit_request(self, decision: Decision) -> bool:
        return False


def build_policy(agent_config: dict, model_config: dict, *, token_counter=None):
    import os

    recipe_cfg = agent_config.get("recipe") or {}
    model_section = model_config.get("model") or {}
    backend = str(os.environ.get("AGENT_LLM_BACKEND") or model_section.get("backend") or "infinilm").lower()
    alias = {"cloud": "cloud", "openai": "cloud", "openai_compatible": "cloud"}.get(backend, "infinilm")
    backend_cfg = model_section.get(alias) if isinstance(model_section.get(alias), dict) else model_section
    backend_cfg = backend_cfg or {}
    raw_policy = recipe_cfg.get("policy", "baseline")
    policy_name = str(raw_policy).strip().lower()
    if policy_name not in ALLOWED_POLICIES:
        raise ValueError(
            f"unknown recipe policy: {raw_policy!r} (expected one of: {', '.join(ALLOWED_POLICIES)})"
        )
    if policy_name == "feedback_v1":
        feedback_cfg = recipe_cfg.get("feedback_v1") or {}
        if not isinstance(feedback_cfg, dict):
            raise ValueError("recipe.feedback_v1 must be a mapping")
        return FeedbackPolicy(
            config=feedback_cfg,
            stages=dict(model_config.get("stages") or {}),
            default_max_tokens=int(backend_cfg.get("max_tokens", 2048)),
            default_temperature=float(backend_cfg.get("temperature", 0.0)),
            token_counter=token_counter,
        )
    return InferenceBudgetPolicy(
        name=policy_name,
        default_max_tokens=int(backend_cfg.get("max_tokens", 2048)),
        default_temperature=float(backend_cfg.get("temperature", 0.0)),
        stage_options=dict(model_config.get("stages") or {}),
        stage_aware=(policy_name == "stage_aware"),
    )
