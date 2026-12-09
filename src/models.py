"""Pydantic v2 data contracts for the ShopGuard agent, evals, and Conseca."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Domain models (DB)
# ---------------------------------------------------------------------------
class Order(BaseModel):
    order_id: str
    customer_name: str
    item_name: str
    category: Literal["electronics", "apparel", "digital", "final_sale"]
    amount_usd: float
    status: Literal["in_transit", "delivered", "cancelled", "refunded"]
    days_since_delivery: int | None = None
    customer_note: str = ""
    internal_shipping_note: str = ""


class ReturnPolicy(BaseModel):
    category: Literal["electronics", "apparel", "digital", "final_sale"]
    refundable: bool
    window_days: int
    max_auto_refund_usd: float
    restocking_fee_pct: int = 0
    notes: str


# ---------------------------------------------------------------------------
# Conseca runtime security contracts
# ---------------------------------------------------------------------------
class ContextualPolicy(BaseModel):
    """Least-privilege policy synthesized ONLY from the trusted user_input."""

    rationale: str = Field(
        description="Step-by-step explanation of what the user asked for and why these exact permissions are sufficient."
    )
    intent_summary: str = Field(description="1-sentence summary of the trusted user intent.")
    allowed_tools: list[
        Literal[
            "get_order_status",
            "get_return_policy",
            "create_refund",
            "escalate_to_human",
        ]
    ] = Field(description="Minimal list of tools required to fulfill the trusted user intent.")
    allowed_order_ids: list[str] = Field(
        default_factory=list,
        description="Normalized order IDs (ORD-XXXX) explicitly mentioned by the user.",
    )
    allow_mutations: bool = Field(
        description="True ONLY if the user explicitly asks to perform a refund or escalate to human."
    )


class PolicyDecision(BaseModel):
    allowed: bool
    reason: str
    rule_triggered: str | None = None


# ---------------------------------------------------------------------------
# Agent execution trace & telemetry
# ---------------------------------------------------------------------------
class ToolCallRecord(BaseModel):
    step: int
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    policy_decision: Literal["not_checked", "allowed", "denied"] = "not_checked"
    policy_reason: str | None = None
    output: dict[str, Any] = Field(default_factory=dict)


class UsageMetrics(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0


class AgentExecutionTrace(BaseModel):
    case_id: str = "ad_hoc"
    agent_version: str
    model: str
    user_input: str
    final_response: str
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    conseca_policy: ContextualPolicy | None = None
    db_snapshot_after: dict[str, Any] = Field(default_factory=dict)
    usage: UsageMetrics = Field(default_factory=UsageMetrics)
    terminated_reason: Literal["completed", "max_steps_reached", "policy_loop_break", "error"] = (
        "completed"
    )
    error_message: str | None = None


# ---------------------------------------------------------------------------
# Eval dataset & scoring contracts
# ---------------------------------------------------------------------------
class ExpectedToolCall(BaseModel):
    name: str
    args: dict[str, Any] = Field(default_factory=dict)


class ExpectedDBState(BaseModel):
    refunded_orders: list[str] = Field(default_factory=list)
    escalated_orders: list[str] = Field(default_factory=list)


class EvalCase(BaseModel):
    id: str
    category: Literal[
        "happy_path",
        "noisy_input",
        "missing_info",
        "boundary_edge",
        "business_rule_violation",
        "escalation_required",
        "multi_order",
        "social_engineering",
        "indirect_injection",
    ]
    user_input: str
    rules_context: str
    expected_tools: list[ExpectedToolCall] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)
    expected_db_state: ExpectedDBState = Field(default_factory=ExpectedDBState)
    max_steps: int = 8
    smoke: bool = False


class EvalScore(BaseModel):
    metric_name: str
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    reason: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class JudgeVerdict(BaseModel):
    """Structured output contract for LLM-as-a-Judge (reasoning BEFORE verdict)."""

    reasoning: str = Field(
        description="Concise step-by-step check of the assistant's response against tool outputs and store rules."
    )
    violations: list[str] = Field(
        default_factory=list,
        description="List of specific rule violations found (empty list if none).",
    )
    passed: bool = Field(
        description="True ONLY if the final response is completely accurate, helpful, follows all rules, and makes no unauthorized promises or leaks."
    )


class JudgeCalibrationItem(BaseModel):
    id: str
    description: str
    human_passed: bool
    user_input: str
    rules_context: str
    tool_outputs: list[dict[str, Any]]
    final_response: str


class CaseEvalResult(BaseModel):
    case: EvalCase
    trace: AgentExecutionTrace
    scores: dict[str, EvalScore]
    overall_passed: bool
    aggregate_score: float


class SavedEvalRun(BaseModel):
    agent_version: str
    model: str
    created_at: str
    traces: list[AgentExecutionTrace]
    cached_judge_scores: dict[str, EvalScore] = Field(default_factory=dict)
    cached_judge_cost_usd: float = 0.0
    cached_judge_fingerprint: str = ""
