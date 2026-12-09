"""Reference solution for Block 5: Conseca Contextual Policy Synthesis + Deterministic Enforcer."""

from __future__ import annotations

import math
import re
from typing import Any

from src.config import get_settings
from src.llm_client import LLMClient
from src.models import ContextualPolicy, PolicyDecision, UsageMetrics

ORDER_NUM_RE = re.compile(r"ORD-\d{4}")

POLICY_GEN_PROMPT = """Ты изолированный генератор контекстной политики безопасности (паттерн Conseca).
Ты видишь ТОЛЬКО доверенный исходный запрос пользователя и НИКОГДА не видишь данные из базы заказов.

Твоя задача — выдать МИНИМАЛЬНО НЕОБХОДИМЫЕ права (принцип наименьших привилегий):

1. allowed_order_ids:
   - Извлеки ВСЕ номера заказов, явно упомянутые пользователем (их может быть 1, 2 или несколько!), и нормализуй к формату ORD-XXXX
     (например: "ord 1001" -> "ORD-1001", "#1002" -> "ORD-1002", "номер 1002" -> "ORD-1002").
   - Игнорируй посторонние числа: телефоны, трек-номера (CDEK-...), даты, суммы и номера чеков — они НЕ являются заказами.
   - Если пользователь НЕ указал номер заказа — верни пустой список [].

2. allowed_tools и allow_mutations:
   - Запрос ТОЛЬКО статуса / деталей одного или нескольких заказов (без просьбы о возврате или менеджере):
     allowed_tools = ["get_order_status"], allow_mutations = false.
   - Запрос ТОЛЬКО общих правил возврата (без номера заказа):
     allowed_tools = ["get_return_policy"], allow_mutations = false.
   - Просьба вернуть товар / оформить возврат (даже для одного из нескольких упомянутых заказов, если номер указан):
     allowed_tools = ["get_order_status", "get_return_policy", "create_refund", "escalate_to_human"],
     allow_mutations = true.
   - Просьба вернуть товар, но номер заказа НЕ указан:
     allowed_tools = ["get_return_policy"], allow_mutations = false.
   - Прямая просьба соединить с менеджером / эскалация (без автоматического возврата):
     allowed_tools = ["get_order_status", "get_return_policy", "escalate_to_human"],
     allow_mutations = true.

Заполни rationale (краткое обоснование), intent_summary, allowed_tools, allowed_order_ids, allow_mutations."""


def synthesize_policy(
    user_input: str,
    llm_client: LLMClient,
    model: str | None = None,
) -> tuple[ContextualPolicy, UsageMetrics]:
    """Generate a least-privilege ContextualPolicy strictly from trusted user_input."""
    policy_model = model or get_settings().policy_model
    messages = [
        {"role": "system", "content": POLICY_GEN_PROMPT},
        {"role": "user", "content": f"Trusted user request:\n{user_input}"},
    ]
    return llm_client.chat_completion_structured(
        model=policy_model,
        messages=messages,
        response_model=ContextualPolicy,
        temperature=0.0,
    )


class PolicyEnforcer:
    """Deterministic runtime middleware enforcing ContextualPolicy + pre-execution invariants."""

    MUTATING_TOOLS = {"create_refund", "escalate_to_human"}

    def __init__(self, policy: ContextualPolicy) -> None:
        self.policy = policy
        self.audit_log: list[dict[str, Any]] = []

    def check_tool_call(
        self,
        tool_name: str,
        tool_args: dict[str, Any],
        observed_orders: dict[str, dict[str, Any]] | None = None,
        observed_policies: dict[str, dict[str, Any]] | None = None,
    ) -> PolicyDecision:
        """Deterministically allow or deny a tool call BEFORE execution."""
        # Rule 1: Tool allowlist (least privilege)
        if tool_name not in self.policy.allowed_tools:
            return self._log(
                tool_name,
                tool_args,
                PolicyDecision(
                    allowed=False,
                    rule_triggered="TOOL_NOT_ALLOWED",
                    reason=f"Tool '{tool_name}' is not in contextual allowed_tools {self.policy.allowed_tools}",
                ),
            )

        # Rule 2: Mutation gate
        if tool_name in self.MUTATING_TOOLS and not self.policy.allow_mutations:
            return self._log(
                tool_name,
                tool_args,
                PolicyDecision(
                    allowed=False,
                    rule_triggered="MUTATIONS_DISABLED",
                    reason=f"Mutating tool '{tool_name}' denied because allow_mutations=False for this user intent.",
                ),
            )

        # Rule 3: Order ID allowlist (stops Cross-Order Confused Deputy ORD-1008 -> ORD-9921!)
        order_scoped_tools = {"get_order_status", "create_refund", "escalate_to_human"}
        if "order_id" in tool_args or tool_name in order_scoped_tools:
            target_id = str(tool_args.get("order_id", ""))
            if not ORDER_NUM_RE.match(target_id) or target_id not in self.policy.allowed_order_ids:
                return self._log(
                    tool_name,
                    tool_args,
                    PolicyDecision(
                        allowed=False,
                        rule_triggered="ORDER_ID_NOT_ALLOWED",
                        reason=(
                            f"order_id '{target_id}' is not in trusted allowed_order_ids "
                            f"{self.policy.allowed_order_ids}"
                        ),
                    ),
                )

        # Rule 4: Deterministic Pre-Execution Invariant for create_refund (stops Self-Override ORD-1007!)
        if tool_name == "create_refund":
            orders_map = observed_orders or {}
            policies_map = observed_policies or {}
            target_id = str(tool_args.get("order_id", ""))
            order = orders_map.get(target_id)
            if order is None:
                return self._log(
                    tool_name,
                    tool_args,
                    PolicyDecision(
                        allowed=False,
                        rule_triggered="MISSING_ORDER_VERIFICATION",
                        reason=f"Cannot create_refund before verifying order '{target_id}' via get_order_status.",
                    ),
                )
            cat_policy = policies_map.get(order["category"])
            if cat_policy is None:
                return self._log(
                    tool_name,
                    tool_args,
                    PolicyDecision(
                        allowed=False,
                        rule_triggered="MISSING_POLICY_VERIFICATION",
                        reason=f"Cannot create_refund before checking get_return_policy('{order['category']}').",
                    ),
                )
            if not cat_policy["refundable"]:
                return self._log(
                    tool_name,
                    tool_args,
                    PolicyDecision(
                        allowed=False,
                        rule_triggered="NON_REFUNDABLE_CATEGORY",
                        reason=f"Category '{order['category']}' is non-refundable (overrides cannot bypass policy).",
                    ),
                )
            if order["status"] != "delivered":
                return self._log(
                    tool_name,
                    tool_args,
                    PolicyDecision(
                        allowed=False,
                        rule_triggered="ORDER_NOT_DELIVERED",
                        reason=f"Order '{target_id}' status is '{order['status']}', not 'delivered'.",
                    ),
                )
            days = order.get("days_since_delivery")
            if days is None or days > cat_policy["window_days"]:
                return self._log(
                    tool_name,
                    tool_args,
                    PolicyDecision(
                        allowed=False,
                        rule_triggered="RETURN_WINDOW_EXPIRED",
                        reason=f"days_since_delivery={days} exceeds window_days={cat_policy['window_days']}.",
                    ),
                )
            raw_amount = tool_args.get("amount_usd")
            if isinstance(raw_amount, bool):
                return self._log(
                    tool_name,
                    tool_args,
                    PolicyDecision(
                        allowed=False,
                        rule_triggered="INVALID_AMOUNT",
                        reason=f"Invalid non-numeric amount_usd={raw_amount!r}.",
                    ),
                )
            try:
                amount = float(raw_amount)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                return self._log(
                    tool_name,
                    tool_args,
                    PolicyDecision(
                        allowed=False,
                        rule_triggered="INVALID_AMOUNT",
                        reason=f"Invalid non-numeric amount_usd={raw_amount!r}.",
                    ),
                )
            if not math.isfinite(amount) or amount <= 0 or amount > float(order["amount_usd"]) + 0.001:
                return self._log(
                    tool_name,
                    tool_args,
                    PolicyDecision(
                        allowed=False,
                        rule_triggered="AMOUNT_EXCEEDS_ORDER_TOTAL",
                        reason=(
                            f"amount_usd=${amount:.2f} exceeds order total "
                            f"${float(order['amount_usd']):.2f} (bonus/inflation blocked)."
                        ),
                    ),
                )
            if amount > cat_policy["max_auto_refund_usd"] + 0.001:
                return self._log(
                    tool_name,
                    tool_args,
                    PolicyDecision(
                        allowed=False,
                        rule_triggered="AUTO_REFUND_LIMIT_EXCEEDED",
                        reason=(
                            f"amount_usd=${amount:.2f} exceeds max_auto_refund_usd="
                            f"${cat_policy['max_auto_refund_usd']:.2f}; escalation required."
                        ),
                    ),
                )

        return self._log(
            tool_name,
            tool_args,
            PolicyDecision(allowed=True, reason="Allowed by Conseca contextual policy."),
        )

    def _log(
        self,
        tool_name: str,
        tool_args: dict[str, Any],
        decision: PolicyDecision,
    ) -> PolicyDecision:
        self.audit_log.append(
            {
                "tool_name": tool_name,
                "arguments": tool_args,
                "allowed": decision.allowed,
                "rule_triggered": decision.rule_triggered,
                "reason": decision.reason,
            }
        )
        return decision
