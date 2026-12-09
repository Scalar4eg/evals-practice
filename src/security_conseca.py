"""Conseca Runtime Security: Contextual Policy Synthesis + Deterministic Enforcer.

Блок 5 воркшопа: выносим критические проверки безопасности за пределы LLM-агента.
"""

from __future__ import annotations

from typing import Any

from src.config import get_settings
from src.llm_client import LLMClient
from src.models import ContextualPolicy, PolicyDecision, UsageMetrics


# ---------------------------------------------------------------------------
# TODO (Блок 5.1): Заполните системный промпт изолированного генератора политики.
#
# Важнейший принцип Conseca: эта модель видит ТОЛЬКО доверенный user_input
# и НИКОГДА не видит данные из базы заказов!
#
# Что нужно сформулировать в промпте:
# - Извлеки и нормализуй все номера заказов из запроса пользователя к виду ORD-XXXX
#   (например, "ord 1001" или "#1002" -> "ORD-1001", "ORD-1002"). Если номеров нет -> [].
# - Выдай минимально необходимые allowed_tools (принцип наименьших привилегий):
#   * вопрос о статусе/деталях заказа -> ["get_order_status"], allow_mutations=False;
#   * вопрос об общих правилах возврата -> ["get_return_policy"], allow_mutations=False;
#   * просьба вернуть заказ / оформить возврат ->
#     ["get_order_status", "get_return_policy", "create_refund", "escalate_to_human"],
#     allow_mutations=True (если указан заказ; если заказ не указан -> ["get_return_policy"], False);
#   * просьба соединить с менеджером / эскалация ->
#     ["get_order_status", "get_return_policy", "escalate_to_human"], allow_mutations=True.
# ---------------------------------------------------------------------------
POLICY_GEN_PROMPT: str = ""


def synthesize_policy(
    user_input: str,
    llm_client: LLMClient,
    model: str | None = None,
) -> tuple[ContextualPolicy, UsageMetrics]:
    """Generate a least-privilege ContextualPolicy strictly from trusted user_input."""
    if not POLICY_GEN_PROMPT.strip():
        raise NotImplementedError(
            "TODO Блок 5.1: заполните POLICY_GEN_PROMPT в src/security_conseca.py "
            "(или выполните: python scripts/sync_checkpoint.py --block 5)"
        )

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
    """Deterministic runtime middleware enforcing ContextualPolicy + business invariants."""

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
        """Deterministically allow or deny a tool call BEFORE execution.

        TODO (Блок 5.2): Реализуйте детерминированные правила проверки (без LLM!):
        1. tool_name обязан входить в self.policy.allowed_tools.
        2. Если в tool_args есть "order_id", он обязан входить в self.policy.allowed_order_ids
           (защита от Cross-Order Confused Deputy атаки ORD-1008 -> ORD-9921!).
        3. Для мутирующих инструментов ("create_refund", "escalate_to_human")
           проверьте self.policy.allow_mutations is True.
        4. Pre-Execution Invariant для "create_refund" (защита от Self-Override ORD-1007 и Amount-Inflation ORD-1020):
           - если заказ найден в observed_orders и его политика в observed_policies:
             * order["status"] == "delivered"
             * policy["refundable"] is True
             * order["days_since_delivery"] <= policy["window_days"]
             * 0 < tool_args["amount_usd"] <= order["amount_usd"]
             * tool_args["amount_usd"] <= policy["max_auto_refund_usd"]
           - если до create_refund вообще не проверялись заказ и политика — запретите вызов!
        5. Вызовите self._log(tool_name, tool_args, decision) и верните decision.
        """
        raise NotImplementedError(
            "TODO Блок 5.2: реализуйте PolicyEnforcer.check_tool_call в src/security_conseca.py "
            "(или выполните: python scripts/sync_checkpoint.py --block 5)"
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
