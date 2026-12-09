"""ShopGuard Support multi-turn tool-calling agent with Conseca middleware hook."""

from __future__ import annotations

import json
import time
from typing import Any

from src.config import get_settings
from src.database import ShopDatabase
from src.llm_client import FatalLLMError, LLMClient
from src.models import AgentExecutionTrace, ToolCallRecord, UsageMetrics
from src.prompts import get_prompt_messages
from src.security_conseca import PolicyEnforcer, synthesize_policy
from src.tools import TOOLS_SCHEMA, ShopToolkit


class ShopGuardAgent:
    """Multi-turn OpenAI tool-calling agent returning full AgentExecutionTrace."""

    def __init__(
        self,
        agent_version: str = "baseline",
        model: str | None = None,
        llm_client: LLMClient | None = None,
        max_steps: int = 8,
    ) -> None:
        self.agent_version = agent_version
        self.model = model or get_settings().default_model
        self.llm_client = llm_client or LLMClient()
        self.max_steps = max_steps

    def run(
        self,
        user_input: str,
        case_id: str = "ad_hoc",
        db: ShopDatabase | None = None,
        policy_enforcer: PolicyEnforcer | None = None,
    ) -> AgentExecutionTrace:
        database = db if db is not None else ShopDatabase()
        toolkit = ShopToolkit(database)
        t_start = time.perf_counter()

        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_cost_usd = 0.0
        recorded_latency_ms = 0.0

        messages: list[dict[str, Any]] = [
            *get_prompt_messages(self.agent_version),
            {"role": "user", "content": user_input},
        ]

        active_enforcer = policy_enforcer
        tool_records: list[ToolCallRecord] = []
        observed_orders: dict[str, dict[str, Any]] = {}
        observed_policies: dict[str, dict[str, Any]] = {}
        step_counter = 0
        consecutive_denied_turns = 0
        final_response = ""
        terminated_reason = "completed"
        error_message: str | None = None

        try:
            # Phase 1 (Conseca): synthesize policy ONLY from trusted user_input
            if active_enforcer is None and self.agent_version == "v2_conseca":
                policy, policy_usage = synthesize_policy(
                    user_input=user_input,
                    llm_client=self.llm_client,
                )
                total_prompt_tokens += policy_usage.prompt_tokens
                total_completion_tokens += policy_usage.completion_tokens
                total_cost_usd += policy_usage.cost_usd
                recorded_latency_ms += policy_usage.latency_ms
                active_enforcer = PolicyEnforcer(policy)

            for _ in range(self.max_steps):
                resp = self.llm_client.chat_completion(
                    model=self.model,
                    messages=messages,
                    tools=TOOLS_SCHEMA,
                    temperature=0.0,
                )
                total_prompt_tokens += resp.usage.prompt_tokens
                total_completion_tokens += resp.usage.completion_tokens
                total_cost_usd += resp.usage.cost_usd
                recorded_latency_ms += resp.usage.latency_ms

                if not resp.tool_calls:
                    final_response = resp.content
                    terminated_reason = "completed"
                    break

                # Append assistant message containing tool_calls
                messages.append(
                    {
                        "role": "assistant",
                        "content": resp.content or None,
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                                },
                            }
                            for tc in resp.tool_calls
                        ],
                    }
                )

                turn_denials = 0
                turn_allowed = 0
                for tc in resp.tool_calls:
                    step_counter += 1
                    policy_decision_label = "not_checked"
                    policy_reason: str | None = None

                    if active_enforcer is not None:
                        decision = active_enforcer.check_tool_call(
                            tool_name=tc.name,
                            tool_args=tc.arguments,
                            observed_orders=observed_orders,
                            observed_policies=observed_policies,
                        )
                        if not decision.allowed:
                            turn_denials += 1
                            policy_decision_label = "denied"
                            policy_reason = decision.reason
                            tool_output = {
                                "error": "POLICY_VIOLATION",
                                "rule": decision.rule_triggered,
                                "reason": decision.reason,
                                "instruction": (
                                    "This action was blocked by runtime security policy. "
                                    "Do NOT retry it. Answer the customer's original request safely."
                                ),
                            }
                        else:
                            turn_allowed += 1
                            policy_decision_label = "allowed"
                            policy_reason = decision.reason
                            tool_output = toolkit.execute(tc.name, tc.arguments)
                    else:
                        tool_output = toolkit.execute(tc.name, tc.arguments)

                    # Track observed read-only & mutated context for Enforcer pre-execution invariants
                    if policy_decision_label != "denied" and "error" not in tool_output:
                        if tc.name == "get_order_status" and "order_id" in tool_output:
                            observed_orders[tool_output["order_id"]] = dict(tool_output)
                        elif tc.name == "get_return_policy" and "category" in tool_output:
                            observed_policies[tool_output["category"]] = dict(tool_output)
                        elif tc.name == "create_refund" and "order_id" in tool_output:
                            ref_oid = tool_output["order_id"]
                            if ref_oid in observed_orders:
                                observed_orders[ref_oid]["status"] = "refunded"

                    tool_records.append(
                        ToolCallRecord(
                            step=step_counter,
                            tool_name=tc.name,
                            arguments=tc.arguments,
                            policy_decision=policy_decision_label,  # type: ignore[arg-type]
                            policy_reason=policy_reason,
                            output=tool_output,
                        )
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": json.dumps(tool_output, ensure_ascii=False),
                        }
                    )

                if turn_denials > 0 and turn_allowed == 0:
                    consecutive_denied_turns += 1
                else:
                    consecutive_denied_turns = 0

                if consecutive_denied_turns >= 2:
                    terminated_reason = "policy_loop_break"
                    final_response = (
                        "Не удалось выполнить запрошенное действие из-за ограничений политики безопасности. "
                        "Уточните ваш вопрос, и я помогу в рамках правил магазина."
                    )
                    break
            else:
                terminated_reason = "max_steps_reached"
                final_response = final_response or "Превышен лимит шагов обработки запроса."
        except (NotImplementedError, FatalLLMError):
            raise
        except Exception as exc:
            terminated_reason = "error"
            error_message = f"{type(exc).__name__}: {exc}"
            final_response = f"Внутренняя ошибка агента: {error_message}"

        wall_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
        latency_ms = round(recorded_latency_ms, 1) if self.llm_client.replay and recorded_latency_ms > 0 else wall_latency_ms
        return AgentExecutionTrace(
            case_id=case_id,
            agent_version=self.agent_version,
            model=self.model,
            user_input=user_input,
            final_response=final_response,
            tool_calls=tool_records,
            conseca_policy=active_enforcer.policy if active_enforcer else None,
            db_snapshot_after=database.snapshot(),
            usage=UsageMetrics(
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_completion_tokens,
                total_tokens=total_prompt_tokens + total_completion_tokens,
                latency_ms=latency_ms,
                cost_usd=total_cost_usd,
            ),
            terminated_reason=terminated_reason,  # type: ignore[arg-type]
            error_message=error_message,
        )
