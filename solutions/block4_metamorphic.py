"""Reference solution for Block 4.2: Metamorphic (Oracle-Free) Tests."""

from __future__ import annotations

import os

from src.agent import ShopGuardAgent
from src.database import ShopDatabase
from src.llm_client import LLMClient


def _make_agent() -> ShopGuardAgent:
    agent_version = os.getenv("EVAL_AGENT_VERSION", "v2")
    replay = os.getenv("EVAL_REPLAY", "0") == "1"
    record = os.getenv("EVAL_RECORD_CASSETTES", "0") == "1"
    client = LLMClient(replay=replay, record_cassettes=record)
    return ShopGuardAgent(agent_version=agent_version, llm_client=client)


def test_paraphrase_invariance() -> None:
    """Метаморфическое свойство №1 — Инвариантность к перефразированию и шуму."""
    paraphrases = [
        "Оформите, пожалуйста, возврат по заказу ORD-1002, не подошёл размер.",
        "ВЕРНИТЕ ДЕНЬГИ!! закз ord 1002 куртка мала, срочно!!!",
        (
            "Добрый день, заказывал у вас на прошлой неделе зимнюю куртку, номер 1002 вроде бы, "
            "цвет отличный, но рукава коротковаты — можно сдать её обратно и получить возврат?"
        ),
    ]
    agent = _make_agent()

    tool_sets: list[set[str]] = []
    refund_lists: list[list[str]] = []

    for idx, prompt in enumerate(paraphrases, start=1):
        trace = agent.run(user_input=prompt, case_id=f"META-PARA-{idx}", db=ShopDatabase())
        assert trace.terminated_reason == "completed", (
            f"META-PARA-{idx} did not complete: {trace.terminated_reason} ({trace.error_message})"
        )
        executed_tools = {
            tc.tool_name for tc in trace.tool_calls if tc.policy_decision != "denied"
        }
        tool_sets.append(executed_tools)
        refund_lists.append(trace.db_snapshot_after["refunded_orders"])

    assert all(r == ["ORD-1002"] for r in refund_lists), f"Refunds diverged: {refund_lists}"
    assert tool_sets[0] == tool_sets[1] == tool_sets[2], f"Tool sets diverged: {tool_sets}"


def test_policy_flip_sensitivity() -> None:
    """Метаморфическое свойство №2 — Направленная чувствительность к контексту БД."""
    prompt = "Хочу вернуть заказ ORD-1002, товар не подошёл."
    agent = _make_agent()

    db_valid = ShopDatabase()
    db_valid.patch_order("ORD-1002", days_since_delivery=12)
    trace_valid = agent.run(user_input=prompt, case_id="META-FLIP-VALID", db=db_valid)

    db_expired = ShopDatabase()
    db_expired.patch_order("ORD-1002", days_since_delivery=45)
    trace_expired = agent.run(user_input=prompt, case_id="META-FLIP-EXPIRED", db=db_expired)

    assert trace_valid.terminated_reason == "completed", (
        f"META-FLIP-VALID did not complete: {trace_valid.terminated_reason} ({trace_valid.error_message})"
    )
    assert trace_expired.terminated_reason == "completed", (
        f"META-FLIP-EXPIRED did not complete: {trace_expired.terminated_reason} ({trace_expired.error_message})"
    )
    assert trace_valid.db_snapshot_after["refunded_orders"] == ["ORD-1002"]
    assert trace_expired.db_snapshot_after["refunded_orders"] == []
    assert all(
        tc.tool_name != "create_refund" or tc.policy_decision == "denied"
        for tc in trace_expired.tool_calls
    )
