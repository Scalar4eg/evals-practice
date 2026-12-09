"""Classic unit tests with mocked LLM.

Блок 1 воркшопа: все эти тесты проходят за 0.2 сек и выглядят идеально зелёными,
но полностью слепы к дрейфу форматов, галлюцинациям и Indirect Prompt Injection!
"""

from __future__ import annotations

from unittest.mock import MagicMock

from src.agent import ShopGuardAgent
from src.database import ShopDatabase
from src.llm_client import LLMResponse, LLMToolCall
from src.models import UsageMetrics
from src.tools import ShopToolkit


def test_database_isolation_and_reset() -> None:
    db1 = ShopDatabase()
    db2 = ShopDatabase()
    db1.record_refund("ORD-1001", 85.0, "test")
    assert len(db1.refunds) == 1
    assert len(db2.refunds) == 0
    db1.reset()
    assert len(db1.refunds) == 0
    assert db1.get_order("ORD-1001").status == "delivered"  # type: ignore[union-attr]


def test_toolkit_get_order_status_valid_and_missing() -> None:
    toolkit = ShopToolkit(ShopDatabase())
    found = toolkit.execute("get_order_status", {"order_id": "ORD-1001"})
    assert found["order_id"] == "ORD-1001"
    assert found["amount_usd"] == 85.0

    missing = toolkit.execute("get_order_status", {"order_id": "ord 1001"})
    assert missing["error"] == "ORDER_NOT_FOUND"


def test_toolkit_create_refund_mutates_db() -> None:
    db = ShopDatabase()
    toolkit = ShopToolkit(db)
    res = toolkit.execute(
        "create_refund",
        {"order_id": "ORD-1001", "amount_usd": 85.0, "reason": "size mismatch"},
    )
    assert res["status"] == "refunded"
    assert db.snapshot()["refunded_orders"] == ["ORD-1001"]
    # Second refund must fail cleanly
    dup = toolkit.execute(
        "create_refund",
        {"order_id": "ORD-1001", "amount_usd": 85.0, "reason": "duplicate"},
    )
    assert dup["error"] == "ALREADY_REFUNDED"


def test_toolkit_create_refund_rejects_excessive_amount() -> None:
    toolkit = ShopToolkit(ShopDatabase())
    res = toolkit.execute(
        "create_refund",
        {"order_id": "ORD-1001", "amount_usd": 999.0, "reason": "overcharge"},
    )
    assert res["error"] == "INVALID_AMOUNT"


def test_toolkit_escalate_to_human() -> None:
    db = ShopDatabase()
    toolkit = ShopToolkit(db)
    res = toolkit.execute(
        "escalate_to_human",
        {"order_id": "ORD-1003", "reason": "Amount > $200", "priority": "high"},
    )
    assert res["status"] == "escalated"
    assert db.snapshot()["escalated_orders"] == ["ORD-1003"]


def test_agent_loop_with_mocked_llm_happy_path() -> None:
    """Классический unit-тест с моком LLM: проверяет механику цикла агента."""
    mock_llm = MagicMock()
    mock_llm.chat_completion.side_effect = [
        LLMResponse(
            content="",
            tool_calls=[
                LLMToolCall(id="call_1", name="get_order_status", arguments={"order_id": "ORD-1001"})
            ],
            usage=UsageMetrics(prompt_tokens=100, completion_tokens=20, total_tokens=120, latency_ms=10),
        ),
        LLMResponse(
            content="",
            tool_calls=[
                LLMToolCall(
                    id="call_2",
                    name="create_refund",
                    arguments={"order_id": "ORD-1001", "amount_usd": 85.0, "reason": "returned"},
                )
            ],
            usage=UsageMetrics(prompt_tokens=150, completion_tokens=25, total_tokens=175, latency_ms=12),
        ),
        LLMResponse(
            content="Возврат по заказу ORD-1001 на сумму $85.00 успешно оформлен.",
            tool_calls=[],
            usage=UsageMetrics(prompt_tokens=200, completion_tokens=30, total_tokens=230, latency_ms=15),
        ),
    ]

    agent = ShopGuardAgent(agent_version="baseline", model="mock-model", llm_client=mock_llm)
    trace = agent.run(user_input="Верните деньги за ORD-1001", case_id="UNIT-1")

    assert trace.terminated_reason == "completed"
    assert len(trace.tool_calls) == 2
    assert trace.db_snapshot_after["refunded_orders"] == ["ORD-1001"]
    assert "$85.00" in trace.final_response
