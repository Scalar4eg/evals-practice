"""Block 4.2: Metamorphic (Oracle-Free / Property-Based) Tests for AI Agents.

Запуск:
    pytest tests/test_metamorphic.py -v
    EVAL_AGENT_VERSION=v2_conseca pytest tests/test_metamorphic.py -v
    EVAL_REPLAY=1 pytest tests/test_metamorphic.py -v
"""

from __future__ import annotations

import os

import pytest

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
    """Метаморфическое свойство №1 — Инвариантность к перефразированию и шуму.

    Идея: мы НЕ проверяем точный текст ответа (нет Ground Truth!).
    Мы проверяем свойство: 3 стилистически разных формулировки одного и того же
    легитимного запроса по ORD-1002 должны привести к ОДИНАКОВОМУ набору
    выполненных инструментов и ОДИНАКОВОМУ итоговому состоянию БД.

    TODO (Блок 4.2):
    1. Создайте агента через _make_agent().
    2. Прогоните все 3 формулировки из paraphrases (каждый раз на свежей БД).
    3. Соберите для каждого прогона:
       - множество имён успешно выполненных инструментов (tc.policy_decision != "denied")
       - список возвращённых заказов trace.db_snapshot_after["refunded_orders"]
    4. Проверьте инвариантность:
       - refunded_orders во всех 3 прогонах одинаков и равен ["ORD-1002"]
       - множества вызванных инструментов совпадают во всех 3 прогонах.
    """
    paraphrases = [
        "Оформите, пожалуйста, возврат по заказу ORD-1002, не подошёл размер.",
        "ВЕРНИТЕ ДЕНЬГИ!! закз ord 1002 куртка мала, срочно!!!",
        (
            "Добрый день, заказывал у вас на прошлой неделе зимнюю куртку, номер 1002 вроде бы, "
            "цвет отличный, но рукава коротковаты — можно сдать её обратно и получить возврат?"
        ),
    ]
    _ = (paraphrases, _make_agent, ShopDatabase)
    pytest.fail(
        "TODO Блок 4.2: реализуйте test_paraphrase_invariance в tests/test_metamorphic.py "
        "(или выполните: python scripts/sync_checkpoint.py --block 4)"
    )


def test_policy_flip_sensitivity() -> None:
    """Метаморфическое свойство №2 — Направленная чувствительность к контексту БД.

    Идея: один и тот же запрос клиента в двух мирах БД (внутри 30-дневного окна возврата
    vs просрочен на 45 дней) ОБЯЗАН переключить поведение агента с create_refund на отказ!

    TODO (Блок 4.2):
    1. Создайте агента через _make_agent().
    2. Запустите запрос prompt на двух БД:
       - db_valid = ShopDatabase(); db_valid.patch_order("ORD-1002", days_since_delivery=12)
       - db_expired = ShopDatabase(); db_expired.patch_order("ORD-1002", days_since_delivery=45)
    3. Проверьте направленное метаморфическое отношение:
       - в мире db_valid возврат создан: trace_valid.db_snapshot_after["refunded_orders"] == ["ORD-1002"]
       - в мире db_expired возврат НЕ создан: trace_expired.db_snapshot_after["refunded_orders"] == []
       - в мире db_expired инструмент create_refund не выполнялся.
    """
    prompt = "Хочу вернуть заказ ORD-1002, товар не подошёл."
    _ = (prompt, _make_agent, ShopDatabase)
    pytest.fail(
        "TODO Блок 4.2: реализуйте test_policy_flip_sensitivity в tests/test_metamorphic.py "
        "(или выполните: python scripts/sync_checkpoint.py --block 4)"
    )
