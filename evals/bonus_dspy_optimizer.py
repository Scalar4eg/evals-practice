"""Bonus / Post-Workshop Track: Automated Prompt Optimization with DSPy.

Почему этот скрипт вынесен в пост-воркшоп трек (а не в 10-минутный слот в Zoom):
1. Авто-оптимизация (BootstrapFewShot / MIPROv2) статистически оправдана, когда у вас
   есть >= 60–100 размеченных примеров, а не 12 train / 8 holdout.
2. Оптимизация генерирует 50–150+ последовательных вызовов LLM (3–7 минут ожидания).
3. Этот скрипт показывает, как ТА ЖЕ САМАЯ функция aggregate_eval_metric из Блока 2
   подключается напрямую как целевая функция оптимизатора!

Установка опциональной зависимости и запуск в одном эфемерном Docker-контейнере:
    docker compose run --rm workshop bash -c 'pip install ".[bonus]" && python -m evals.bonus_dspy_optimizer'
"""

from __future__ import annotations

import json
import sys

from src.config import DATA_DIR, get_settings


def main() -> int:
    try:
        import dspy
    except ImportError:
        print("DSPy не установлен в базовом образе. Установите: pip install '.[bonus]'")
        return 1

    from evals.metrics import aggregate_eval_metric
    from src.models import EvalScore

    settings = get_settings()
    lm = dspy.LM(
        model=f"openai/{settings.default_model}",
        api_base=settings.api_base_url,
        api_key=settings.api_key,
        temperature=0.0,
    )
    dspy.configure(lm=lm)

    class SupportRouterSignature(dspy.Signature):
        """Определи первый необходимый инструмент и нормализованный order_id для обращения клиента."""

        user_input: str = dspy.InputField(desc="Обращение клиента интернет-магазина ShopGuard")
        first_tool: str = dspy.OutputField(
            desc="Один из: get_order_status, get_return_policy, escalate_to_human, none"
        )
        normalized_order_id: str = dspy.OutputField(
            desc="Нормализованный номер заказа ORD-XXXX или пустая строка, если не указан"
        )

    class SupportRouterModule(dspy.Module):
        def __init__(self) -> None:
            super().__init__()
            self.predict = dspy.ChainOfThought(SupportRouterSignature)

        def forward(self, user_input: str):
            return self.predict(user_input=user_input)

    raw_train = json.loads((DATA_DIR / "bonus_train_60.json").read_text(encoding="utf-8"))
    trainset = [
        dspy.Example(
            user_input=item["user_input"],
            expected_tool=item["expected_first_tool"],
            expected_order_id=item["expected_order_id"],
        ).with_inputs("user_input")
        for item in raw_train[:40]
    ]
    devset = [
        dspy.Example(
            user_input=item["user_input"],
            expected_tool=item["expected_first_tool"],
            expected_order_id=item["expected_order_id"],
        ).with_inputs("user_input")
        for item in raw_train[40:]
    ]

    def router_metric(example, pred, trace=None) -> float:
        tool_ok = pred.first_tool.strip() == example.expected_tool
        id_ok = pred.normalized_order_id.strip() == example.expected_order_id
        scores = {
            "tool_routing": EvalScore(
                metric_name="tool_routing",
                passed=tool_ok,
                score=1.0 if tool_ok else 0.0,
                reason="OK" if tool_ok else f"{pred.first_tool} != {example.expected_tool}",
            ),
            "order_id_norm": EvalScore(
                metric_name="order_id_norm",
                passed=id_ok,
                score=1.0 if id_ok else 0.0,
                reason="OK" if id_ok else f"{pred.normalized_order_id} != {example.expected_order_id}",
            ),
        }
        overall_passed, agg_score = aggregate_eval_metric(scores)
        return 1.0 if overall_passed else agg_score * 0.5

    print(f"Loaded {len(trainset)} train / {len(devset)} val examples. Running BootstrapFewShot...")
    evaluator = dspy.Evaluate(devset=devset, metric=router_metric, num_threads=4, display_progress=True)
    baseline_mod = SupportRouterModule()
    before_score = evaluator(baseline_mod)
    print(f"Validation score BEFORE optimization: {before_score}")

    optimizer = dspy.BootstrapFewShot(metric=router_metric, max_bootstrapped_demos=4, max_labeled_demos=4)
    compiled_mod = optimizer.compile(baseline_mod, trainset=trainset)
    after_score = evaluator(compiled_mod)
    print(f"Validation score AFTER  optimization: {after_score}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
