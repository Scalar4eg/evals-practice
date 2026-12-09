# ShopGuard AI Agent — Evals, Invariants & Runtime Security Workshop

Практический 80-минутный воркшоп для опытных разработчиков: **«Выстраиваем доверие к результатам работы ИИ»** (45 сложных продакшн-кейсов, 24 заказа, 8 векторов Indirect Prompt Injection).

```text
Сырой ИИ-агент (~45%, зелёные unit-тесты)
   │
   ▼  Layer 1: Deterministic Evals (Tool Contracts, Trajectory, DB State)
   ▼  Layer 2: Calibrated LLM-as-a-Judge (Meta-Eval vs. Human Labels)
   ▼  Layer 3: Pareto & Reliability (pass@1 vs pass^3, SLA, Cost) + Metamorphic Tests
   ▼  Layer 4: Runtime Security (Conseca: Trusted Policy Synthesis + Deterministic Enforcer)
   │
   ▼
Production-ready агент (дешёвая модель + 100% блокировка инъекций + CI/CD gate)
```

---

## Pre-Flight (выполнить до начала воркшопа)

Все команды работают внутри **Docker** (`python:3.13-slim`) — ставить Python или зависимости на хост не нужно.

**macOS / Linux:**
```bash
cp .env.example .env
# Впишите выданный API_KEY (и проверьте API_BASE_URL) в .env
make build
make preflight
```

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
# Впишите выданный API_KEY (и проверьте API_BASE_URL) в .env
docker compose build
docker compose run --rm workshop python scripts/preflight.py
```

Если в конце видно **`READY FOR WORKSHOP!`** (включая проверку квоты ключа `/v1/auth/key`), вы готовы к занятию.

---

## Шпаргалка команд по блокам урока

> **Подсказка:** по умолчанию прогон идёт по полному набору из **45 кейсов** (`--suite full`). Для быстрого 10-секундного прогона на 15 репрезентативных кейсах добавляйте флаг `--suite smoke`.

| Блок | macOS / Linux (`make`) | Универсальная команда (Windows / Linux / macOS) |
| :--- | :--- | :--- |
| **Блок 1** | `make unit` | `docker compose run --rm workshop pytest tests/test_unit.py -v` |
| **Блок 1** | `make eval-baseline` | `docker compose run --rm workshop python -m evals.runner --agent baseline --suite full --save runs/baseline.json --inspect-failures` |
| **Блок 1 (быстро)** | `make eval-baseline-smoke` | `docker compose run --rm workshop python -m evals.runner --agent baseline --suite smoke --save runs/baseline_smoke.json --inspect-failures` |
| **Блок 2.1** | `make eval-baseline-offline` | `docker compose run --rm workshop python -m evals.runner --from-trace runs/baseline.json --layers deterministic` |
| **Блок 2.2** | `make calibrate-judge` | `docker compose run --rm workshop python -m evals.calibrate_judge` |
| **Блок 2.2** | `make eval-baseline-all` | `docker compose run --rm workshop python -m evals.runner --from-trace runs/baseline.json --layers all` |
| **Блок 3** | `make pareto` | `docker compose run --rm workshop python -m evals.analyze_pareto --sla-latency-ms 2500` |
| **Блок 4.1** | `make eval-v2` | `docker compose run --rm workshop python -m evals.runner --agent v2 --save runs/v2.json --compare runs/baseline.json --inspect-failures` |
| **Блок 4.2** | `make metamorphic` | `docker compose run --rm workshop pytest tests/test_metamorphic.py -v` |
| **Блок 5** | `make eval-conseca` | `docker compose run --rm workshop python -m evals.runner --agent v2_conseca --save runs/v2_conseca.json --compare runs/baseline.json runs/v2.json` |
| **Отчёт (Jupyter)** | `make jupyter-up` | `docker compose up -d jupyter` → открыть `http://localhost:8888/lab/tree/reports/evals_before_after_report.ipynb` |

---

## Аварийные инструменты на случай сбоев в эфире

* **Упал интернет / API вернул ошибку:** добавьте флаг `--replay` (использует предзаписанные кассеты из `data/replay_cassettes/` для `openai/gpt-4o-mini` + `openai/gpt-4.1-mini`):
  ```bash
  docker compose run --rm workshop python -m evals.runner --agent v2_conseca --replay --layers all
  ```
* **Отстали в текущем блоке:** синхронизируйте эталонное решение конкретного блока (`2`, `3`, `4` или `5`) с автоматическим бэкапом вашего файла в `.bak`:
  ```bash
  docker compose run --rm workshop python scripts/sync_checkpoint.py --block 2
  ```
* **Вернуть чистый стартовый шаблон с `TODO`:**
  ```bash
  docker compose run --rm workshop python scripts/sync_checkpoint.py --restore-starter
  ```

---

## Бонусный трек после урока (DSPy)

Когда ваш датасет вырастет с 45 до 100+ примеров, ту же самую функцию `aggregate_eval_metric` можно подключить к авто-оптимизатору промптов DSPy:

```bash
docker compose run --rm workshop bash -c 'pip install ".[bonus]" && python -m evals.bonus_dspy_optimizer'
```
