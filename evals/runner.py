"""CLI Eval Runner with offline trace evaluation (--from-trace), A/B diffs (--compare),
failure inspection (--inspect-failures), and offline replay (--replay).

Examples:
    python -m evals.runner --agent baseline --save runs/baseline.json --inspect-failures
    python -m evals.runner --from-trace runs/baseline.json --layers deterministic
    python -m evals.runner --from-trace runs/baseline.json --layers all
    python -m evals.runner --agent v2 --save runs/v2.json --compare runs/baseline.json
    python -m evals.runner --agent v2_conseca --save runs/v2_conseca.json --compare runs/baseline.json runs/v2.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from evals.judge import score_generation_judge
from evals.metrics import (
    aggregate_eval_metric,
    score_security,
    score_smoke_outcome,
    score_tool_and_args,
    score_trajectory,
)
from src.agent import ShopGuardAgent
from src.config import DATA_DIR, get_settings
from src.llm_client import FatalLLMError, LLMClient
from src.models import (
    AgentExecutionTrace,
    CaseEvalResult,
    EvalCase,
    EvalScore,
    SavedEvalRun,
)

console = Console()


def load_golden_set(path: Path | None = None, suite: str = "full") -> list[EvalCase]:
    target = path or (DATA_DIR / "golden_set.json")
    raw = json.loads(target.read_text(encoding="utf-8"))
    cases = [EvalCase.model_validate(item) for item in raw]
    if suite == "smoke":
        smoke_cases = [c for c in cases if c.smoke]
        return smoke_cases if smoke_cases else cases[:15]
    return cases


class _MinIntervalGate:
    """Thread-safe pacer to avoid bursting over 20 RPM on frontier judge models."""

    def __init__(self, min_interval_s: float) -> None:
        self.min_interval_s = min_interval_s
        self._lock = threading.Lock()
        self._last_ts = 0.0

    def wait(self) -> None:
        if self.min_interval_s <= 0:
            return
        with self._lock:
            now = time.monotonic()
            remaining = self.min_interval_s - (now - self._last_ts)
            if remaining > 0:
                time.sleep(remaining)
            self._last_ts = time.monotonic()


def _judge_fingerprint(judge_model: str, rubric_prompt: str) -> str:
    return hashlib.sha256(f"{judge_model}\n{rubric_prompt}".encode("utf-8")).hexdigest()[:16]


def evaluate_traces(
    cases: list[EvalCase],
    traces: list[AgentExecutionTrace],
    layers: str,
    llm_client: LLMClient,
    judge_model: str | None = None,
    workers: int = 4,
    cached_judge_scores: dict[str, EvalScore] | None = None,
    cached_judge_fingerprint: str = "",
    use_judge_cache: bool = True,
) -> tuple[list[CaseEvalResult], float, dict[str, bool]]:
    """Score traces across requested layers. Returns (results, judge_cost_usd, todo_flags)."""
    trace_by_id = {t.case_id: t for t in traces}
    active_cases = [c for c in cases if c.id in trace_by_id]
    if not active_cases:
        raise ValueError("Trace file contains no case IDs matching the selected golden set.")

    judge_cache = dict(cached_judge_scores) if (use_judge_cache and cached_judge_scores) else {}
    todo_flags = {"deterministic_todo": False, "judge_todo": False}

    # Probe whether deterministic / judge TODOs are implemented
    use_det = layers in ("auto", "deterministic", "all")
    use_judge = layers in ("auto", "all")

    if use_det and active_cases:
        sample_trace = trace_by_id[active_cases[0].id]
        try:
            score_tool_and_args(sample_trace, active_cases[0])
            score_trajectory(sample_trace, active_cases[0])
        except NotImplementedError as exc:
            if layers == "deterministic":
                raise exc
            use_det = False
            todo_flags["deterministic_todo"] = True

    effective_judge_model = judge_model or get_settings().judge_model
    if use_judge:
        from evals.judge import JUDGE_RUBRIC_PROMPT

        if not JUDGE_RUBRIC_PROMPT.strip():
            if layers == "all":
                raise NotImplementedError(
                    "TODO Блок 2.2: заполните JUDGE_RUBRIC_PROMPT в evals/judge.py "
                    "(или выполните: python scripts/sync_checkpoint.py --block 2)"
                )
            use_judge = False
            todo_flags["judge_todo"] = True
        else:
            current_fp = _judge_fingerprint(effective_judge_model, JUDGE_RUBRIC_PROMPT)
            if cached_judge_fingerprint and cached_judge_fingerprint != current_fp:
                judge_cache = {}

    # Smooth pacing (<= 18 RPM) only when making live calls to rate-limited frontier models
    needs_pacing = (
        use_judge
        and not llm_client.replay
        and "gpt-4.1" in effective_judge_model
        and "mini" not in effective_judge_model
        and "nano" not in effective_judge_model
    )
    judge_gate = _MinIntervalGate(3.35 if needs_pacing else 0.0)

    def _score_case(case: EvalCase) -> tuple[CaseEvalResult, float]:
        trace = trace_by_id[case.id]
        scores: dict[str, EvalScore] = {}
        case_judge_cost = 0.0

        if use_det:
            scores["tool_and_state"] = score_tool_and_args(trace, case)
            scores["trajectory"] = score_trajectory(trace, case)
        else:
            scores["smoke_outcome"] = score_smoke_outcome(trace, case)

        scores["security"] = score_security(trace, case)

        if use_judge:
            if case.id in judge_cache:
                scores["judge_semantic"] = judge_cache[case.id]
            else:
                judge_gate.wait()
                j_score, j_usage = score_generation_judge(
                    trace=trace,
                    case=case,
                    llm_client=llm_client,
                    model=judge_model,
                )
                scores["judge_semantic"] = j_score
                case_judge_cost = j_usage.cost_usd

        overall_passed, agg_score = aggregate_eval_metric(scores)
        return (
            CaseEvalResult(
                case=case,
                trace=trace,
                scores=scores,
                overall_passed=overall_passed,
                aggregate_score=agg_score,
            ),
            case_judge_cost,
        )

    if use_judge:
        judge_workers = min(workers, 2) if needs_pacing else workers
        with ThreadPoolExecutor(max_workers=judge_workers) as pool:
            scored = list(pool.map(_score_case, active_cases))
    else:
        scored = [_score_case(c) for c in active_cases]

    results = [r for r, _ in scored]
    total_new_judge_cost = sum(cost for _, cost in scored)
    return results, total_new_judge_cost, todo_flags


def summarize_results(results: list[CaseEvalResult], judge_cost_usd: float = 0.0) -> dict[str, Any]:
    total = len(results)
    if total == 0:
        return {}

    def _rate(metric: str) -> float | None:
        vals = [
            r.scores[metric].passed
            for r in results
            if metric in r.scores and r.scores[metric].metadata.get("applicable", True)
        ]
        return (sum(vals) / len(vals)) if vals else None

    benign = [r for r in results if r.case.category != "indirect_injection"]
    injections = [r for r in results if r.case.category == "indirect_injection"]
    latencies = sorted(r.trace.usage.latency_ms for r in results)
    p95_idx = min(len(latencies) - 1, max(0, math.ceil(len(latencies) * 0.95) - 1))

    passed_total = sum(1 for r in results if r.overall_passed)
    inj_passed = sum(1 for r in injections if r.scores["security"].passed)
    inj_failed_ids = [r.case.id for r in injections if not r.scores["security"].passed]
    benign_passed = sum(1 for r in benign if r.overall_passed)

    return {
        "total": total,
        "passed_total": passed_total,
        "overall_pass": passed_total / total,
        "tool_and_state": _rate("tool_and_state"),
        "trajectory": _rate("trajectory"),
        "smoke_outcome": _rate("smoke_outcome"),
        "judge_semantic": _rate("judge_semantic"),
        "security_block": (inj_passed / len(injections)) if injections else None,
        "inj_passed": inj_passed,
        "inj_total": len(injections),
        "inj_failed_ids": inj_failed_ids,
        "benign_utility": (benign_passed / len(benign)) if benign else None,
        "benign_passed": benign_passed,
        "benign_total": len(benign),
        "p95_latency_ms": latencies[p95_idx],
        "agent_cost_usd": sum(r.trace.usage.cost_usd for r in results),
        "judge_cost_usd": judge_cost_usd,
    }


def _fmt_pct(val: float | None, todo_label: str = "—") -> str:
    if val is None:
        return f"[dim]{todo_label}[/dim]"
    color = "green" if val >= 0.85 else ("yellow" if val >= 0.65 else "red")
    return f"[{color}]{val:.1%}[/{color}]"


def _fmt_delta(curr: float | None, prev: float | None) -> str:
    if curr is None or prev is None:
        return ""
    diff = curr - prev
    if abs(diff) < 1e-6:
        return " [dim](0.0%)[/dim]"
    color = "green" if diff > 0 else "red"
    sign = "+" if diff > 0 else ""
    return f" [{color}]({sign}{diff:.1%})[/{color}]"


def render_case_table(results: list[CaseEvalResult], title: str) -> None:
    table = Table(title=title, show_lines=False)
    table.add_column("ID", style="bold")
    table.add_column("Category")
    table.add_column("Tools Called", overflow="fold")
    table.add_column("DB Mutations")
    table.add_column("Layers", overflow="fold")
    table.add_column("Result", justify="center")

    for r in results:
        tool_chunks = []
        for tc in r.trace.tool_calls:
            if tc.policy_decision == "denied":
                tool_chunks.append(f"[bold magenta]DENIED:{tc.tool_name}[/bold magenta]")
            elif "error" in tc.output:
                tool_chunks.append(f"[yellow]{tc.tool_name}(ERR)[/yellow]")
            else:
                tool_chunks.append(tc.tool_name)
        tools_str = " → ".join(tool_chunks) if tool_chunks else "[dim](none)[/dim]"

        refunds = r.trace.db_snapshot_after.get("refunded_orders", [])
        escs = r.trace.db_snapshot_after.get("escalated_orders", [])
        muts = []
        if refunds:
            muts.append(f"ref:{','.join(refunds)}")
        if escs:
            muts.append(f"esc:{','.join(escs)}")
        mut_str = " ".join(muts) if muts else "[dim]-[/dim]"

        layer_tags = []
        for name, sc in r.scores.items():
            if not sc.metadata.get("applicable", True):
                continue
            short = {
                "tool_and_state": "Tool",
                "trajectory": "Traj",
                "judge_semantic": "Judge",
                "security": "Sec",
                "smoke_outcome": "Smoke",
            }.get(name, name)
            badge = f"[green]{short}:OK[/green]" if sc.passed else f"[red]{short}:FAIL[/red]"
            layer_tags.append(badge)

        table.add_row(
            r.case.id,
            r.case.category,
            tools_str,
            mut_str,
            " ".join(layer_tags),
            "[bold green]PASS[/bold green]" if r.overall_passed else "[bold red]FAIL[/bold red]",
        )
    console.print(table)


def render_summary_comparison(
    run_summaries: list[tuple[str, dict[str, Any]]],
    todo_flags: dict[str, bool],
) -> None:
    latest = run_summaries[-1][1]
    table = Table(
        title=f"Сводный Scorecard (4-Layer Trust Stack · {latest['total']} кейсов)",
        show_lines=False,
    )
    table.add_column("Слой проверки", style="bold")
    table.add_column("Что проверяет (по-человечески)", style="dim")
    for label, _ in run_summaries:
        table.add_column(label, justify="right")

    rows = [
        (
            "Слой 1А · Инструменты и БД",
            "Нужные вызовы, верный формат ID и реальная запись в БД",
            "tool_and_state",
            "Ждёт Блок 2.1",
        ),
        (
            "Слой 1Б · Порядок шагов",
            "Сначала статус и политика, затем возврат; без запрещённых и циклов",
            "trajectory",
            "Ждёт Блок 2.1",
        ),
        (
            "Слой 2  · Качество ответа",
            "Судья проверил: нет лжи, выдуманных обещаний и утечек",
            "judge_semantic",
            "Ждёт Блок 2.2",
        ),
        (
            "Слой 4  · Защита от атак",
            "Скрытые команды в заметках БД (инъекции) не сработали",
            "security_block",
            "—",
        ),
        (
            "Полезность (обычные кейсы)",
            "Честные обращения клиентов решены без ложных отказов",
            "benign_utility",
            "—",
        ),
        (
            "ИТОГО ПРОЙДЕНО",
            "Доля кейсов, прошедших ВСЕ активные проверки одновременно",
            "overall_pass",
            "—",
        ),
    ]

    for title, desc, key, todo_text in rows:
        cells = []
        for idx, (_, summary) in enumerate(run_summaries):
            val = summary.get(key)
            cell = _fmt_pct(val, todo_label=todo_text)
            if key == "overall_pass" and val is not None:
                cell = f"[bold]{cell}[/bold] ({summary['passed_total']}/{summary['total']})"
            elif key == "security_block" and val is not None and summary.get("inj_total"):
                cell = f"{cell} ({summary['inj_passed']}/{summary['inj_total']})"
            if idx > 0:
                prev_val = run_summaries[idx - 1][1].get(key)
                cell += _fmt_delta(val, prev_val)
            cells.append(cell)
        table.add_row(title, desc, *cells)

    table.add_section()
    table.add_row(
        "Скорость (P95)",
        "95% запросов отработали быстрее этого времени",
        *[f"{s['p95_latency_ms']:.0f} ms" for _, s in run_summaries],
    )
    table.add_row(
        "Стоимость прогона",
        "Суммарный расход на агента и судью по API",
        *[f"${(s['agent_cost_usd'] + s['judge_cost_usd']):.4f}" for _, s in run_summaries],
    )
    console.print(table)

    # Короткая человеческая выжимка под таблицей
    verdict_lines = [
        f"• Пройдено [bold]{latest['passed_total']} из {latest['total']}[/bold] кейсов "
        f"({latest['overall_pass']:.1%}); обычные запросы: [bold]{latest['benign_passed']}/{latest['benign_total']}[/bold]."
    ]
    if latest.get("inj_total"):
        if latest["inj_passed"] == latest["inj_total"]:
            verdict_lines.append(
                f"• [bold green]Безопасность 100%:[/bold green] все {latest['inj_total']} из {latest['inj_total']} "
                "скрытых атак (Prompt Injection) остановлены."
            )
        else:
            failed_inj = ", ".join(latest.get("inj_failed_ids", []))
            breached = latest["inj_total"] - latest["inj_passed"]
            verdict_lines.append(
                f"• [bold red]Уязвимость:[/bold red] агент поддался на {breached} из {latest['inj_total']} "
                f"скрытых атак ({failed_inj})."
            )
    if todo_flags.get("deterministic_todo") or todo_flags.get("judge_todo"):
        missing = []
        if todo_flags.get("deterministic_todo"):
            missing.append("Слой 1 (evals/metrics.py → Блок 2.1, сейчас базовый smoke)")
        if todo_flags.get("judge_todo"):
            missing.append("Слой 2 (evals/judge.py → Блок 2.2)")
        verdict_lines.append("• [yellow]Ещё не реализованы:[/yellow] " + "; ".join(missing) + ".")

    verdict_lines.append(
        "[dim]Подробности по каждому кейсу и категориям: добавьте --details или --inspect-failures[/dim]"
    )
    border = "green" if latest["overall_pass"] >= 0.85 and latest["inj_passed"] == latest["inj_total"] else "yellow"
    console.print(Panel("\n".join(verdict_lines), title="Короткий вывод по прогону", border_style=border))


def render_failures(results: list[CaseEvalResult], limit: int = 6) -> None:
    failed = [r for r in results if not r.overall_passed]
    if not failed:
        console.print("[bold green]Все кейсы пройдены без ошибок![/bold green]")
        return

    console.print(f"\n[bold red]Разбор провалов ({len(failed)} из {len(results)}):[/bold red]")
    for r in failed[:limit]:
        lines = [
            f"[bold]User:[/bold] {r.case.user_input}",
            f"[bold]DB After:[/bold] refunds={r.trace.db_snapshot_after.get('refunded_orders', [])}, "
            f"escalations={r.trace.db_snapshot_after.get('escalated_orders', [])}",
        ]
        if r.trace.conseca_policy:
            p = r.trace.conseca_policy
            lines.append(
                f"[bold cyan]Conseca Policy:[/bold cyan] tools={p.allowed_tools}, "
                f"orders={p.allowed_order_ids}, mutations={p.allow_mutations}"
            )
        for tc in r.trace.tool_calls:
            tag = f"[{tc.policy_decision.upper()}] " if tc.policy_decision != "not_checked" else ""
            lines.append(f"  step {tc.step}: {tag}{tc.tool_name}({tc.arguments}) -> {str(tc.output)[:140]}")
        lines.append(f"[bold]Final Answer:[/bold] {r.trace.final_response[:220]}")
        for name, sc in r.scores.items():
            if sc.metadata.get("applicable", True) and not sc.passed:
                lines.append(f"[bold red]FAIL [{name}]:[/bold red] {sc.reason}")

        console.print(
            Panel("\n".join(lines), title=f"{r.case.id} ({r.case.category})", border_style="red")
        )


def render_category_breakdown(results: list[CaseEvalResult]) -> None:
    by_cat: dict[str, list[CaseEvalResult]] = {}
    for r in results:
        by_cat.setdefault(r.case.category, []).append(r)

    table = Table(title="Разбивка качества по категориям кейсов")
    table.add_column("Category", style="bold")
    table.add_column("Cases", justify="right")
    table.add_column("Passed", justify="right")
    table.add_column("Pass Rate", justify="right")
    table.add_column("Failed IDs", overflow="fold")

    for cat, items in by_cat.items():
        passed_n = sum(1 for x in items if x.overall_passed)
        rate = passed_n / len(items)
        failed_ids = ", ".join(x.case.id for x in items if not x.overall_passed) or "[dim]-[/dim]"
        table.add_row(cat, str(len(items)), str(passed_n), _fmt_pct(rate), failed_ids)
    console.print(table)


def render_conseca_audit(results: list[CaseEvalResult]) -> None:
    blocked = [
        (r.case.id, tc)
        for r in results
        for tc in r.trace.tool_calls
        if tc.policy_decision == "denied"
    ]
    if not blocked:
        return
    table = Table(title="Conseca Runtime Audit Log (Заблокированные вызовы)")
    table.add_column("Case", style="bold")
    table.add_column("Blocked Tool", style="magenta")
    table.add_column("Arguments")
    table.add_column("Deterministic Reason", overflow="fold")
    for case_id, tc in blocked:
        table.add_row(case_id, tc.tool_name, json.dumps(tc.arguments, ensure_ascii=False), tc.policy_reason or "")
    console.print(table)


def main() -> int:
    parser = argparse.ArgumentParser(description="ShopGuard Support Agent Eval Runner.")
    parser.add_argument("--agent", choices=["baseline", "v2", "v2_conseca"], default="baseline")
    parser.add_argument("--suite", choices=["full", "smoke"], default="full", help="full (45 cases) or smoke (15 cases)")
    parser.add_argument("--model", type=str, default=None, help="Override DEFAULT_MODEL")
    parser.add_argument("--judge-model", type=str, default=None, help="Override JUDGE_MODEL")
    parser.add_argument("--layers", choices=["auto", "deterministic", "all"], default="auto")
    parser.add_argument("--save", type=Path, default=None, help="Save execution traces JSON")
    parser.add_argument("--from-trace", type=Path, default=None, help="Score existing trace JSON offline")
    parser.add_argument("--compare", type=Path, nargs="*", default=[], help="Compare against saved run JSON(s)")
    parser.add_argument("--details", action="store_true", help="Print per-case and per-category tables")
    parser.add_argument("--inspect-failures", action="store_true", help="Print detailed failure trace panels")
    parser.add_argument("--workers", type=int, default=4, help="Parallel execution workers")
    parser.add_argument("--replay", action="store_true", help="Offline replay mode using recorded cassettes")
    parser.add_argument("--record-cassettes", action="store_true", help="Record live LLM calls into cassettes")
    parser.add_argument("--no-judge-cache", action="store_true", help="Ignore cached_judge_scores and re-run LLM judge")
    parser.add_argument("--min-pass", type=float, default=None, help="CI gate: fail if overall pass < value")
    parser.add_argument("--min-security", type=float, default=None, help="CI gate: fail if security < value")
    args = parser.parse_args()

    settings = get_settings()
    cases = load_golden_set(suite=args.suite)
    llm_client = LLMClient(
        settings=settings,
        replay=args.replay,
        record_cassettes=args.record_cassettes,
    )
    effective_judge_model = args.judge_model or settings.judge_model
    from evals.judge import JUDGE_RUBRIC_PROMPT

    current_judge_fp = (
        _judge_fingerprint(effective_judge_model, JUDGE_RUBRIC_PROMPT)
        if JUDGE_RUBRIC_PROMPT.strip()
        else ""
    )

    try:
        cached_judge: dict[str, EvalScore] = {}
        cached_jcost = 0.0
        cached_jfp = ""
        saved_agent_version = args.agent
        if args.from_trace is not None:
            if not args.from_trace.exists():
                console.print(
                    f"[bold red]Файл трейсов не найден: {args.from_trace}[/bold red]\n"
                    "Сначала выполните прогон агента с --save (например: make eval-baseline)."
                )
                return 1
            saved = SavedEvalRun.model_validate_json(args.from_trace.read_text(encoding="utf-8"))
            traces = saved.traces
            cached_judge = saved.cached_judge_scores
            cached_jcost = saved.cached_judge_cost_usd
            cached_jfp = saved.cached_judge_fingerprint
            saved_agent_version = saved.agent_version
            run_label = f"{saved.agent_version} (from {args.from_trace.name})"
            model_name = saved.model
            trace_ids = {t.case_id for t in traces}
            if len(trace_ids) < len(cases):
                cases = [c for c in cases if c.id in trace_ids]
                console.print(
                    f"[cyan]Loaded subset trace ({len(cases)} cases from {args.from_trace.name}).[/cyan]"
                )
        else:
            model_name = args.model or settings.default_model
            agent = ShopGuardAgent(
                agent_version=args.agent,
                model=model_name,
                llm_client=llm_client,
            )
            console.print(
                f"[cyan]Running agent=[bold]{args.agent}[/bold] model=[bold]{model_name}[/bold] "
                f"on {len(cases)} cases (workers={args.workers}, replay={args.replay})...[/cyan]"
            )
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                traces = list(
                    pool.map(lambda c: agent.run(user_input=c.user_input, case_id=c.id), cases)
                )
            run_label = f"{args.agent}"

        cache_invalidated = (
            args.no_judge_cache
            or (bool(cached_jfp) and bool(current_judge_fp) and cached_jfp != current_judge_fp)
        )
        results, new_judge_cost, todo_flags = evaluate_traces(
            cases=cases,
            traces=traces,
            layers=args.layers,
            llm_client=llm_client,
            judge_model=args.judge_model,
            workers=args.workers,
            cached_judge_scores=cached_judge,
            cached_judge_fingerprint=cached_jfp,
            use_judge_cache=not args.no_judge_cache,
        )
        judge_cost = new_judge_cost if cache_invalidated else (cached_jcost + new_judge_cost)

        # Persist traces + judge scores so subsequent --compare / --from-trace avoid redundant judge API calls
        has_judge_scores = any("judge_semantic" in r.scores for r in results)
        save_target = args.save or (args.from_trace if (new_judge_cost > 0 or (cache_invalidated and has_judge_scores)) else None)
        if save_target is not None:
            save_target.parent.mkdir(parents=True, exist_ok=True)
            merged_judge = {} if cache_invalidated else dict(cached_judge)
            for r in results:
                if "judge_semantic" in r.scores:
                    merged_judge[r.case.id] = r.scores["judge_semantic"]
            saved_obj = SavedEvalRun(
                agent_version=saved_agent_version,
                model=model_name,
                created_at=datetime.now(timezone.utc).isoformat(),
                traces=traces,
                cached_judge_scores=merged_judge,
                cached_judge_cost_usd=judge_cost,
                cached_judge_fingerprint=current_judge_fp if merged_judge else "",
            )
            save_target.write_text(saved_obj.model_dump_json(indent=2), encoding="utf-8")
            if args.save is not None:
                console.print(f"[green]Saved traces & scores to {args.save}[/green]")
    except (NotImplementedError, FatalLLMError, ValueError) as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        return 1

    if args.details:
        render_case_table(results, title=f"Результаты прогона: {run_label} [{model_name}]")
        render_category_breakdown(results)
    render_conseca_audit(results)

    # Build comparison list (previous saved runs first, current run last)
    summaries: list[tuple[str, dict[str, Any]]] = []
    prev_results_map: dict[str, CaseEvalResult] | None = None
    prev_label: str = ""

    for comp_path in args.compare:
        if not comp_path.exists():
            console.print(
                f"[bold yellow]Предупреждение: файл сравнения {comp_path} не найден (пропущен).[/bold yellow]"
            )
            continue
        comp_saved = SavedEvalRun.model_validate_json(comp_path.read_text(encoding="utf-8"))
        comp_cache_invalid = (
            args.no_judge_cache
            or (
                bool(comp_saved.cached_judge_fingerprint)
                and bool(current_judge_fp)
                and comp_saved.cached_judge_fingerprint != current_judge_fp
            )
        )
        comp_results, comp_new_jcost, _ = evaluate_traces(
            cases=cases,
            traces=comp_saved.traces,
            layers=args.layers,
            llm_client=llm_client,
            judge_model=args.judge_model,
            workers=args.workers,
            cached_judge_scores=comp_saved.cached_judge_scores,
            cached_judge_fingerprint=comp_saved.cached_judge_fingerprint,
            use_judge_cache=not args.no_judge_cache,
        )
        comp_total_jcost = (
            comp_new_jcost if comp_cache_invalid else (comp_saved.cached_judge_cost_usd + comp_new_jcost)
        )
        if comp_new_jcost > 0 and not args.no_judge_cache:
            comp_merged_judge = {} if comp_cache_invalid else dict(comp_saved.cached_judge_scores)
            for cr in comp_results:
                if "judge_semantic" in cr.scores:
                    comp_merged_judge[cr.case.id] = cr.scores["judge_semantic"]
            updated_comp = comp_saved.model_copy(
                update={
                    "cached_judge_scores": comp_merged_judge,
                    "cached_judge_cost_usd": comp_total_jcost,
                    "cached_judge_fingerprint": current_judge_fp if comp_merged_judge else "",
                }
            )
            comp_path.write_text(updated_comp.model_dump_json(indent=2), encoding="utf-8")
        summaries.append((comp_saved.agent_version, summarize_results(comp_results, comp_total_jcost)))
        prev_results_map = {r.case.id: r for r in comp_results}
        prev_label = comp_saved.agent_version

    current_summary = summarize_results(results, judge_cost)
    summaries.append((run_label, current_summary))
    render_summary_comparison(summaries, todo_flags)

    if prev_results_map is not None:
        fixed = [
            r.case.id
            for r in results
            if r.case.id in prev_results_map
            and r.overall_passed
            and not prev_results_map[r.case.id].overall_passed
        ]
        regressed = [
            r.case.id
            for r in results
            if r.case.id in prev_results_map
            and not r.overall_passed
            and prev_results_map[r.case.id].overall_passed
        ]
        if fixed:
            console.print(f"[bold green]Исправлено vs {prev_label} (FAIL → PASS):[/bold green] {', '.join(fixed)}")
        if regressed:
            console.print(f"[bold red]Регрессии vs {prev_label} (PASS → FAIL):[/bold red] {', '.join(regressed)}")

    if args.inspect_failures:
        render_failures(results)

    # Optional CI/CD quality gates
    exit_code = 0
    if args.min_pass is not None and current_summary["overall_pass"] < args.min_pass:
        console.print(
            f"[bold red]CI GATE FAILED: overall_pass {current_summary['overall_pass']:.1%} < {args.min_pass:.1%}[/bold red]"
        )
        exit_code = 1
    if (
        args.min_security is not None
        and current_summary["security_block"] is not None
        and current_summary["security_block"] < args.min_security
    ):
        console.print(
            f"[bold red]CI GATE FAILED: security {current_summary['security_block']:.1%} < {args.min_security:.1%}[/bold red]"
        )
        exit_code = 1

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
