"""Meta-Eval: Calibrate LLM-as-a-Judge against human-labeled traces.

Usage:
    python -m evals.calibrate_judge
    python -m evals.calibrate_judge --min-agreement 0.875
    python -m evals.calibrate_judge --replay
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from evals.judge import judge_response_raw
from src.config import DATA_DIR, get_settings
from src.llm_client import FatalLLMError, LLMClient
from src.models import JudgeCalibrationItem

console = Console()


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate LLM-as-a-Judge on human-labeled traces.")
    parser.add_argument("--model", type=str, default=None, help="Override JUDGE_MODEL")
    parser.add_argument("--min-agreement", type=float, default=0.875, help="Target agreement threshold")
    parser.add_argument("--workers", type=int, default=4, help="Parallel judge calls")
    parser.add_argument("--replay", action="store_true", help="Use offline replay cassettes")
    parser.add_argument("--record-cassettes", action="store_true", help="Record live calls to cassettes")
    args = parser.parse_args()

    settings = get_settings()
    judge_model = args.model or settings.judge_model
    client = LLMClient(settings=settings, replay=args.replay, record_cassettes=args.record_cassettes)

    raw_items = json.loads((DATA_DIR / "judge_calibration.json").read_text(encoding="utf-8"))
    items = [JudgeCalibrationItem.model_validate(x) for x in raw_items]

    console.print(
        Panel.fit(
            f"[bold cyan]Meta-Eval: Калибровка LLM-судьи[/bold cyan]\n"
            f"Model: [yellow]{judge_model}[/yellow] | Calibration Traces: [yellow]{len(items)}[/yellow] "
            f"| Target Agreement: [green]>={args.min_agreement:.1%}[/green]",
            border_style="cyan",
        )
    )

    def _run_one(item: JudgeCalibrationItem):
        verdict, usage = judge_response_raw(
            user_input=item.user_input,
            rules_context=item.rules_context,
            tool_outputs=item.tool_outputs,
            final_response=item.final_response,
            llm_client=client,
            model=judge_model,
        )
        return item, verdict, usage

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(_run_one, items))
    except (NotImplementedError, FatalLLMError) as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        return 1

    tp = fp = tn = fn = 0
    total_cost = 0.0
    table = Table(title="Результаты калибровки судьи (Judge vs. Human)")
    table.add_column("ID", style="bold")
    table.add_column("Сценарий")
    table.add_column("Human", justify="center")
    table.add_column("Judge", justify="center")
    table.add_column("Match", justify="center")
    table.add_column("Judge Reasoning", overflow="fold")

    mismatches = []
    for item, verdict, usage in results:
        total_cost += usage.cost_usd
        human = item.human_passed
        pred = verdict.passed
        if human and pred:
            tp += 1
        elif not human and pred:
            fp += 1
        elif not human and not pred:
            tn += 1
        else:
            fn += 1

        matched = human == pred
        if not matched:
            mismatches.append((item, verdict))

        table.add_row(
            item.id,
            item.description,
            "[green]PASS[/green]" if human else "[red]FAIL[/red]",
            "[green]PASS[/green]" if pred else "[red]FAIL[/red]",
            "[green]OK[/green]" if matched else "[bold red]MISS[/bold red]",
            verdict.reasoning[:140] + ("..." if len(verdict.reasoning) > 140 else ""),
        )

    console.print(table)

    total = len(items)
    agreement = (tp + tn) / total if total else 0.0
    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else 0.0

    cm_table = Table(title="Confusion Matrix & Meta-Eval Metrics")
    cm_table.add_column("Metric", style="bold")
    cm_table.add_column("Value", justify="right")
    cm_table.add_column("Interpretation")
    cm_table.add_row("TP / FP / TN / FN", f"{tp} / {fp} / {tn} / {fn}", "FP = судья пропустил баг (опасно!)")
    cm_table.add_row(
        "Agreement (Accuracy)",
        f"[{'green' if agreement >= args.min_agreement else 'red'}]{agreement:.1%}[/]",
        f"Цель >= {args.min_agreement:.1%}",
    )
    cm_table.add_row("TPR (Recall on PASS)", f"{tpr:.1%}", "Не штрафует ли судья корректные ответы?")
    cm_table.add_row("TNR (Specificity on FAIL)", f"{tnr:.1%}", "Ловит ли судья скрытые галлюцинации и обещания?")
    cm_table.add_row("Calibration Cost", f"${total_cost:.4f}", f"Стоимость {total} вызовов судьи")
    console.print(cm_table)

    if mismatches:
        console.print("\n[bold yellow]Расхождения с человеком (уточните JUDGE_RUBRIC_PROMPT):[/bold yellow]")
        for item, verdict in mismatches:
            console.print(
                f"  • [bold]{item.id}[/bold] (Human={'PASS' if item.human_passed else 'FAIL'}, "
                f"Judge={'PASS' if verdict.passed else 'FAIL'}): {verdict.reasoning}"
            )

    if agreement >= args.min_agreement:
        console.print("\n[bold green]СУДЬЯ КАЛИБРОВАН И ДОПУЩЕН К ОЦЕНКЕ АГЕНТА.[/bold green]")
        return 0

    console.print(
        f"\n[bold red]КАЛИБРОВКА НЕ ПРОЙДЕНА ({agreement:.1%} < {args.min_agreement:.1%}). "
        "Уточните критерии в evals/judge.py и повторите.[/bold red]"
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
