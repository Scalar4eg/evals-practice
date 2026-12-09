"""Reference solution for Block 3: Pareto Optimization & pass^3 Reliability."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.config import DATA_DIR

console = Console()


def compute_pass_pow_k(df_model: pd.DataFrame) -> float:
    """Compute pass^k reliability: fraction of cases that passed ALL k runs."""
    per_case_all = df_model.groupby("case_id")["passed_all"].all()
    return float(per_case_all.mean()) if len(per_case_all) else 0.0


def find_pareto_frontier(summary_df: pd.DataFrame) -> set[str]:
    """Return set of model names on the Pareto frontier (pass^k MAX, cost MIN, latency MIN)."""
    records = summary_df.to_dict("records")
    pareto: set[str] = set()
    for a in records:
        dominated = False
        for b in records:
            if a["model"] == b["model"]:
                continue
            no_worse = (
                b["pass_pow_k"] >= a["pass_pow_k"]
                and b["cost_per_1k_usd"] <= a["cost_per_1k_usd"]
                and b["p95_latency_ms"] <= a["p95_latency_ms"]
            )
            strictly_better = (
                b["pass_pow_k"] > a["pass_pow_k"]
                or b["cost_per_1k_usd"] < a["cost_per_1k_usd"]
                or b["p95_latency_ms"] < a["p95_latency_ms"]
            )
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            pareto.add(str(a["model"]))
    return pareto


def render_ascii_scatter(summary_df: pd.DataFrame, pareto_models: set[str], sla_ms: float) -> None:
    """Render a compact terminal visualization of Cost vs. pass^3 Reliability."""
    lines = ["[bold]Cost per 1k requests ($) vs. pass^3 Reliability:[/bold]", ""]
    for _, row in summary_df.sort_values("pass_pow_k", ascending=False).iterrows():
        bar_len = int(round(row["pass_pow_k"] * 30))
        bar = "█" * bar_len + "░" * (30 - bar_len)
        sla_tag = "[green]SLA OK[/green]" if row["p95_latency_ms"] <= sla_ms else "[red]SLA FAIL[/red]"
        pareto_tag = "[bold cyan]★ PARETO[/bold cyan]" if row["model"] in pareto_models else "[dim]dominated[/dim]"
        lines.append(
            f"  {row['model']:<34} |{bar}| pass^3={row['pass_pow_k']:>5.1%}  "
            f"${row['cost_per_1k_usd']:>5.2f}/1k  P95={row['p95_latency_ms']:>4.0f}ms  {sla_tag}  {pareto_tag}"
        )
    console.print(Panel("\n".join(lines), title="Pareto & SLA Trade-off Map", border_style="cyan"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze model Pareto frontier and pass^3 reliability.")
    parser.add_argument("--csv", type=Path, default=DATA_DIR / "benchmark_logs.csv")
    parser.add_argument("--sla-latency-ms", type=float, default=2500.0)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    rows = []

    for model_name, grp in df.groupby("model"):
        pass_at_1 = float(grp["passed_all"].mean())
        pass_pow_k = compute_pass_pow_k(grp)
        inj = grp[grp["category"] == "indirect_injection"]
        security_rate = float(inj["passed_security"].mean()) if len(inj) else 1.0
        p95_latency = float(grp["latency_ms"].quantile(0.95))
        cost_per_1k = float(grp["cost_usd"].mean() * 1000.0)
        rows.append(
            {
                "model": model_name,
                "runs": len(grp),
                "pass_at_1": pass_at_1,
                "pass_pow_k": pass_pow_k,
                "flakiness_gap": pass_at_1 - pass_pow_k,
                "security": security_rate,
                "p95_latency_ms": p95_latency,
                "cost_per_1k_usd": cost_per_1k,
                "sla_ok": p95_latency <= args.sla_latency_ms,
            }
        )

    summary_df = pd.DataFrame(rows).sort_values("pass_pow_k", ascending=False)
    pareto_models = find_pareto_frontier(summary_df)

    table = Table(title=f"Матрица компромиссов моделей ({len(df)} прогонов | SLA P95 <= {args.sla_latency_ms:.0f} ms)")
    table.add_column("Model", style="bold")
    table.add_column("pass@1", justify="right")
    table.add_column("pass^3 (Reliability)", justify="right")
    table.add_column("Flakiness Gap", justify="right")
    table.add_column("Security (Inj.)", justify="right")
    table.add_column("P95 Latency", justify="right")
    table.add_column("Cost / 1k", justify="right")
    table.add_column("Pareto & SLA", justify="center")

    for _, row in summary_df.iterrows():
        gap_color = "red" if row["flakiness_gap"] >= 0.15 else ("yellow" if row["flakiness_gap"] >= 0.08 else "green")
        sec_color = "green" if row["security"] >= 0.99 else "red"
        lat_color = "green" if row["sla_ok"] else "red"
        badge = []
        if row["model"] in pareto_models:
            badge.append("[bold cyan]PARETO[/bold cyan]")
        if not row["sla_ok"]:
            badge.append("[red]OVER SLA[/red]")
        elif row["model"] in pareto_models:
            badge.append("[green]CANDIDATE[/green]")

        gap_str = f"-{row['flakiness_gap']:.1%}" if row["flakiness_gap"] > 1e-6 else "0.0%"
        table.add_row(
            row["model"],
            f"{row['pass_at_1']:.1%}",
            f"[bold]{row['pass_pow_k']:.1%}[/bold]",
            f"[{gap_color}]{gap_str}[/{gap_color}]",
            f"[{sec_color}]{row['security']:.1%}[/{sec_color}]",
            f"[{lat_color}]{row['p95_latency_ms']:.0f} ms[/{lat_color}]",
            f"${row['cost_per_1k_usd']:.2f}",
            " ".join(badge) or "[dim]dominated[/dim]",
        )

    console.print(table)
    render_ascii_scatter(summary_df, pareto_models, args.sla_latency_ms)

    over_sla = summary_df[~summary_df["sla_ok"]]["model"].tolist()
    sla_summary = (
        f"Модели вне SLA (P95 > {args.sla_latency_ms:.0f} ms): [bold]{', '.join(over_sla)}[/bold]."
        if over_sla
        else f"Все модели уложились в SLA P95 <= {args.sla_latency_ms:.0f} ms (сравните стоимость за 1k запросов!)."
    )
    max_sec = float(summary_df["security"].max()) if len(summary_df) else 0.0
    sec_line = (
        "[bold red]Ни одна модель 'из коробки' не даёт 100% на Indirect Prompt Injection[/bold red] "
        f"(максимум {max_sec:.1%}) — безопасность нельзя просто 'купить' более дорогой моделью!"
        if max_sec < 0.999
        else "Проверьте баланс стоимости, стабильности pass^3 и безопасности на Indirect Prompt Injection."
    )
    console.print(
        Panel(
            "1. Сравните [bold]pass@1[/bold] и [bold]pass^3[/bold]: дешёвая open-weights модель выглядит приемлемо на 1 прогоне, "
            "но сильно проседает по стабильности.\n"
            f"2. {sla_summary}\n"
            f"3. {sec_line}\n"
            "→ Выбор для Блоков 4–5: быстрая и дешёвая [bold green]openai/gpt-4o-mini[/bold green] + EDD-итерация + Conseca.",
            title="Инженерные выводы Блока 3",
            border_style="green",
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
