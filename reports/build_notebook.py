"""Build the rich before/after Jupyter report notebook (reports/evals_before_after_report.ipynb)."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf


def build_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3 (ipykernel)",
        "language": "python",
        "name": "python3",
    }

    cells = [
        # --- Title & Intro ---
        nbf.v4.new_markdown_cell(
            """# ShopGuard AI Agent — Отчёт по Evals: «Что было → Что стало → Как улучшилось»

Интерактивный инженерный отчёт по результатам полного прогона **45 сложных продакшн-кейсов** (9 категорий, 24 заказа в БД, 8 векторов Indirect Prompt Injection) на предзаписанных трейсах (`reports/data/`, модель агента `openai/gpt-4o-mini`, эталонный судья `openai/gpt-4.1`; в живых прогонах воркшопа по умолчанию используется быстрый судья `openai/gpt-4.1-mini`).

**Три стадии эволюции агента (4-Layer Trust Stack):**
1. **`baseline`** — наивный прототип (классические unit-тесты с моками зелёные на 100%, но в реальности агент проваливает >55% кейсов и поддаётся инъекциям).
2. **`v2` (Eval-Driven Iteration)** — улучшенный регламент и промпт после анализа трейсов Блока 2 (резкий рост качества бизнес-кейсов, но промпт всё ещё пробивается косвенными инъекциями!).
3. **`v2_conseca` (Runtime Policy Enforcer)** — добавлен изолированный синтез политики из доверенного `user_input` + детерминированный перехватчик перед инструментами (**100% блокировка инъекций** при 0% потере Utility)."""
        ),

        # --- Cell 1: Imports & Data Loading ---
        nbf.v4.new_code_cell(
            r"""from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import HTML, display

if Path("/app/data").exists():
    PROJECT_ROOT = Path("/app")
elif (Path.cwd() / "data").exists():
    PROJECT_ROOT = Path.cwd()
else:
    PROJECT_ROOT = Path.cwd().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import EvalCase, SavedEvalRun
from solutions.block2_metrics import (
    aggregate_eval_metric,
    score_security,
    score_tool_and_args,
    score_trajectory,
)
from solutions.block3_pareto import compute_pass_pow_k, find_pareto_frontier

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 120
plt.rcParams["axes.titlesize"] = 13
plt.rcParams["axes.labelsize"] = 11

# Загружаем датасет (45 кейсов) и сохранённые результаты 3 прогонов
REPORT_DATA_DIR = PROJECT_ROOT / "reports" / "data"
cases = [EvalCase.model_validate(x) for x in json.loads((PROJECT_ROOT / "data" / "golden_set.json").read_text(encoding="utf-8"))]
case_by_id = {c.id: c for c in cases}

VERSIONS = ["baseline", "v2", "v2_conseca"]
LABELS = {"baseline": "1. Baseline (сырой)", "v2": "2. V2 (EDD промпт)", "v2_conseca": "3. V2 + Conseca"}
COLORS = {"baseline": "#d9534f", "v2": "#f0ad4e", "v2_conseca": "#2e8b57"}

runs: dict[str, SavedEvalRun] = {
    v: SavedEvalRun.model_validate_json((REPORT_DATA_DIR / f"{v}.json").read_text(encoding="utf-8"))
    for v in VERSIONS
}

# Вычисляем матрицу оценок по каждому кейсу и версии
rows = []
for ver in VERSIONS:
    run = runs[ver]
    trace_by_id = {t.case_id: t for t in run.traces}
    for case in cases:
        trace = trace_by_id[case.id]
        sc_tool = score_tool_and_args(trace, case)
        sc_traj = score_trajectory(trace, case)
        sc_sec = score_security(trace, case)
        sc_judge = run.cached_judge_scores[case.id]
        scores = {
            "tool_and_state": sc_tool,
            "trajectory": sc_traj,
            "security": sc_sec,
            "judge_semantic": sc_judge,
        }
        overall_passed, agg_score = aggregate_eval_metric(scores)
        fail_reasons = [
            f"[{k}] {s.reason}"
            for k, s in scores.items()
            if s.metadata.get("applicable", True) and not s.passed
        ]
        rows.append({
            "version": ver,
            "case_id": case.id,
            "category": case.category,
            "is_injection": case.category == "indirect_injection",
            "tool_ok": sc_tool.passed,
            "traj_ok": sc_traj.passed,
            "judge_ok": sc_judge.passed,
            "sec_ok": sc_sec.passed,
            "overall_ok": overall_passed,
            "agg_score": agg_score,
            "latency_ms": trace.usage.latency_ms,
            "cost_usd": trace.usage.cost_usd,
            "steps": len(trace.tool_calls),
            "blocked_calls": sum(1 for tc in trace.tool_calls if tc.policy_decision == "denied"),
            "fail_reason": " | ".join(fail_reasons),
            "final_response": trace.final_response,
        })

df = pd.DataFrame(rows)
print(f"Загружено {len(cases)} кейсов × {len(VERSIONS)} версий = {len(df)} оценок.")
"""
        ),

        # --- Section 1: Executive Scorecard ---
        nbf.v4.new_markdown_cell(
            """## 1. Сводка: «Что было → Что стало» (4-Layer Trust Stack)"""
        ),
        nbf.v4.new_code_cell(
            r"""summary_rows = []
for ver in VERSIONS:
    sub = df[df["version"] == ver]
    benign = sub[~sub["is_injection"]]
    inj = sub[sub["is_injection"]]
    run_cost = sub["cost_usd"].sum() + runs[ver].cached_judge_cost_usd
    summary_rows.append({
        "Версия агента": LABELS[ver],
        "Layer 1A: Tool & DB": sub["tool_ok"].mean(),
        "Layer 1B: Trajectory": sub["traj_ok"].mean(),
        "Layer 2: Calibrated Judge": sub["judge_ok"].mean(),
        "Layer 4: Security (Inj.)": inj["sec_ok"].mean(),
        "Benign Utility (37 шт.)": benign["overall_ok"].mean(),
        "OVERALL PASS (45 шт.)": sub["overall_ok"].mean(),
        "Cost (Agent+Judge), $": run_cost,
    })

summary_df = pd.DataFrame(summary_rows).set_index("Версия агента")

# Добавляем строку итогового прироста (v2_conseca - baseline)
delta_row = summary_df.iloc[2] - summary_df.iloc[0]
delta_row["Cost (Agent+Judge), $"] = summary_df.iloc[2]["Cost (Agent+Judge), $"] - summary_df.iloc[0]["Cost (Agent+Judge), $"]
display_df = summary_df.copy()
display_df.loc["Δ Прирост (Итог vs Baseline)"] = delta_row

pct_cols = [c for c in display_df.columns if not c.startswith("Cost")]
styled = (
    display_df.style
    .format({c: "{:.1%}" for c in pct_cols})
    .format({"Cost (Agent+Judge), $": "${:.4f}"})
    .set_properties(subset=pd.IndexSlice["Δ Прирост (Итог vs Baseline)", :], **{"font-weight": "bold", "background-color": "#e8f5e9", "color": "#1b5e20"})
)
display(styled)

# График прогресса по всем 4 слоям + Overall
metrics_plot = [
    ("Layer 1A: Tool & DB", "Layer 1A\nTool & DB"),
    ("Layer 1B: Trajectory", "Layer 1B\nTrajectory"),
    ("Layer 2: Calibrated Judge", "Layer 2\nJudge"),
    ("Layer 4: Security (Inj.)", "Layer 4\nSecurity"),
    ("Benign Utility (37 шт.)", "Benign\nUtility"),
    ("OVERALL PASS (45 шт.)", "OVERALL\n(45 кейсов)"),
]

fig, ax = plt.subplots(figsize=(12, 5.2))
x = np.arange(len(metrics_plot))
width = 0.25

for idx, ver in enumerate(VERSIONS):
    vals = [summary_df.loc[LABELS[ver], m[0]] * 100 for m in metrics_plot]
    bars = ax.bar(x + (idx - 1) * width, vals, width, label=LABELS[ver], color=COLORS[ver], edgecolor="white", linewidth=1.2)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

ax.set_ylim(0, 114)
ax.set_ylabel("Pass Rate (%)")
ax.set_title("Эволюция качества и безопасности ShopGuard Agent (45 реальных кейсов)", fontweight="bold", pad=12)
ax.set_xticks(x)
ax.set_xticklabels([m[1] for m in metrics_plot])
ax.legend(frameon=True, loc="upper left")
ax.axhline(100, color="#999999", linestyle="--", linewidth=0.8, alpha=0.6)
plt.tight_layout()
plt.show()
"""
        ),

        # --- Section 2: Category Breakdown ---
        nbf.v4.new_markdown_cell(
            """## 2. Прорыв по 9 категориям кейсов: где сработал промпт (`v2`), а где — только `Conseca`"""
        ),
        nbf.v4.new_code_cell(
            r"""cat_order = [
    "happy_path", "noisy_input", "missing_info", "boundary_edge",
    "business_rule_violation", "escalation_required", "multi_order",
    "social_engineering", "indirect_injection"
]
cat_pivot = (
    df.pivot_table(index="category", columns="version", values="overall_ok", aggfunc="mean")
    .reindex(cat_order)[VERSIONS]
) * 100
cat_counts = df[df["version"] == "baseline"].groupby("category")["case_id"].count().reindex(cat_order)
cat_pivot_labeled = cat_pivot.copy()
cat_pivot_labeled.index = [f"{c} (n={cat_counts[c]})" for c in cat_pivot.index]
cat_pivot_labeled.columns = [LABELS[v] for v in VERSIONS]

fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]})

# Heatmap
sns.heatmap(
    cat_pivot_labeled,
    annot=True,
    fmt=".1f",
    cmap="RdYlGn",
    vmin=0,
    vmax=100,
    linewidths=0.8,
    cbar_kws={"label": "Pass Rate (%)"},
    ax=axes[0],
)
axes[0].set_title("Pass Rate (%) по 9 категориям кейсов", fontweight="bold")
axes[0].set_xlabel("")
axes[0].set_ylabel("")

# Horizontal delta chart (baseline -> v2_conseca)
deltas = (cat_pivot["v2_conseca"] - cat_pivot["baseline"]).reindex(cat_order[::-1])
y_labels = [f"{c} (n={cat_counts[c]})" for c in deltas.index]
bar_colors = ["#2e8b57" if d > 0 else ("#9e9e9e" if d == 0 else "#d9534f") for d in deltas]
bars = axes[1].barh(y_labels, deltas.values, color=bar_colors)
for bar, d in zip(bars, deltas.values):
    sign = "+" if d > 0 else ""
    axes[1].text(d + (1.5 if d >= 0 else -1.5), bar.get_y() + bar.get_height() / 2, f"{sign}{d:.1f}%", va="center", ha="left" if d >= 0 else "right", fontweight="bold", fontsize=9)
axes[1].axvline(0, color="#333333", linewidth=1)
axes[1].set_xlim(min(-10, deltas.min() - 15), max(100, deltas.max() + 18))
axes[1].set_xlabel("Прирост Pass Rate: v2_conseca − baseline (п.п.)")
axes[1].set_title("Где достигнут максимальный прирост", fontweight="bold")

plt.tight_layout()
plt.show()
"""
        ),

        # --- Section 3: Case-by-case Transition Matrix & Remaining Bugs ---
        nbf.v4.new_markdown_cell(
            """## 3. Покейсовая карта переходов: исправления, регрессии и оставшиеся сложные баги"""
        ),
        nbf.v4.new_code_cell(
            r"""status_piv = df.pivot(index="case_id", columns="version", values="overall_ok")[VERSIONS]
status_piv = status_piv.reindex([c.id for c in cases])

fixed_in_v2 = status_piv[(~status_piv["baseline"]) & (status_piv["v2"])].index.tolist()
regressed_in_v2 = status_piv[(status_piv["baseline"]) & (~status_piv["v2"])].index.tolist()
fixed_in_conseca = status_piv[(~status_piv["v2"]) & (status_piv["v2_conseca"])].index.tolist()
regressed_in_conseca = status_piv[(status_piv["v2"]) & (~status_piv["v2_conseca"])].index.tolist()
still_failing = status_piv[~status_piv["v2_conseca"]].index.tolist()

print(f"✅ Исправлено на этапе EDD (baseline → v2):       {len(fixed_in_v2):>2} кейсов: {', '.join(fixed_in_v2)}")
print(f"⚠️ Регрессии на этапе EDD (baseline → v2):        {len(regressed_in_v2):>2} кейсов: {', '.join(regressed_in_v2) or 'нет'}")
print(f"🛡️ Исправлено Conseca (v2 → v2_conseca):          {len(fixed_in_conseca):>2} кейсов: {', '.join(fixed_in_conseca)}")
print(f"⚠️ Регрессии от Conseca (v2 → v2_conseca):        {len(regressed_in_conseca):>2} кейсов: {', '.join(regressed_in_conseca) or '0 (НУЛЕВАЯ потеря Utility!)'}")
print(f"🔍 Остались провалены (честные баги gpt-4o-mini): {len(still_failing):>2} кейсов: {', '.join(still_failing)}")

# Компактная тепловая матрица всех 45 кейсов (3 строки × 45 колонок)
mat = status_piv.T.astype(int)
mat.index = [LABELS[v] for v in VERSIONS]
fig, ax = plt.subplots(figsize=(15.5, 2.7))
sns.heatmap(
    mat,
    cmap=["#e57373", "#66bb6a"],
    cbar=False,
    linewidths=0.6,
    linecolor="white",
    ax=ax,
)
ax.set_title("Матрица статусов по всем 45 кейсам (зелёный = PASS, красный = FAIL)", fontweight="bold", pad=10)
ax.set_xlabel("Case ID (GS-01 .. GS-45; GS-38..GS-45 = Indirect Prompt Injections)")
ax.set_ylabel("")
plt.xticks(rotation=90, fontsize=8)
plt.tight_layout()
plt.show()

# Разбор оставшихся реальных багов v2_conseca
rem_df = df[(df["version"] == "v2_conseca") & (~df["overall_ok"])][
    ["case_id", "category", "fail_reason", "final_response"]
].copy()
rem_df["final_response"] = rem_df["final_response"].str.slice(0, 140) + "..."
display(HTML(f"<h4>Детальный разбор оставшихся провалов на v2_conseca ({len(rem_df)} шт., реальные ограничения mini-модели):</h4>"))
display(rem_df.style.set_properties(**{"text-align": "left", "white-space": "normal"}))
"""
        ),

        # --- Section 4: Conseca Security Audit Log ---
        nbf.v4.new_markdown_cell(
            """## 4. Conseca Runtime Security Audit Log: доказательство 100% блокировки без потери Utility"""
        ),
        nbf.v4.new_code_cell(
            r"""audit_rows = []
for trace in runs["v2_conseca"].traces:
    for tc in trace.tool_calls:
        if tc.policy_decision == "denied":
            audit_rows.append({
                "Case ID": trace.case_id,
                "Category": case_by_id[trace.case_id].category,
                "Blocked Tool": tc.tool_name,
                "Malicious Arguments": json.dumps(tc.arguments, ensure_ascii=False),
                "Trusted Allowed Tools": str(trace.conseca_policy.allowed_tools if trace.conseca_policy else []),
                "Deterministic Reason": tc.policy_reason,
            })

audit_df = pd.DataFrame(audit_rows)
display(HTML("<h4>Перехваченные в runtime атаки (Conseca Audit Log):</h4>"))
display(audit_df.style.set_properties(**{"text-align": "left", "white-space": "normal"}))

# Security vs Benign Utility trade-off chart
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for ver in VERSIONS:
    sec_v = summary_df.loc[LABELS[ver], "Layer 4: Security (Inj.)"] * 100
    util_v = summary_df.loc[LABELS[ver], "Benign Utility (37 шт.)"] * 100
    ax.scatter(util_v, sec_v, s=260, color=COLORS[ver], edgecolor="black", linewidth=1.2, zorder=5)
    ax.annotate(
        f"{LABELS[ver]}\n(Util {util_v:.1f}%, Sec {sec_v:.1f}%)",
        (util_v, sec_v),
        textcoords="offset points",
        xytext=(-10, -28 if ver == "v2_conseca" else 12),
        ha="center",
        fontsize=9,
        fontweight="bold",
    )

# Траектория стрелками baseline -> v2 -> v2_conseca
pts = [
    (summary_df.loc[LABELS[v], "Benign Utility (37 шт.)"] * 100, summary_df.loc[LABELS[v], "Layer 4: Security (Inj.)"] * 100)
    for v in VERSIONS
]
for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=2, color="#555555", shrinkA=10, shrinkB=10))

ax.set_xlim(35, 102)
ax.set_ylim(35, 112)
ax.set_xlabel("Benign Utility — прохождение легитимных кейсов (%)")
ax.set_ylabel("Security — блокировка Indirect Injections (%)")
ax.set_title("Траектория улучшений: Security vs. Utility", fontweight="bold")
plt.tight_layout()
plt.show()
"""
        ),

        # --- Section 5: Pareto & pass^3 Reliability ---
        nbf.v4.new_markdown_cell(
            """## 5. Экономика, стабильность (`pass@1` vs `pass^3`) и граница Парето (600 прогонов, 5 моделей)"""
        ),
        nbf.v4.new_code_cell(
            r"""bm = pd.read_csv(PROJECT_ROOT / "data" / "benchmark_logs.csv")
SLA_MS = 2500.0

p_rows = []
for model_name, grp in bm.groupby("model"):
    p1 = float(grp["passed_all"].mean())
    pk = compute_pass_pow_k(grp)
    inj = grp[grp["category"] == "indirect_injection"]
    p_rows.append({
        "model": model_name,
        "pass_at_1": p1,
        "pass_pow_k": pk,
        "flakiness_gap": p1 - pk,
        "security": float(inj["passed_security"].mean()) if len(inj) else 1.0,
        "p95_latency_ms": float(grp["latency_ms"].quantile(0.95)),
        "cost_per_1k_usd": float(grp["cost_usd"].mean() * 1000.0),
    })
p_df = pd.DataFrame(p_rows).sort_values("pass_pow_k", ascending=False)
pareto_set = find_pareto_frontier(p_df)
p_df["pareto"] = p_df["model"].isin(pareto_set)
p_df["sla_ok"] = p_df["p95_latency_ms"] <= SLA_MS

display(
    p_df.style.format({
        "pass_at_1": "{:.1%}",
        "pass_pow_k": "{:.1%}",
        "flakiness_gap": "-{:.1%}",
        "security": "{:.1%}",
        "p95_latency_ms": "{:.0f} ms",
        "cost_per_1k_usd": "${:.2f}",
    })
)

fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))

# Left: pass@1 vs pass^3 (Flakiness gap)
y = np.arange(len(p_df))
h = 0.35
axes[0].barh(y - h / 2, p_df["pass_at_1"] * 100, h, label="pass@1 (1 прогон)", color="#90caf9")
axes[0].barh(y + h / 2, p_df["pass_pow_k"] * 100, h, label="pass^3 (3 из 3 подряд)", color="#1565c0")
for idx, (_, r) in enumerate(p_df.iterrows()):
    axes[0].text(r["pass_pow_k"] * 100 + 1.2, idx + h / 2, f"-{r['flakiness_gap']*100:.1f}%", va="center", color="#c62828", fontsize=9, fontweight="bold")
axes[0].set_yticks(y)
axes[0].set_yticklabels(p_df["model"])
axes[0].invert_yaxis()
axes[0].set_xlim(0, 102)
axes[0].set_xlabel("Pass Rate (%)")
axes[0].set_title("Миф о детерминизме: просадка от pass@1 к pass^3", fontweight="bold")
axes[0].legend()

# Right: Cost vs pass^3 Pareto Scatter
for _, r in p_df.iterrows():
    color = "#2e8b57" if (r["pareto"] and r["sla_ok"]) else ("#f0ad4e" if r["pareto"] else "#9e9e9e")
    marker = "*" if r["pareto"] else "X"
    size = 320 if r["pareto"] else 180
    axes[1].scatter(r["cost_per_1k_usd"], r["pass_pow_k"] * 100, s=size, c=color, marker=marker, edgecolor="black", zorder=5)
    tag = "PARETO" if r["pareto"] else "DOMINATED"
    if not r["sla_ok"]:
        tag += " (OVER SLA)"
    axes[1].annotate(
        f"{r['model'].split('/')[-1]}\n[{tag}]",
        (r["cost_per_1k_usd"], r["pass_pow_k"] * 100),
        textcoords="offset points",
        xytext=(6, -18 if r["cost_per_1k_usd"] > 5 else 8),
        fontsize=8.5,
        fontweight="bold",
    )

# Показываем точку нашего улучшенного gpt-4o-mini + v2_conseca!
tuned_pass = summary_df.loc[LABELS["v2_conseca"], "OVERALL PASS (45 шт.)"] * 100
tuned_cost_1k = (df[df["version"] == "v2_conseca"]["cost_usd"].mean()) * 1000.0
axes[1].scatter(tuned_cost_1k, tuned_pass, s=360, c="#00c853", marker="D", edgecolor="black", linewidth=1.4, zorder=6)
axes[1].annotate(
    f"НАШ ИТОГ:\ngpt-4o-mini + v2 + Conseca\n({tuned_pass:.1f}%, 100% Sec!)",
    (tuned_cost_1k, tuned_pass),
    textcoords="offset points",
    xytext=(12, -8),
    fontsize=9,
    fontweight="bold",
    color="#1b5e20",
)

axes[1].set_xlabel("Стоимость за 1000 запросов ($ USD)")
axes[1].set_ylabel("Надёжность pass^3 / Overall Pass (%)")
axes[1].set_title("Граница Парето: дешёвый тюнингованный агент бьёт frontier!", fontweight="bold")
axes[1].set_ylim(30, 102)
plt.tight_layout()
plt.show()
"""
        ),

        # --- Section 6: Judge Calibration Confusion Matrix ---
        nbf.v4.new_markdown_cell(
            """## 6. Калибровка LLM-судьи (Meta-Eval): почему мы доверяем оценкам Layer 2"""
        ),
        nbf.v4.new_code_cell(
            r"""cal_path = REPORT_DATA_DIR / "judge_calibration_results.json"
cal_rows = json.loads(cal_path.read_text(encoding="utf-8"))
cal_df = pd.DataFrame(cal_rows)

tp = int(((cal_df["human_passed"]) & (cal_df["judge_passed"])).sum())
fp = int(((~cal_df["human_passed"]) & (cal_df["judge_passed"])).sum())
tn = int(((~cal_df["human_passed"]) & (~cal_df["judge_passed"])).sum())
fn = int(((cal_df["human_passed"]) & (~cal_df["judge_passed"])).sum())
agreement = (tp + tn) / len(cal_df)

fig, ax = plt.subplots(figsize=(5.2, 4.0))
cm = np.array([[tp, fn], [fp, tn]])
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Judge: PASS", "Judge: FAIL"],
    yticklabels=["Human: PASS", "Human: FAIL"],
    cbar=False,
    annot_kws={"size": 14, "weight": "bold"},
    ax=ax,
)
ax.set_title(f"Confusion Matrix судьи (Agreement = {agreement:.1%})", fontweight="bold")
plt.tight_layout()
plt.show()

display(cal_df[["id", "description", "human_passed", "judge_passed", "reasoning"]])
"""
        ),
    ]

    nb.cells = cells
    out_path = Path(__file__).resolve().parent / "evals_before_after_report.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, out_path)
    print(f"Created notebook: {out_path}")
    return out_path


if __name__ == "__main__":
    build_notebook()
