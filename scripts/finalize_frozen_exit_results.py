from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


OUT = Path("artifacts/reports/frozen_exit_300s")
DEV_MONTHS = [202606, 202607]
INNER_MONTHS = [202601, 202602, 202603, 202604, 202605]


def policy_rank(block: pd.DataFrame) -> pd.DataFrame:
    ranking = (
        block.groupby("policy", as_index=False)
        .agg(
            months=("month", "nunique"),
            total_net_usd=("net_sum_usd", "sum"),
            median_month_net_usd=("net_sum_usd", "median"),
            worst_month_net_usd=("net_sum_usd", "min"),
            positive_month_rate=("net_sum_usd", lambda x: float((x > 0).mean())),
        )
    )
    # Frozen before development results: a maximin-like stability objective.
    ranking["robust_selection_score"] = ranking.median_month_net_usd + ranking.worst_month_net_usd
    return ranking.sort_values(
        ["robust_selection_score", "total_net_usd", "policy"], ascending=[False, False, True]
    ).reset_index(drop=True)


def money(value: float) -> str:
    sign = "−" if value < 0 else ""
    return f"{sign}${abs(value):,.0f}"


def pct(value: float) -> str:
    return "NA" if not np.isfinite(value) else f"{100 * value:.1f}%"


def table(rows: pd.DataFrame, columns: list[tuple[str, str, callable]]) -> str:
    header = "| " + " | ".join(label for _, label, _ in columns) + " |"
    rule = "|" + "|".join("---" for _ in columns) + "|"
    lines = [header, rule]
    for row in rows.itertuples(index=False):
        values = []
        for name, _, formatter in columns:
            values.append(formatter(getattr(row, name)))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def make_plots(summary: pd.DataFrame, selected: str) -> None:
    dev50 = summary[
        (summary.scheme == "frozen") & summary.month.isin(DEV_MONTHS) & (summary.latency_ms == 50)
    ]
    pivot = dev50.pivot(index="policy", columns="month", values="net_sum_usd")
    pivot = pivot.sort_values(202607, ascending=False)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(pivot))
    width = 0.38
    ax.bar(x - width / 2, pivot[202606], width, label="June")
    ax.bar(x + width / 2, pivot[202607], width, label="July")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x, pivot.index, rotation=35, ha="right")
    ax.set_ylabel("Sequential net PnL (USD, 1 GC)")
    ax.set_title("Frozen entry / TTL 0.5s / latency 50ms: exits ≤300s")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "development_policy_net.png", dpi=160)
    plt.close(fig)

    chosen = summary[(summary.scheme == "frozen") & summary.month.isin(DEV_MONTHS) & (summary.policy == selected)]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for month, block in chosen.groupby("month"):
        block = block.sort_values("latency_ms")
        ax.plot(block.latency_ms, block.net_sum_usd, marker="o", lw=2, label=str(month))
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("One-way latency (ms)")
    ax.set_ylabel("Sequential net PnL (USD, 1 GC)")
    ax.set_title(f"Preselected exit: {selected}")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "selected_policy_latency.png", dpi=160)
    plt.close(fig)

    curve_path = OUT / "selected_mtm_curve.csv"
    if curve_path.exists():
        curve = pd.read_csv(curve_path)
        if len(curve):
            parsed = curve.group_id.str.extract(r"frozen_(?P<month>\d+)_L(?P<latency>\d+)_")
            curve["month"] = parsed.month.astype(int)
            curve["latency_ms"] = parsed.latency.astype(int)
            fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
            for axis, month in zip(axes, DEV_MONTHS):
                block = curve[curve.month == month]
                for latency, part in block.groupby("latency_ms"):
                    part = part.sort_values("ts")
                    axis.plot(pd.to_datetime(part.ts, unit="ns", utc=True), part.mtm_equity_usd, lw=1, label=f"{latency}ms")
                axis.set_title(str(month))
                axis.grid(alpha=0.2)
                axis.tick_params(axis="x", rotation=25)
            axes[0].set_ylabel("Exact mark-to-market equity (USD)")
            axes[1].legend()
            fig.suptitle(f"Selected {selected}: event replay sampled every 5 seconds")
            fig.tight_layout()
            fig.savefig(OUT / "selected_policy_mtm_equity.png", dpi=160)
            plt.close(fig)


def main() -> None:
    summary = pd.read_csv(OUT / "policy_monthly_summary_pre_mtm.csv")
    summary["group_id"] = (
        summary.scheme.astype(str)
        + "_"
        + summary.month.astype(int).astype(str)
        + "_L"
        + summary.latency_ms.astype(int).astype(str)
        + "_"
        + summary.policy
    )
    mtm = pd.concat(
        [pd.read_csv(OUT / f"portfolio_mtm_{month}.csv") for month in sorted(summary.month.unique())],
        ignore_index=True,
    ).rename(columns={"trades": "mtm_trades"})
    summary = summary.merge(mtm, on="group_id", how="left", validate="one_to_one")
    if summary.mtm_max_drawdown_usd.isna().any():
        raise RuntimeError("missing MTM group")
    if not np.allclose(summary.net_sum_usd, summary.ending_realized_usd, atol=1e-6):
        raise RuntimeError("portfolio replay arithmetic mismatch")
    if not (summary.trades == summary.mtm_trades).all():
        raise RuntimeError("portfolio replay trade-count mismatch")
    if int(summary.arithmetic_mismatches.sum()) != 0 or int(summary.incomplete_total.sum()) != 0:
        raise RuntimeError("portfolio replay audit failed")
    if float(summary.max_hold_s.max()) > 300.0:
        raise RuntimeError(f"maximum hold violated: {summary.max_hold_s.max()}")
    summary.to_csv(OUT / "policy_monthly_summary.csv", index=False)

    inner = summary[
        (summary.scheme == "walk_forward")
        & summary.month.isin(INNER_MONTHS)
        & (summary.latency_ms == 50)
    ]
    ranking = policy_rank(inner)
    ranking.to_csv(OUT / "inner_policy_ranking.csv", index=False)
    selected = str(ranking.iloc[0].policy)

    folds: list[dict[str, object]] = []
    for eval_month in INNER_MONTHS[2:]:
        history = inner[inner.month < eval_month]
        fold_rank = policy_rank(history)
        choice = str(fold_rank.iloc[0].policy)
        result = inner[(inner.month == eval_month) & (inner.policy == choice)].iloc[0]
        folds.append(
            {
                "eval_month": eval_month,
                "training_months": ",".join(str(value) for value in sorted(history.month.unique())),
                "selected_policy": choice,
                "selection_score": float(fold_rank.iloc[0].robust_selection_score),
                "eval_trades": int(result.trades),
                "eval_net_usd": float(result.net_sum_usd),
                "eval_mtm_max_drawdown_usd": float(result.mtm_max_drawdown_usd),
            }
        )
    nested = pd.DataFrame(folds)
    nested.to_csv(OUT / "nested_walk_forward.csv", index=False)

    selected_rows = summary[
        (summary.scheme == "frozen") & summary.month.isin(DEV_MONTHS) & (summary.policy == selected)
    ].sort_values(["month", "latency_ms"])
    selected_rows.to_csv(OUT / "selected_policy_development.csv", index=False)
    all_dev50 = summary[
        (summary.scheme == "frozen") & summary.month.isin(DEV_MONTHS) & (summary.latency_ms == 50)
    ].sort_values(["month", "policy"])
    all_dev50.to_csv(OUT / "all_policies_development_50ms.csv", index=False)

    ledger = pd.read_csv(OUT / "sequential_ledger.csv")
    selected_ledger = ledger[
        (ledger.scheme == "frozen") & ledger.month.isin(DEV_MONTHS) & (ledger.policy == selected)
    ].copy()
    selected_ledger.to_csv(OUT / "selected_policy_ledger.csv", index=False)
    for month, block in selected_ledger.groupby("month"):
        block[["group_id", "fill_ts", "exit_ts", "side", "entry_raw", "net_usd"]].to_csv(
            OUT / f"selected_mtm_ledger_{int(month)}.csv", index=False
        )

    make_plots(summary, selected)

    dev50 = selected_rows[selected_rows.latency_ms == 50]
    long_short = pd.read_csv(OUT / "direction_breakdown.csv")
    long_short = long_short[
        (long_short.scheme == "frozen")
        & long_short.month.isin(DEV_MONTHS)
        & (long_short.latency_ms == 50)
        & (long_short.policy == selected)
    ]
    ranking_view = ranking.head(8).copy()
    report = f"""# Frozen ML exit experiment: максимум 300 секунд

## Вердикт

**Готовой короткой стратегии не найдено.** Entry-модель и thresholds не менялись; исследовались только заранее зафиксированные exit policies. По walk-forward January–May без просмотра June/July была выбрана одна политика: `{selected}`. Её результаты на development months приведены ниже. June/July уже многократно просмотрены и не являются untouched test.

## Зафиксированная постановка

- entry: прежний LightGBM 100 ms score и train-derived 1% tails;
- corrected conservative FIFO, maker TTL 0.5 s;
- one-way latency 50/100/250/500 ms;
- никаких новых entry-фильтров;
- fixed hold: 30/60/120/300 s;
- symmetric executable-price barriers: ±10/±20/±40 GC ticks;
- flow exit: `0.5 × top-queue imbalance + 0.5 × aggressive-trade EWMA imbalance`; выход, если направленный score ≤−0.10 непрерывно 250 ms после minimum hold 1 s;
- barrier/flow market exit исполняется после scenario latency;
- hard timeout ровно 300 s; максимальное наблюдаемое holding time: `{summary.max_hold_s.max():.6f}s`;
- $5 round trip, один GC, максимум одна позиция;
- MFE/MAE и portfolio drawdown рассчитаны по continuous MBO events.

## Nested walk-forward

Entry-модель в каждом внутреннем месяце обучалась только на предшествующих месяцах. Exit выбирался по January–May при latency 50 ms с заранее фиксированным stability score: `median monthly net + worst monthly net`. После выбора одна и та же exit policy применена ко всем development months и latency.

{table(nested, [("eval_month", "Outer month", lambda x: str(int(x))), ("selected_policy", "Selected on prior months", str), ("eval_trades", "Trades", lambda x: str(int(x))), ("eval_net_usd", "Net", money), ("eval_mtm_max_drawdown_usd", "MTM DD", money)])}

Полный inner ranking:

{table(ranking_view, [("policy", "Policy", str), ("months", "Months", lambda x: str(int(x))), ("total_net_usd", "Total", money), ("median_month_net_usd", "Median month", money), ("worst_month_net_usd", "Worst month", money), ("positive_month_rate", "Positive months", pct), ("robust_selection_score", "Selection score", money)])}

## Замороженная политика на June/July

Сначала полный результат всех заранее объявленных exits при основной latency 50 ms:

{table(all_dev50, [("month", "Month", lambda x: str(int(x))), ("policy", "Policy", str), ("trades", "Trades", lambda x: str(int(x))), ("net_sum_usd", "Net", money), ("mtm_max_drawdown_usd", "True MTM DD", money), ("worst_exact_mae_usd", "Worst MAE", money), ("mean_hold_s", "Mean hold", lambda x: f"{x:.1f}s")])}

Every July policy at 50 ms is negative. `fixed_300s` is the only positive June cell (+$835), but July is −$755; это не стабильная стратегия.

### Одна preselected policy во всех latency

{table(selected_rows, [("month", "Month", lambda x: str(int(x))), ("latency_ms", "Latency", lambda x: f"{int(x)} ms"), ("trades", "Trades", lambda x: str(int(x))), ("net_sum_usd", "Net", money), ("positive_day_rate", "Positive days", pct), ("top5_day_profit_share", "Top-5 share", pct), ("mtm_max_drawdown_usd", "True MTM DD", money), ("worst_exact_mae_usd", "Worst trade MAE", money), ("mean_hold_s", "Mean hold", lambda x: f"{x:.1f}s")])}

### Direction, latency 50 ms

{table(long_short, [("month", "Month", lambda x: str(int(x))), ("direction", "Direction", str), ("trades", "Trades", lambda x: str(int(x))), ("net_usd", "Net", money), ("ev_usd", "EV", money)])}

`closed_trade_max_drawdown_usd` и `mtm_max_drawdown_usd` хранятся отдельно. Второй показатель включает executable bid/ask переоценку каждой открытой позиции на каждом MBO event и является настоящей просадкой стратегии.

## Ограничения

- Это development research, не подтверждение edge.
- August/September GC MBO отсутствуют, поэтому честный shadow невозможен.
- MGC MBO отсутствует; GC PnL/queue нельзя линейно переносить на MGC.
- Реальные и demo-ордера не размещались.
"""
    (OUT / "report.md").write_text(report, encoding="utf-8")
    (OUT / "selection.json").write_text(
        json.dumps(
            {
                "selected_policy": selected,
                "selection_months": INNER_MONTHS,
                "selection_latency_ms": 50,
                "selection_rule": "max median_month_net + worst_month_net; total net tie-break",
                "development_months": DEV_MONTHS,
                "untouched_test": None,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"selected_policy={selected}")
    print(selected_rows[["month", "latency_ms", "trades", "net_sum_usd", "mtm_max_drawdown_usd"]].to_string(index=False))


if __name__ == "__main__":
    main()
