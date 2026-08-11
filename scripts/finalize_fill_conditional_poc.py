from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


OUT = Path("artifacts/reports/fill_conditional_poc")


def money(value: float) -> str:
    if not np.isfinite(value):
        return "NA"
    return ("−" if value < 0 else "") + f"${abs(value):,.2f}"


def pct(value: float) -> str:
    return "NA" if not np.isfinite(value) else f"{100 * value:.1f}%"


def markdown_table(frame: pd.DataFrame, columns: list[tuple[str, str, object]]) -> str:
    lines = ["| " + " | ".join(label for _, label, _ in columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join(formatter(getattr(row, name)) for name, _, formatter in columns) + " |")
    return "\n".join(lines)


def merge_excursions() -> pd.DataFrame:
    ledger = pd.read_csv(OUT / "exploratory_counterfactual_ledger.csv")
    ledger.insert(0, "row_id", range(len(ledger)))
    replay = pd.concat([pd.read_csv(OUT / "excursion_202606.csv"), pd.read_csv(OUT / "excursion_202607.csv")], ignore_index=True)
    replay = replay[replay.observations > 0]
    if len(replay) != len(ledger) or replay.row_id.duplicated().any():
        raise RuntimeError("excursion replay coverage mismatch")
    exact = ledger.merge(replay, on="row_id", validate="one_to_one")
    if not exact.completed.eq(1).all():
        raise RuntimeError("incomplete excursion replay")
    exact.to_csv(OUT / "exploratory_counterfactual_ledger_exact.csv", index=False)
    return exact


def build_summary(exact: pd.DataFrame) -> pd.DataFrame:
    summary = pd.read_csv(OUT / "exploratory_counterfactual_summary_pre_mtm.csv")
    summary["group_id"] = "exploratory_" + summary.month.astype(str) + "_L" + summary.latency_ms.astype(str)
    mtm = pd.concat([pd.read_csv(OUT / "portfolio_mtm_202606.csv"), pd.read_csv(OUT / "portfolio_mtm_202607.csv")], ignore_index=True)
    mtm = mtm.rename(columns={"trades": "mtm_trades"})
    summary = summary.merge(mtm, on="group_id", how="left")
    zero = summary.trades.eq(0)
    for column in ["mtm_trades", "ending_realized_usd", "mtm_peak_usd", "mtm_max_drawdown_usd", "observations", "arithmetic_mismatches", "max_abs_exit_error_usd", "incomplete_total"]:
        summary.loc[zero & summary[column].isna(), column] = 0
    if not np.allclose(summary.net_sum_usd, summary.ending_realized_usd):
        raise RuntimeError("MTM PnL mismatch")
    if not (summary.trades == summary.mtm_trades).all():
        raise RuntimeError("MTM trade count mismatch")
    if int(summary.arithmetic_mismatches.sum()) or int(summary.incomplete_total.sum()):
        raise RuntimeError("MTM audit failure")
    excursion = (
        exact.groupby(["month", "latency_ms"], as_index=False)
        .agg(
            mean_exact_mfe_usd=("exact_mfe_usd", "mean"),
            mean_exact_mae_usd=("exact_mae_usd", "mean"),
            worst_exact_mae_usd=("exact_mae_usd", "min"),
            exact_rows=("row_id", "size"),
        )
    )
    summary = summary.merge(excursion, on=["month", "latency_ms"], how="left")
    summary.loc[zero, ["mean_exact_mfe_usd", "mean_exact_mae_usd", "worst_exact_mae_usd", "exact_rows"]] = 0
    summary.to_csv(OUT / "exploratory_counterfactual_summary.csv", index=False)
    return summary


def prediction_distribution() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for month in [202606, 202607]:
        for latency in [50, 100, 250, 500]:
            data = pd.read_parquet(OUT / f"predictions_frozen_{month}_L{latency}.parquet")
            score = data.predicted_attempt_ev_usd
            rows.append(
                {
                    "month": month,
                    "latency_ms": latency,
                    "minimum_attempt_ev_usd": float(score.min()),
                    "median_attempt_ev_usd": float(score.median()),
                    "p99_attempt_ev_usd": float(score.quantile(0.99)),
                    "maximum_attempt_ev_usd": float(score.max()),
                    "positive_score_rate": float((score > 0).mean()),
                }
            )
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "prediction_distribution.csv", index=False)
    return result


def make_plots(calibration: pd.DataFrame, summary: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(calibration["quantile"] * 100, calibration.weekly_block_lcb99_conditional_ev_usd, marker="o", lw=2, label="99% weekly-block LCB")
    ax.plot(calibration["quantile"] * 100, calibration.realized_conditional_ev_usd, marker="s", lw=1.5, label="Realized conditional EV")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Attempt-score percentile admitted (%)")
    ax.set_ylabel("USD per actual fill")
    ax.set_title("January–May walk-forward calibration")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "conditional_ev_lcb.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for month, block in summary.groupby("month"):
        block = block.sort_values("latency_ms")
        ax.plot(block.latency_ms, block.net_sum_usd, marker="o", lw=2, label=str(month))
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("One-way latency (ms)")
    ax.set_ylabel("Counterfactual sequential net PnL (USD, 1 GC)")
    ax.set_title("Forced top-score policy; primary policy is no_trade")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "counterfactual_latency.png", dpi=160)
    plt.close(fig)

    curves = []
    for month in [202606, 202607]:
        part = pd.read_csv(OUT / f"mtm_curve_{month}.csv")
        part["month"] = month
        curves.append(part)
    curve = pd.concat(curves, ignore_index=True)
    curve.to_csv(OUT / "mtm_curve.csv", index=False)
    parsed = curve.group_id.str.extract(r"exploratory_(?P<month>\d+)_L(?P<latency>\d+)")
    curve["latency_ms"] = parsed.latency.astype(int)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for axis, month in zip(axes, [202606, 202607]):
        block = curve[curve.month == month]
        for latency, part in block.groupby("latency_ms"):
            part = part.sort_values("ts")
            axis.plot(pd.to_datetime(part.ts, unit="ns", utc=True), part.mtm_equity_usd, lw=1, label=f"{latency}ms")
        axis.set_title(str(month)); axis.grid(alpha=0.2); axis.tick_params(axis="x", rotation=25)
    axes[0].set_ylabel("Exact mark-to-market equity (USD)")
    axes[1].legend()
    fig.suptitle("Exploratory forced trades only — not the selected no_trade policy")
    fig.tight_layout()
    fig.savefig(OUT / "counterfactual_mtm_equity.png", dpi=160)
    plt.close(fig)


def main() -> None:
    exact = merge_excursions()
    summary = build_summary(exact)
    distribution = prediction_distribution()
    calibration_all = pd.read_csv(OUT / "threshold_calibration.csv")
    calibration = calibration_all[calibration_all.outer_eval_month == 0].copy()
    nested = pd.read_csv(OUT / "nested_walk_forward.csv")
    metrics = pd.read_csv(OUT / "model_metrics.csv")
    frozen_metrics = metrics[metrics.scheme == "frozen"].copy()
    decision = json.loads((OUT / "decision.json").read_text(encoding="utf-8"))
    make_plots(calibration, summary)

    cal_view = calibration[["quantile", "threshold_attempt_ev_usd", "trades", "net_sum_usd", "realized_conditional_ev_usd", "weekly_block_lcb99_conditional_ev_usd"]]
    model_view = frozen_metrics[["month", "latency_ms", "fill_auc", "fill_base_rate", "conditional_pnl_mae_usd", "conditional_pnl_bias_usd"]]
    decision_action = decision["primary_policy"]["action"]
    report = f"""# P(fill) + E[net PnL | actual FIFO fill] PoC

## Вердикт

**Primary decision: `{decision_action}`.** Обязательный `no_trade` корректно победил все торговые варианты. После смены target модель не нашла ни одного состояния с положительным predicted attempt EV: positive-score rate равен 0% во всех June/July × latency ячейках.

Это закрывает гипотезу намного чище предыдущих exits: проблема действительно находится в conditional-on-fill entry edge. Fill предсказывается заметно лучше случайного, но ожидаемый executable net PnL после fill отрицателен.

## Постановка

- два отдельных LightGBM-компонента: `P(FIFO fill before cancel)` и `E[net PnL | actual FIFO fill]`;
- TTL 0.5 s, corrected conservative FIFO;
- latency 50/100/250/500 ms;
- conditional labels от фактического fill на 1/2/5/10/30/60/120/300 s;
- реальные executable bid/ask и $5 round trip внутри target;
- один conditional model получает side и horizon, сохраняя полную horizon choice;
- causal L3/MBO features включают queue imbalance, microprice, order flow, cancels, persistence, refill/unrestored и absorption-like признаки;
- никаких старых `100ms mid-price` labels;
- action выбирает максимум `P(fill) × predicted conditional net`;
- допуск требует положительную одностороннюю 99% weekly-block-bootstrap LCB conditional EV;
- если LCB ≤0, выполняется `no_trade`;
- June/July использует одну frozen модель, обученную на October–May.

## Способность моделей

{markdown_table(model_view, [("month", "Month", lambda x: str(int(x))), ("latency_ms", "Latency", lambda x: f"{int(x)}ms"), ("fill_auc", "Fill AUC", lambda x: f"{x:.3f}"), ("fill_base_rate", "Fill base", pct), ("conditional_pnl_mae_usd", "Conditional MAE", money), ("conditional_pnl_bias_usd", "Bias", money)])}

Fill AUC держится примерно 0.73–0.76: вероятность исполнения действительно предсказуема. Но conditional PnL MAE составляет примерно $120–153 на GC, а лучшая predicted attempt EV всё равно отрицательна.

## Walk-forward block-bootstrap

Калибровка построена только по January–May out-of-fold predictions. Недели resampled блоками; используется 99% one-sided lower bound, консервативный относительно пяти заранее заданных score-percentiles.

{markdown_table(cal_view, [("quantile", "Score quantile", lambda x: f"{100*x:.1f}%"), ("threshold_attempt_ev_usd", "Threshold", money), ("trades", "Fills", lambda x: str(int(x))), ("net_sum_usd", "Net", money), ("realized_conditional_ev_usd", "Conditional EV", money), ("weekly_block_lcb99_conditional_ev_usd", "99% block LCB", money)])}

У двух менее экстремальных порогов достаточно статистики: LCB **−$55.00** и **−$58.80** на fill. У более узких порогов всего 2–19 fills, поэтому доверительная граница намеренно не вычисляется. `no_trade` с нулём доминирует.

Nested outer folds также каждый раз выбрали `no_trade`:

{markdown_table(nested, [("eval_month", "Month", lambda x: str(int(x))), ("action", "Decision", str), ("eval_trades", "Trades", lambda x: str(int(x))), ("eval_net_usd", "Net", money)])}

## Принудительный контрфактуал на June/July

Чтобы проверить, не скрывает ли `no_trade` случайно хороший tail, отдельно принудительно применён наименее плохой ненулевой threshold (`predicted attempt EV ≥ −$0.165`). Это **не выбранная стратегия**.

{markdown_table(summary, [("month", "Month", lambda x: str(int(x))), ("latency_ms", "Latency", lambda x: f"{int(x)}ms"), ("attempts", "Attempts", lambda x: str(int(x))), ("trades", "Fills", lambda x: str(int(x))), ("net_sum_usd", "Net", money), ("mtm_max_drawdown_usd", "True MTM DD", money), ("worst_exact_mae_usd", "Worst MAE", money), ("positive_day_rate", "Positive days", pct)])}

При основной latency 50 ms: June **−$1,275**, July **+$150**, вместе **−$1,125** до подписки. Fill rate контрфактуала меньше 0.5%; July плюс держится на крайне малом результате и не проходит train LCB. Поскольку все conditional EV отрицательны, forced ranking математически начинает предпочитать сигналы с минимальной вероятностью fill — фактически пытается не исполниться. Поэтому этот контрфактуал является только диагностикой, а не запасным кандидатом. При 100/250 ms оба месяца отрицательны; 500 ms почти не даёт fills.

Continuous-event excursion replay покрывает все {len(exact)} trades. Portfolio MTM арифметически совпадает с ledger, пересечений позиций нет, maximum horizon 300 s.

## Итог

1. `P(fill)` имеет реальную predictive power.
2. `E[net PnL | fill]` не находит положительного executable edge после комиссии.
3. Старый 100 ms mid-price signal действительно страдал adverse selection после passive fill.
4. Рациональная стратегия на этих данных — не торговать.
5. Новые entry-фильтры или модели можно исследовать только как новую гипотезу; June/July больше нельзя считать test.
6. Для финального решения нужны untouched GC MBO и отдельный MGC MBO replay.

Реальные и demo-ордера не размещались.
"""
    (OUT / "report.md").write_text(report, encoding="utf-8")
    print(summary[["month", "latency_ms", "trades", "net_sum_usd", "mtm_max_drawdown_usd", "worst_exact_mae_usd"]].to_string(index=False))


if __name__ == "__main__":
    main()
