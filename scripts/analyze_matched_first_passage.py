from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

from gc_mbo.binary import load_cadence
from gc_mbo.ctrader_costs import usd_per_million_round_trip_commission
from gc_mbo.dataset import PRICE_SCALE
from gc_mbo.mbo_lines import TICK_SIZE
from gc_mbo.state_transition import (
    StateSeries,
    build_state_series,
    gap_crossings,
    gap_source,
    mechanical_vwap_projection,
    meeting_outcome,
    trigger_indices,
)
from gc_mbo.vwap_entry import _rolling_sum


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "artifacts/features"
OUTPUT = ROOT / "artifacts/plots/matched-first-passage"
REPORT_JSON = ROOT / "artifacts/reports/matched_first_passage_experiment.json"
REPORT_MD = ROOT / "artifacts/reports/matched_first_passage_experiment.md"
MONTHS = (202606, 202607)
TRIGGERS = ("stall", "pressure_flip", "absorption", "replenishment")
WAIT_LIMITS = (10, 30)
OUTCOME_HORIZON = 300
PURGE_SECONDS = 630


def month_path(month: int) -> Path:
    paths = list(FEATURES.glob(f"*{month}01-*.cadence.bin.zst"))
    if len(paths) != 1:
        raise RuntimeError(f"expected one cadence file for {month}, got {paths}")
    return paths[0]


def first_touch(condition: np.ndarray) -> int | None:
    found = np.flatnonzero(condition)
    return int(found[0]) if len(found) else None


def evaluate_entry(
    rows: np.ndarray,
    series: StateSeries,
    cross: int,
    entry: int,
    deadline: int,
    predicted_vwap_120: np.ndarray,
) -> dict[str, float | int | str | bool]:
    direction = float(np.sign(series.gap_ticks[cross]))
    path = series.mid[entry : deadline + 1]
    progress = direction * (path - series.mid[entry]) / TICK_SIZE
    target_offset = first_touch(progress >= 2.0)
    stop_offset = first_touch(progress <= -2.0)
    if target_offset is not None and (stop_offset is None or target_offset < stop_offset):
        fixed_result = "target-first"
        exit_offset = target_offset
    elif stop_offset is not None:
        fixed_result = "stop-first"
        exit_offset = stop_offset
    else:
        fixed_result = "neither"
        exit_offset = len(path) - 1
    exit_index = entry + exit_offset

    initial_target = float(series.lines.vwap_5m[cross])
    initial_touch = first_touch(direction * (path - initial_target) >= 0)
    dynamic_gap = direction * series.gap_ticks[entry : deadline + 1]
    dynamic_touch = first_touch(dynamic_gap <= 0)
    predicted_target = float(predicted_vwap_120[entry])
    predicted_distance = direction * (predicted_target - series.mid[entry]) / TICK_SIZE
    predicted_touch = (
        first_touch(direction * (path - predicted_target) >= 0)
        if predicted_distance > 0
        else None
    )

    if direction > 0:
        entry_price = float(series.lines.ask[entry])
        exit_price = float(series.lines.bid[exit_index])
        gross = exit_price - entry_price
    else:
        entry_price = float(series.lines.bid[entry])
        exit_price = float(series.lines.ask[exit_index])
        gross = entry_price - exit_price
    commission = float(
        usd_per_million_round_trip_commission(
            entry_price, exit_price, quantity_units=1.0, rate_usd_per_million=25.0
        )
    )
    trade_path = progress[: exit_offset + 1]
    dynamic = meeting_outcome(
        rows, series, entry, horizon_seconds=deadline - entry, outer_barrier_ticks=2.0
    )
    return {
        "cross": cross,
        "entry": entry,
        "wait_seconds": entry - cross,
        "day": int(rows["ts"][cross]) // 86_400_000_000_000,
        "fixed_result": fixed_result,
        "pnl_usd": float(gross - commission),
        "gross_usd": float(gross),
        "commission_usd": commission,
        "mae_ticks": float(np.min(trade_path)),
        "mfe_ticks": float(np.max(trade_path)),
        "time_in_trade_seconds": int(exit_offset),
        "initial_vwap_touched": initial_touch is not None,
        "initial_vwap_tte_seconds": int(initial_touch) if initial_touch is not None else -1,
        "rolling_vwap_touched": dynamic_touch is not None,
        "rolling_vwap_tte_seconds": int(dynamic_touch) if dynamic_touch is not None else -1,
        "predicted_vwap_touched": predicted_touch is not None,
        "predicted_vwap_tte_seconds": int(predicted_touch) if predicted_touch is not None else -1,
        "predicted_vwap_distance_ticks": float(predicted_distance),
        "meeting_class": str(dynamic["class"]),
    }


def paired_summary(
    before: list[dict[str, object]], after: list[dict[str, object]], seed: int
) -> dict[str, object]:
    before_target = np.asarray([record["fixed_result"] == "target-first" for record in before])
    after_target = np.asarray([record["fixed_result"] == "target-first" for record in after])
    delta = after_target.astype(np.float64) - before_target.astype(np.float64)
    days = np.asarray([record["day"] for record in before], dtype=np.int64)
    unique, inverse = np.unique(days, return_inverse=True)
    sums = np.bincount(inverse, weights=delta, minlength=len(unique))
    counts = np.bincount(inverse, minlength=len(unique))
    rng = np.random.default_rng(seed)
    estimates = np.empty(2000)
    for iteration in range(len(estimates)):
        sample = rng.integers(0, len(unique), len(unique))
        estimates[iteration] = sums[sample].sum() / max(counts[sample].sum(), 1)
    wait_only = int(np.sum(after_target & ~before_target))
    cross_only = int(np.sum(before_target & ~after_target))
    discordant = wait_only + cross_only
    return {
        "target_first_delta_percentage_points": float(np.mean(delta) * 100),
        "day_cluster_bootstrap_95ci_percentage_points": [
            float(value * 100) for value in np.quantile(estimates, [0.025, 0.975])
        ],
        "both_target": int(np.sum(before_target & after_target)),
        "cross_only_target": cross_only,
        "wait_only_target": wait_only,
        "neither_target": int(np.sum(~before_target & ~after_target)),
        "mcnemar_exact_pvalue": float(
            binomtest(wait_only, discordant, 0.5, alternative="two-sided").pvalue
        )
        if discordant
        else 1.0,
    }


def summarize(records: list[dict[str, object]], opportunities: int) -> dict[str, object]:
    results = Counter(str(record["fixed_result"]) for record in records)
    pnl = np.asarray([record["pnl_usd"] for record in records], dtype=np.float64)
    mae = np.asarray([record["mae_ticks"] for record in records], dtype=np.float64)
    mfe = np.asarray([record["mfe_ticks"] for record in records], dtype=np.float64)
    time = np.asarray([record["time_in_trade_seconds"] for record in records], dtype=np.float64)
    return {
        "trades": len(records),
        "original_opportunities": opportunities,
        "coverage_pct": 100 * len(records) / max(opportunities, 1),
        "fixed_first_passage": dict(results),
        "target_first_pct": 100 * results.get("target-first", 0) / max(len(records), 1),
        "stop_first_pct": 100 * results.get("stop-first", 0) / max(len(records), 1),
        "neither_pct": 100 * results.get("neither", 0) / max(len(records), 1),
        "initial_vwap_touch_pct": 100 * np.mean([record["initial_vwap_touched"] for record in records]) if records else 0.0,
        "rolling_vwap_touch_pct": 100 * np.mean([record["rolling_vwap_touched"] for record in records]) if records else 0.0,
        "predicted_vwap_touch_pct": 100 * np.mean([record["predicted_vwap_touched"] for record in records]) if records else 0.0,
        "mean_pnl_per_trade_usd": float(np.mean(pnl)) if len(pnl) else 0.0,
        "pnl_per_original_opportunity_usd": float(np.sum(pnl) / max(opportunities, 1)),
        "total_pnl_usd": float(np.sum(pnl)),
        "win_rate_pct": 100 * float(np.mean(pnl > 0)) if len(pnl) else 0.0,
        "mean_mae_ticks": float(np.mean(mae)) if len(mae) else 0.0,
        "mae_p05_ticks": float(np.quantile(mae, 0.05)) if len(mae) else 0.0,
        "mean_mfe_ticks": float(np.mean(mfe)) if len(mfe) else 0.0,
        "mean_time_in_trade_seconds": float(np.mean(time)) if len(time) else 0.0,
        "pnl_p05_usd": float(np.quantile(pnl, 0.05)) if len(pnl) else 0.0,
    }


def nested_episodes(series: StateSeries, crosses: np.ndarray) -> dict[str, object]:
    output: dict[str, object] = {}
    for threshold in (4.0, 8.0, 16.0):
        reached = 0
        met_before = 0
        for raw_cross in crosses:
            cross = int(raw_cross)
            direction = float(np.sign(series.gap_ticks[cross]))
            future = direction * series.gap_ticks[cross + 1 : cross + OUTCOME_HORIZON + 1]
            hit_threshold = first_touch(future >= threshold)
            hit_meeting = first_touch(future <= 0)
            if hit_threshold is not None and (hit_meeting is None or hit_threshold < hit_meeting):
                reached += 1
            elif hit_meeting is not None:
                met_before += 1
        output[f"{threshold:g}t"] = {
            "initial_2t_episodes": len(crosses),
            "reached_before_meeting": reached,
            "reached_before_meeting_pct": 100 * reached / max(len(crosses), 1),
            "meeting_before_threshold": met_before,
            "meeting_before_threshold_pct": 100 * met_before / max(len(crosses), 1),
        }
    return output


def oracle_vwap_metrics(series: StateSeries, entries: np.ndarray) -> dict[str, object]:
    volume_prefix = np.r_[0.0, np.cumsum(series.trade_volume, dtype=np.float64)]
    notional_prefix = np.r_[0.0, np.cumsum(series.trade_notional, dtype=np.float64)]
    volume_300 = _rolling_sum(series.trade_volume, 300, series.segment_start)
    notional_300 = _rolling_sum(series.trade_notional, 300, series.segment_start)
    mean_volume_60 = _rolling_sum(series.trade_volume, 60, series.segment_start) / np.minimum(
        np.arange(len(series.mid)) - series.segment_start + 1, 60
    )
    output: dict[str, object] = {}
    for horizon in (30, 60, 120):
        retained = 300 - horizon
        retained_volume = _rolling_sum(series.trade_volume, retained, series.segment_start)[entries]
        retained_notional = _rolling_sum(series.trade_notional, retained, series.segment_start)[entries]
        future_volume = volume_prefix[entries + horizon + 1] - volume_prefix[entries + 1]
        future_notional = notional_prefix[entries + horizon + 1] - notional_prefix[entries + 1]
        expected_volume = mean_volume_60[entries] * horizon
        incoming_vwap = np.divide(
            future_notional,
            future_volume,
            out=series.mid[entries].copy() * PRICE_SCALE,
            where=future_volume > 0,
        )
        actual = series.lines.vwap_5m[entries + horizon]
        predictions = {
            "persistence": series.lines.vwap_5m[entries],
            "mechanical": np.divide(
                retained_notional + expected_volume * series.mid[entries] * PRICE_SCALE,
                retained_volume + expected_volume,
                out=series.lines.vwap_5m[entries].copy() * PRICE_SCALE,
                where=(retained_volume + expected_volume) > 0,
            )
            / PRICE_SCALE,
            "volume_oracle": np.divide(
                retained_notional + future_volume * series.mid[entries] * PRICE_SCALE,
                retained_volume + future_volume,
                out=series.lines.vwap_5m[entries].copy() * PRICE_SCALE,
                where=(retained_volume + future_volume) > 0,
            )
            / PRICE_SCALE,
            "price_oracle": np.divide(
                retained_notional + expected_volume * incoming_vwap,
                retained_volume + expected_volume,
                out=series.lines.vwap_5m[entries].copy() * PRICE_SCALE,
                where=(retained_volume + expected_volume) > 0,
            )
            / PRICE_SCALE,
            "full_oracle": np.divide(
                retained_notional + future_notional,
                retained_volume + future_volume,
                out=series.lines.vwap_5m[entries].copy() * PRICE_SCALE,
                where=(retained_volume + future_volume) > 0,
            )
            / PRICE_SCALE,
        }
        result: dict[str, object] = {}
        for name, prediction in predictions.items():
            error = (prediction - actual) / TICK_SIZE
            result[name] = {
                "mae_ticks": float(np.mean(np.abs(error))),
                "rmse_ticks": float(np.sqrt(np.mean(error * error))),
                "bias_ticks": float(np.mean(error)),
            }
        output[f"{horizon}s"] = result
    return output


def source_breakdown(
    records: list[dict[str, object]],
    sources: dict[int, str],
) -> dict[str, object]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for record in records:
        grouped[sources[int(record["cross"])]].append(record)
    output: dict[str, object] = {}
    for source, group in grouped.items():
        item = summarize(group, len(group))
        classes = Counter(str(record["meeting_class"]) for record in group)
        item["meeting_classes"] = dict(classes)
        item["price_led_pct"] = 100 * classes.get("price-led", 0) / max(len(group), 1)
        item["vwap_led_pct"] = 100 * classes.get("vwap-led", 0) / max(len(group), 1)
        output[source] = item
    return output


def process_month(month: int) -> dict[str, object]:
    rows = load_cadence(month_path(month))
    series = build_state_series(rows)
    crosses = gap_crossings(
        rows,
        series,
        2.0,
        horizon_seconds=OUTCOME_HORIZON + max(WAIT_LIMITS),
        purge_seconds=PURGE_SECONDS,
    )
    prediction = mechanical_vwap_projection(series, 120)
    volume_prefix = np.r_[0.0, np.cumsum(series.trade_volume, dtype=np.float64)]
    notional_prefix = np.r_[0.0, np.cumsum(series.trade_notional, dtype=np.float64)]
    sources = {
        int(cross): str(gap_source(series, int(cross), volume_prefix, notional_prefix)["source"])
        for cross in crosses
    }
    cross_records = [
        evaluate_entry(rows, series, int(cross), int(cross), int(cross) + OUTCOME_HORIZON, prediction)
        for cross in crosses
    ]
    result: dict[str, object] = {
        "crosses": len(crosses),
        "cross_policy": summarize(cross_records, len(crosses)),
        "nested_episodes": nested_episodes(series, crosses),
        "source_breakdown": source_breakdown(cross_records, sources),
        "matched_triggers": {},
        "oracle_vwap": oracle_vwap_metrics(series, crosses),
    }
    found_by_cross = {
        int(cross): trigger_indices(rows, series, int(cross), max_wait_seconds=max(WAIT_LIMITS))
        for cross in crosses
    }
    cross_map = {int(record["cross"]): record for record in cross_records}
    for trigger in TRIGGERS:
        result["matched_triggers"][trigger] = {}
        for wait_limit in WAIT_LIMITS:
            activated = [
                int(cross)
                for cross in crosses
                if found_by_cross[int(cross)][trigger] is not None
                and int(found_by_cross[int(cross)][trigger]) - int(cross) <= wait_limit
            ]
            wait_records = [
                evaluate_entry(
                    rows,
                    series,
                    cross,
                    int(found_by_cross[cross][trigger]),
                    cross + OUTCOME_HORIZON,
                    prediction,
                )
                for cross in activated
            ]
            matched_cross = [cross_map[cross] for cross in activated]
            result["matched_triggers"][trigger][f"{wait_limit}s"] = {
                "cross_same_episodes": summarize(matched_cross, len(activated)),
                "wait_same_episodes": summarize(wait_records, len(activated)),
                "skip_policy_all_opportunities": summarize(wait_records, len(crosses)),
                "paired": paired_summary(
                    matched_cross,
                    wait_records,
                    20260806 + month + wait_limit + sum(map(ord, trigger)),
                ),
            }
    return result


def plot(report: dict[str, object]) -> list[str]:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)
    labels = [f"{trigger}\n{wait}s" for trigger in TRIGGERS for wait in WAIT_LIMITS]
    x = np.arange(len(labels))
    for axis, month in zip(axes, map(str, MONTHS)):
        matched = report["months"][month]["matched_triggers"]
        cross_values, wait_values = [], []
        for trigger in TRIGGERS:
            for wait in WAIT_LIMITS:
                item = matched[trigger][f"{wait}s"]
                cross_values.append(item["cross_same_episodes"]["target_first_pct"])
                wait_values.append(item["wait_same_episodes"]["target_first_pct"])
        axis.plot(x, cross_values, marker="o", label="cross on matched episodes")
        axis.plot(x, wait_values, marker="s", label="wait trigger")
        axis.set_title(f"Matched fixed +2t/-2t first passage: {month}")
        axis.set_ylabel("Target-first, %")
        axis.set_xticks(x, labels, rotation=35, ha="right")
        axis.grid(alpha=0.2)
        axis.legend()
    figure.tight_layout()
    path = OUTPUT / "matched-trigger-target-first.png"
    figure.savefig(path)
    plt.close(figure)
    paths.append(path.relative_to(ROOT).as_posix())

    figure, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)
    for axis, month in zip(axes, map(str, MONTHS)):
        nested = report["months"][month]["nested_episodes"]
        labels_nested = ["4t", "8t", "16t"]
        axis.bar(labels_nested, [nested[label]["reached_before_meeting_pct"] for label in labels_nested])
        axis.set_title(f"Same 2t episodes reaching larger gap: {month}")
        axis.set_ylabel("Reached before VWAP meeting, %")
        axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    path = OUTPUT / "nested-gap-episodes.png"
    figure.savefig(path)
    plt.close(figure)
    paths.append(path.relative_to(ROOT).as_posix())

    figure, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)
    for axis, month in zip(axes, map(str, MONTHS)):
        oracle = report["months"][month]["oracle_vwap"]
        horizons = [30, 60, 120]
        for model in ("persistence", "mechanical", "volume_oracle", "price_oracle"):
            axis.plot(horizons, [oracle[f"{h}s"][model]["mae_ticks"] for h in horizons], marker="o", label=model)
        axis.set_title(f"VWAP oracle decomposition: {month}")
        axis.set_xlabel("Horizon, seconds")
        axis.set_ylabel("MAE, ticks")
        axis.grid(alpha=0.2)
        axis.legend()
    figure.tight_layout()
    path = OUTPUT / "vwap-oracle-decomposition.png"
    figure.savefig(path)
    plt.close(figure)
    paths.append(path.relative_to(ROOT).as_posix())
    return paths


def write_markdown(report: dict[str, object]) -> None:
    lines = [
        "# Matched first-passage и VWAP oracle experiment",
        "",
        "Июнь — validation, июль — независимое сравнение. Все cross-эпизоды разделены минимум 630 секундами. Для matched-сравнения cross и wait используют один и тот же первоначальный эпизод и общий deadline cross+300s.",
        "",
        "Fixed timing target: движение цены на 2 GC-тика к VWAP раньше движения на 2 тика наружу. PnL является диагностическим GC→cTrader proxy: реальный Databento BBO, 0.01 lot = 1 oz, комиссия $25/$1m/side; это не проверка XAUUSD latency/basis.",
        "",
    ]
    for month in map(str, MONTHS):
        data = report["months"][month]
        cross = data["cross_policy"]
        lines.extend([
            f"## {month}",
            "",
            f"Cross episodes: `{data['crosses']}`. Fixed target-first `{cross['target_first_pct']:.2f}%`, stop-first `{cross['stop_first_pct']:.2f}%`, mean PnL/trade `${cross['mean_pnl_per_trade_usd']:.4f}`, mean MAE `{cross['mean_mae_ticks']:.2f}t`.",
            "",
            "| Trigger | Max wait | Coverage | Cross target-first, matched | Wait target-first | Paired delta [day 95% CI] | Wait MAE | Wait PnL/trade | PnL/original opportunity |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for trigger in TRIGGERS:
            for wait in WAIT_LIMITS:
                item = data["matched_triggers"][trigger][f"{wait}s"]
                before = item["cross_same_episodes"]
                after = item["wait_same_episodes"]
                skip = item["skip_policy_all_opportunities"]
                paired = item["paired"]
                lines.append(
                    f"| {trigger} | {wait}s | {skip['coverage_pct']:.1f}% | {before['target_first_pct']:.2f}% | {after['target_first_pct']:.2f}% | {paired['target_first_delta_percentage_points']:+.2f}pp [{paired['day_cluster_bootstrap_95ci_percentage_points'][0]:+.2f}, {paired['day_cluster_bootstrap_95ci_percentage_points'][1]:+.2f}] | {after['mean_mae_ticks']:.2f}t | ${after['mean_pnl_per_trade_usd']:.4f} | ${skip['pnl_per_original_opportunity_usd']:.4f} |"
                )
        lines.extend(["", "Nested episodes:", "", "| Threshold | Reached before meeting | Meeting before threshold |", "|---:|---:|---:|"])
        for threshold, item in data["nested_episodes"].items():
            lines.append(f"| {threshold} | {item['reached_before_meeting_pct']:.2f}% | {item['meeting_before_threshold_pct']:.2f}% |")
        lines.extend(["", "Source breakdown:", "", "| Source | Events | Target-first | Stop-first | Price-led | VWAP-led | MAE |", "|---|---:|---:|---:|---:|---:|---:|"])
        for source, item in data["source_breakdown"].items():
            lines.append(f"| {source} | {item['trades']} | {item['target_first_pct']:.2f}% | {item['stop_first_pct']:.2f}% | {item['price_led_pct']:.2f}% | {item['vwap_led_pct']:.2f}% | {item['mean_mae_ticks']:.2f}t |")
        lines.append("")
    lines.extend(["## Oracle decomposition", "", "MAE каждой модели относительно фактического будущего rolling VWAP находится в JSON и на графике. `Volume oracle` подставляет фактический будущий объём при flat current price; `Price oracle` подставляет фактическую incoming trade VWAP при прогнозном объёме; `Full oracle` является sanity check.", "", "## Графики", ""])
    for path in report["plots"]:
        lines.extend([f"![{Path(path).stem}](../plots/matched-first-passage/{Path(path).name})", ""])
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    report: dict[str, object] = {
        "design": {
            "months": {"validation": 202606, "comparison": 202607},
            "fixed_barriers_ticks": {"inward": 2, "outward": 2},
            "deadline_seconds_from_cross": OUTCOME_HORIZON,
            "purge_seconds": PURGE_SECONDS,
            "position_oz": 1.0,
            "commission_usd_per_million_per_side": 25.0,
            "execution_warning": "diagnostic GC BBO proxy, not cTrader XAUUSD latency/basis validation",
        },
        "months": {},
    }
    for month in MONTHS:
        report["months"][str(month)] = process_month(month)
    report["plots"] = plot(report)
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_markdown(report)
    print(json.dumps({"report": str(REPORT_JSON), "plots": report["plots"]}, indent=2))


if __name__ == "__main__":
    main()
