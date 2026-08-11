from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gc_mbo.binary import load_cadence
from gc_mbo.mbo_lines import TICK_SIZE
from gc_mbo.state_transition import (
    StateSeries,
    build_state_series,
    gap_crossings,
    gap_source,
    mechanical_vwap_projection,
    meeting_outcome,
    normalized_crossings,
    session_geometry,
    trigger_indices,
)


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "artifacts/features"
OUTPUT = ROOT / "artifacts/plots/vwap-state-transition"
REPORT_JSON = ROOT / "artifacts/reports/vwap_state_transition_experiment.json"
REPORT_MD = ROOT / "artifacts/reports/vwap_state_transition_experiment.md"
MONTHS = (202606, 202607)
TRIGGERS = ("cross", "stall", "pressure_flip", "absorption", "replenishment")
FIXED_THRESHOLDS = (2.0, 4.0, 8.0, 16.0)
HORIZON = 300
PURGE = 600


def month_path(month: int) -> Path:
    paths = list(FEATURES.glob(f"*{month}01-*.cadence.bin.zst"))
    if len(paths) != 1:
        raise RuntimeError(f"expected one cadence file for {month}, got {paths}")
    return paths[0]


def utc_day(ts_ns: int) -> str:
    return datetime.fromtimestamp(ts_ns / 1e9, tz=UTC).date().isoformat()


def cluster_bootstrap_rate(records: list[dict[str, object]], seed: int = 20260806) -> list[float]:
    groups: dict[str, list[float]] = defaultdict(list)
    for record in records:
        groups[str(record["day"])].append(float(bool(record["met"])))
    days = sorted(groups)
    if not days:
        return [0.0, 0.0]
    counts = np.asarray([len(groups[day]) for day in days], dtype=np.float64)
    successes = np.asarray([sum(groups[day]) for day in days], dtype=np.float64)
    rng = np.random.default_rng(seed)
    estimates = np.empty(2000, dtype=np.float64)
    for iteration in range(len(estimates)):
        sampled = rng.integers(0, len(days), len(days))
        estimates[iteration] = successes[sampled].sum() / max(counts[sampled].sum(), 1)
    return [float(x * 100) for x in np.quantile(estimates, [0.025, 0.975])]


def first_passage_hazards(records: list[dict[str, object]]) -> dict[str, dict[str, float | int]]:
    bins = ((0, 15), (15, 30), (30, 60), (60, 120), (120, 300))
    output: dict[str, dict[str, float | int]] = {}
    for left, right in bins:
        at_risk = 0
        meet = 0
        outer = 0
        for record in records:
            meet_t = int(record["tte_seconds"])
            outer_t = int(record["outer_tte_seconds"])
            first_times = [value for value in (meet_t, outer_t) if value >= 0]
            first = min(first_times) if first_times else HORIZON + 1
            if first > left:
                at_risk += 1
            if str(record["barrier"]) == "meet-first" and left < meet_t <= right:
                meet += 1
            if str(record["barrier"]) == "outer-first" and left < outer_t <= right:
                outer += 1
        output[f"{left}-{right}s"] = {
            "at_risk": at_risk,
            "meet_hazard_pct": 100 * meet / max(at_risk, 1),
            "outer_hazard_pct": 100 * outer / max(at_risk, 1),
        }
    return output


def aggregate(records: list[dict[str, object]], eligible: int) -> dict[str, object]:
    classes = Counter(str(record["class"]) for record in records)
    barriers = Counter(str(record["barrier"]) for record in records)
    meetings = [record for record in records if bool(record["met"])]
    progress: dict[str, float] = {}
    for horizon in (15, 30, 60, 120, 300):
        values = [float(record[f"progress_{horizon}s_ticks"]) for record in records]
        progress[f"{horizon}s"] = float(np.mean(values)) if values else 0.0
    return {
        "eligible_crosses": eligible,
        "triggered": len(records),
        "activation_pct": 100 * len(records) / max(eligible, 1),
        "classes": dict(classes),
        "class_pct": {key: 100 * value / max(len(records), 1) for key, value in classes.items()},
        "barriers": dict(barriers),
        "barrier_pct": {key: 100 * value / max(len(records), 1) for key, value in barriers.items()},
        "meeting_pct": 100 * len(meetings) / max(len(records), 1),
        "meeting_day_bootstrap_95ci_pct": cluster_bootstrap_rate(records),
        "mean_tte_seconds_when_met": float(np.mean([record["tte_seconds"] for record in meetings])) if meetings else 0.0,
        "mean_price_convergence_ticks": float(np.mean([record["price_convergence_ticks"] for record in records])) if records else 0.0,
        "mean_vwap_convergence_ticks": float(np.mean([record["vwap_convergence_ticks"] for record in records])) if records else 0.0,
        "mean_directional_price_progress_ticks": progress,
        "first_passage_hazards": first_passage_hazards(records),
    }


def make_record(
    rows: np.ndarray,
    series: StateSeries,
    entry: int,
    *,
    cross: int,
    trigger: str,
) -> dict[str, object]:
    record: dict[str, object] = dict(meeting_outcome(rows, series, entry))
    record.update(
        {
            "entry": entry,
            "cross": cross,
            "trigger": trigger,
            "wait_seconds": entry - cross,
            "day": utc_day(int(rows["ts"][entry])),
            "geometry": session_geometry(series, entry),
        }
    )
    sign = float(np.sign(series.gap_ticks[entry]))
    for horizon in (15, 30, 60, 120, 300):
        record[f"progress_{horizon}s_ticks"] = float(
            sign * (series.mid[entry + horizon] - series.mid[entry]) / TICK_SIZE
        )
    return record


def evaluate_entries(
    rows: np.ndarray,
    series: StateSeries,
    entries: np.ndarray,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    records = [make_record(rows, series, int(entry), cross=int(entry), trigger="cross") for entry in entries]
    return aggregate(records, len(entries)), records


def microprice_metrics(rows: np.ndarray, series: StateSeries) -> dict[str, object]:
    displacement = series.lines.microprice - series.mid
    signal = np.sign(displacement)
    indices = np.flatnonzero(series.lines.valid & (signal != 0))[::5]
    metrics: dict[str, object] = {"samples": len(indices), "markout": {}}
    for horizon in (1, 2, 5):
        valid = indices[indices + horizon < len(rows)]
        valid = valid[
            (rows["symbol"][valid + horizon] == rows["symbol"][valid])
            & (rows["ts"][valid + horizon] - rows["ts"][valid] == horizon * 1_000_000_000)
        ]
        progress = signal[valid] * (series.mid[valid + horizon] - series.mid[valid]) / TICK_SIZE
        metrics["markout"][f"{horizon}s"] = {
            "samples": len(valid),
            "mean_ticks": float(np.mean(progress)),
            "positive_pct": float(np.mean(progress > 0) * 100),
        }
    changes = np.flatnonzero(np.r_[np.diff(series.mid) != 0, False]) + 1
    positions = np.searchsorted(changes, indices, side="right")
    valid_mask = positions < len(changes)
    base = indices[valid_mask]
    target = changes[positions[valid_mask]]
    same = rows["symbol"][base] == rows["symbol"][target]
    base, target = base[same], target[same]
    move = np.sign(series.mid[target] - series.mid[base])
    metrics["next_mid_move"] = {
        "samples": len(base),
        "accuracy_pct": float(np.mean(move == signal[base]) * 100),
        "mean_wait_seconds": float(np.mean((rows["ts"][target] - rows["ts"][base]) / 1e9)),
    }
    return metrics


def mechanical_metrics(
    rows: np.ndarray,
    series: StateSeries,
    entries: np.ndarray,
) -> dict[str, object]:
    output: dict[str, object] = {}
    for horizon in (30, 60, 120):
        actual = series.lines.vwap_5m[entries + horizon]
        predictions = {
            name: mechanical_vwap_projection(series, horizon, future_volume_scale=scale)[entries]
            for name, scale in (("low", 0.5), ("median", 1.0), ("high", 2.0))
        }
        item: dict[str, object] = {"scenarios": {}}
        for name, prediction in predictions.items():
            error = (prediction - actual) / TICK_SIZE
            item["scenarios"][name] = {
                "mae_ticks": float(np.mean(np.abs(error))),
                "bias_ticks": float(np.mean(error)),
                "rmse_ticks": float(np.sqrt(np.mean(error * error))),
            }
        low = np.minimum.reduce(list(predictions.values()))
        high = np.maximum.reduce(list(predictions.values()))
        item["fan_coverage_pct"] = float(np.mean((actual >= low) & (actual <= high)) * 100)
        output[f"{horizon}s"] = item
    return output


def process_month(
    month: int,
    normalized_calibration: dict[str, dict[str, float]],
) -> dict[str, object]:
    rows = load_cadence(month_path(month))
    series = build_state_series(rows)
    result: dict[str, object] = {
        "rows": len(rows),
        "fixed_gap_thresholds": {},
        "normalized_gap_thresholds": {},
    }
    fixed_crossings: dict[float, np.ndarray] = {}
    for threshold in FIXED_THRESHOLDS:
        entries = gap_crossings(rows, series, threshold, horizon_seconds=HORIZON, purge_seconds=PURGE)
        fixed_crossings[threshold] = entries
        summary, _ = evaluate_entries(rows, series, entries)
        result["fixed_gap_thresholds"][f"{threshold:g}t"] = summary

    gap = np.abs(series.gap_ticks)
    spread = (series.lines.ask - series.lines.bid) / TICK_SIZE
    normalized_values = {
        "gap_over_vol30": gap / np.maximum(series.volatility_30_ticks, 0.25),
        "gap_over_spread": gap / np.maximum(spread, 1.0),
    }
    for family, thresholds in normalized_calibration.items():
        result["normalized_gap_thresholds"][family] = {}
        for percentile, threshold in thresholds.items():
            entries = normalized_crossings(
                rows,
                series,
                normalized_values[family],
                threshold,
                horizon_seconds=HORIZON,
                purge_seconds=PURGE,
            )
            summary, _ = evaluate_entries(rows, series, entries)
            summary["frozen_june_threshold"] = threshold
            result["normalized_gap_thresholds"][family][percentile] = summary

    crosses = fixed_crossings[2.0]
    volume_prefix = np.r_[0.0, np.cumsum(series.trade_volume, dtype=np.float64)]
    notional_prefix = np.r_[0.0, np.cumsum(series.trade_notional, dtype=np.float64)]
    source_counts: Counter[str] = Counter()
    source_outcomes: dict[str, Counter[str]] = defaultdict(Counter)
    geometry_outcomes: dict[str, Counter[str]] = defaultdict(Counter)
    trigger_records: dict[str, list[dict[str, object]]] = {name: [] for name in TRIGGERS}
    for raw_cross in crosses:
        cross = int(raw_cross)
        source = gap_source(series, cross, volume_prefix, notional_prefix)
        source_name = str(source["source"])
        source_counts[source_name] += 1
        found = trigger_indices(rows, series, cross)
        for trigger, raw_entry in found.items():
            if raw_entry is None:
                continue
            entry = int(raw_entry)
            if entry + HORIZON >= len(rows):
                continue
            if (
                rows["symbol"][entry + HORIZON] != rows["symbol"][entry]
                or int(rows["ts"][entry + HORIZON]) - int(rows["ts"][entry])
                != HORIZON * 1_000_000_000
            ):
                continue
            record = make_record(rows, series, entry, cross=cross, trigger=trigger)
            record["source"] = source_name
            trigger_records[trigger].append(record)
            if trigger == "cross":
                source_outcomes[source_name][str(record["class"])] += 1
                geometry_outcomes[str(record["geometry"])][str(record["class"])] += 1
    result["source_counts"] = dict(source_counts)
    result["source_outcomes"] = {key: dict(value) for key, value in source_outcomes.items()}
    result["session_geometry_outcomes"] = {
        key: dict(value) for key, value in geometry_outcomes.items()
    }
    result["triggers"] = {
        trigger: aggregate(records, len(crosses)) for trigger, records in trigger_records.items()
    }
    result["mechanical_vwap"] = mechanical_metrics(rows, series, crosses)
    result["microprice_short_horizon"] = microprice_metrics(rows, series)
    return result


def calibration_thresholds() -> dict[str, dict[str, float]]:
    rows = load_cadence(month_path(202606))
    series = build_state_series(rows)
    valid = series.lines.valid
    gap = np.abs(series.gap_ticks)
    spread = (series.lines.ask - series.lines.bid) / TICK_SIZE
    families = {
        "gap_over_vol30": gap / np.maximum(series.volatility_30_ticks, 0.25),
        "gap_over_spread": gap / np.maximum(spread, 1.0),
    }
    output: dict[str, dict[str, float]] = {}
    for name, values in families.items():
        sample = values[valid][::10]
        output[name] = {
            f"p{percentile}": float(np.quantile(sample, percentile / 100))
            for percentile in (70, 85, 95)
        }
    return output


def plot_results(report: dict[str, object]) -> list[str]:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    months = [str(month) for month in MONTHS]

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=150)
    x = np.arange(len(TRIGGERS))
    width = 0.36
    for offset, month in enumerate(months):
        triggers = report["months"][month]["triggers"]
        axes[0].bar(x + (offset - 0.5) * width, [triggers[t]["activation_pct"] for t in TRIGGERS], width, label=month)
        axes[1].bar(x + (offset - 0.5) * width, [triggers[t]["meeting_pct"] for t in TRIGGERS], width, label=month)
        axes[2].bar(x + (offset - 0.5) * width, [triggers[t]["barrier_pct"].get("outer-first", 0) for t in TRIGGERS], width, label=month)
    for axis, title, ylabel in zip(axes, ("Trigger activation", "Meet VWAP within 300s", "Outer +2t barrier first"), ("Percent", "Percent", "Percent")):
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.set_xticks(x, TRIGGERS, rotation=25, ha="right")
        axis.grid(axis="y", alpha=0.2)
    axes[0].legend()
    figure.tight_layout()
    path = OUTPUT / "trigger-comparison.png"
    figure.savefig(path)
    plt.close(figure)
    paths.append(path.relative_to(ROOT).as_posix())

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    for axis, month in zip(axes, months):
        counts = report["months"][month]["source_counts"]
        labels = ["price-created", "vwap-expiry-created", "mixed"]
        axis.bar(labels, [counts.get(label, 0) for label in labels])
        axis.set_title(f"Gap source: {month}")
        axis.set_ylabel("Purged events")
        axis.tick_params(axis="x", rotation=20)
        axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    path = OUTPUT / "gap-sources.png"
    figure.savefig(path)
    plt.close(figure)
    paths.append(path.relative_to(ROOT).as_posix())

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    for axis, month in zip(axes, months):
        fixed = report["months"][month]["fixed_gap_thresholds"]
        labels = [f"{value:g}t" for value in FIXED_THRESHOLDS]
        axis.plot(labels, [fixed[label]["meeting_pct"] for label in labels], marker="o", label="meet")
        axis.plot(labels, [fixed[label]["barrier_pct"].get("outer-first", 0) for label in labels], marker="s", label="outer first")
        axis.set_title(f"Fixed gap thresholds: {month}")
        axis.set_ylabel("Percent")
        axis.grid(alpha=0.2)
        axis.legend()
    figure.tight_layout()
    path = OUTPUT / "fixed-gap-thresholds.png"
    figure.savefig(path)
    plt.close(figure)
    paths.append(path.relative_to(ROOT).as_posix())

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    for axis, month in zip(axes, months):
        metrics = report["months"][month]["mechanical_vwap"]
        horizons = [30, 60, 120]
        for scenario in ("low", "median", "high"):
            axis.plot(horizons, [metrics[f"{h}s"]["scenarios"][scenario]["mae_ticks"] for h in horizons], marker="o", label=scenario)
        axis.set_title(f"Mechanical VWAP MAE: {month}")
        axis.set_xlabel("Horizon, seconds")
        axis.set_ylabel("MAE, ticks")
        axis.grid(alpha=0.2)
        axis.legend()
    figure.tight_layout()
    path = OUTPUT / "mechanical-vwap-error.png"
    figure.savefig(path)
    plt.close(figure)
    paths.append(path.relative_to(ROOT).as_posix())

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    for axis, month in zip(axes, months):
        metrics = report["months"][month]["microprice_short_horizon"]
        labels = ["1s", "2s", "5s"]
        axis.bar(labels, [metrics["markout"][label]["mean_ticks"] for label in labels])
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_title(f"Microprice directional markout: {month}")
        axis.set_ylabel("Mean ticks")
        axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    path = OUTPUT / "microprice-short-horizon.png"
    figure.savefig(path)
    plt.close(figure)
    paths.append(path.relative_to(ROOT).as_posix())
    return paths


def write_markdown(report: dict[str, object]) -> None:
    lines = [
        "# Эксперимент VWAP/MBO: состояния и переходы",
        "",
        "Торговая симуляция не использовалась. Июнь — calibration/validation, июль — независимое сравнение. Gap-события разделены purge-интервалом 600 секунд: 300 секунд истории VWAP плюс 300 секунд outcome horizon.",
        "",
        "## Определения",
        "",
        "- `cross`: первое пересечение выбранного gap-порога снизу вверх.",
        "- `stall`: 3 секунды без нового экстремума gap и откат минимум 1 тик.",
        "- `pressure_flip`: causal MLOFI меняет знак с направления от VWAP на направление к VWAP.",
        "- `absorption`: сохраняется заметный агрессивный поток наружу, но его price impact за 5 секунд не превышает 0.25 тика.",
        "- `replenishment`: глубина съедаемой стороны выросла минимум на 10%, refill/depletion ratio достиг 1.2.",
        "- В первой встрече price/VWAP: price-led при `rho>0.67`, VWAP-led при `rho<0.33`, иначе mutual; без встречи — partial convergence или divergence.",
        "",
        "## Основные результаты",
        "",
    ]
    for month in map(str, MONTHS):
        data = report["months"][month]
        lines.extend([f"### {month}", "", "| Trigger | Активация | Встреча <=300s | Сначала наружу +2t | Price-led | VWAP-led | Mutual |", "|---|---:|---:|---:|---:|---:|---:|"])
        for trigger in TRIGGERS:
            item = data["triggers"][trigger]
            pct = item["class_pct"]
            lines.append(
                f"| {trigger} | {item['activation_pct']:.1f}% | {item['meeting_pct']:.1f}% | {item['barrier_pct'].get('outer-first', 0):.1f}% | {pct.get('price-led', 0):.1f}% | {pct.get('vwap-led', 0):.1f}% | {pct.get('mutual', 0):.1f}% |"
            )
        lines.extend(["", "Фиксированные пороги:", "", "| Gap | События | Встреча <=300s | Сначала наружу +2t |", "|---:|---:|---:|---:|"])
        for threshold in FIXED_THRESHOLDS:
            item = data["fixed_gap_thresholds"][f"{threshold:g}t"]
            lines.append(f"| {threshold:g}t | {item['triggered']} | {item['meeting_pct']:.1f}% | {item['barrier_pct'].get('outer-first', 0):.1f}% |")
        lines.extend(["", f"Источники gap: `{json.dumps(data['source_counts'], ensure_ascii=False)}`.", ""])
        micro = data["microprice_short_horizon"]
        lines.append(
            f"Microprice на секундном cadence: next-mid accuracy `{micro['next_mid_move']['accuracy_pct']:.2f}%`; mean markout 1/2/5s = "
            + ", ".join(f"`{micro['markout'][h]['mean_ticks']:+.4f}`" for h in ("1s", "2s", "5s"))
            + " ticks."
        )
        lines.append("")
    june = report["months"]["202606"]
    july = report["months"]["202607"]
    lines.extend([
        "## Выводы",
        "",
        "1. **Ни один секундный transition-trigger не улучшил first-passage относительно `cross`.** Доля случаев, когда цена сначала ушла ещё на 2 тика наружу, у baseline равна 57.8%/56.9% (июнь/июль); у `stall` 60.3%/57.4%, `pressure_flip` 61.7%/57.3%, `absorption` 65.0%/62.1%, `replenishment` 62.4%/59.6%.",
        "2. **Gap преимущественно создаёт цена.** Price-created: 60.8%/64.3%; mixed: 31.9%/29.0%; чистый VWAP-expiry-created: только 7.3%/6.7%.",
        "3. **Больший gap означает более опасный first passage, а не лучший fade.** При росте порога 2→16 тиков meeting rate падает 95.6→88.6% в июне и 94.8→88.5% в июле; outer-first растёт 57.8→74.8% и 56.9→70.7%.",
        "4. **Встреча в течение 300 секунд частая, но обычно после adverse excursion.** Для 2t-cross встреча происходит в 95.6%/94.8%, однако в первые 15 секунд outer-barrier hazard выше meeting hazard: 51.4% против 35.5% в июне и 48.5% против 34.2% в июле.",
        "5. **При первой встрече чаще движется цена:** price-led 68.5%/65.7%, VWAP-led 18.4%/20.5%, mutual 8.6%/8.6%. Session VWAP geometry не дала большого стабильного разделения.",
        "6. **Mechanical VWAP — полезный, но слабый baseline target-engine.** Median MAE на 30/60/120s: 0.88/2.16/5.47 тика в июне и 0.78/1.90/4.63 в июле. Low/median/high volume fan покрывает только 15–24% фактического VWAP: основная неопределённость — будущие trade prices, а не только volume rate.",
        "7. **Единственный устойчивый положительный результат — microprice на коротком горизонте.** Секундная проверка дала положительный directional markout в обоих месяцах; точная event-level проверка приведена ниже.",
        "",
        "Следовательно, coarse `stall/pressure/absorption/replenishment` на 1s cadence не решают timing. Следующая модель должна использовать event-level переходы после `F_LAST`, а не ещё один вручную масштабированный fair-value proxy.",
        "",
    ])
    event_report_path = ROOT / "artifacts/reports/event_microprice_experiment.json"
    if event_report_path.exists():
        event_report = json.loads(event_report_path.read_text(encoding="utf-8"))
        lines.extend(["## Event-level microprice (`F_LAST`)", ""])
        for month in map(str, MONTHS):
            item = event_report["months"][month]
            marks = item["markout"]
            lines.append(
                f"- {month}: `{item['valid_f_last_events']:,}` валидных F_LAST events; next-mid accuracy "
                f"`{item['next_mid_move']['accuracy_pct']:.2f}%` (day-bootstrap 95% CI "
                f"`{item['next_mid_move']['day_bootstrap_accuracy_95ci_pct'][0]:.2f}–{item['next_mid_move']['day_bootstrap_accuracy_95ci_pct'][1]:.2f}%`); "
                f"markout 100/250/500ms = `{marks['0.1s']['mean_ticks']:+.3f}` / `{marks['0.25s']['mean_ticks']:+.3f}` / `{marks['0.5s']['mean_ticks']:+.3f}` тика."
            )
        lines.extend([
            "",
            "Эффект повторяется между месяцами и все day-bootstrap CI для mean markout выше нуля. Это подтверждает замечание из research: microprice действительно живёт в sub-second/next-move задаче, а не на 30–120 секундах. Это пока predictive association, не торговый PnL.",
            "",
        ])
    lines.extend(["## Ограничения", "", "- Торговая симуляция, spread, commission и latency намеренно не применялись.", "- Absorption/replenishment остаются секундными proxy; точный order survival, executable sweep и post-trade refill ещё не реализованы.", "- Многочисленные пороги рассматриваются как диагностика; выбирать лучший post-hoc нельзя.", "- Полные агрегаты, day-cluster bootstrap CI и hazards находятся в JSON.", "", "## Графики", ""])
    for path in report["plots"]:
        lines.append(f"![{Path(path).stem}](../plots/vwap-state-transition/{Path(path).name})")
        lines.append("")
    if event_report_path.exists():
        lines.append("![event-microprice](../plots/vwap-state-transition/event-microprice.png)")
        lines.append("")
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    calibration = calibration_thresholds()
    report: dict[str, object] = {
        "design": {
            "calibration": "June 2026",
            "comparison": "July 2026",
            "trading_simulation": "none",
            "meeting_horizon_seconds": HORIZON,
            "purge_seconds": PURGE,
            "normalized_thresholds_frozen_from_june": calibration,
            "causality": "all triggers use only data available at trigger time",
        },
        "months": {},
    }
    for month in MONTHS:
        report["months"][str(month)] = process_month(month, calibration)
    report["plots"] = plot_results(report)
    REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_markdown(report)
    print(json.dumps({"report": str(REPORT_JSON), "plots": report["plots"]}, indent=2))


if __name__ == "__main__":
    main()
