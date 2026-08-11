from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gc_mbo.binary import EVENT_DTYPE, MAGIC_EVENT, iter_zstd_records
from gc_mbo.dataset import PRICE_SCALE, TICK_NANO


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "artifacts/features"
OUTPUT = ROOT / "artifacts/plots/event-microprice-extended"
REPORT_JSON = ROOT / "artifacts/reports/event_microprice_extended.json"
REPORT_MD = ROOT / "artifacts/reports/event_microprice_extended.md"
MONTHS = (202606, 202607)
F_LAST = np.uint8(128)
BASE_SAMPLE_NS = 50_000_000
HORIZONS_NS = (100_000_000, 250_000_000, 500_000_000, 1_000_000_000, 2_000_000_000, 5_000_000_000)
LATENCIES_NS = (0, 10_000_000, 25_000_000, 50_000_000, 100_000_000, 200_000_000)


def event_path(month: int) -> Path:
    paths = list(FEATURES.glob(f"*{month}01-*.events.bin.zst"))
    if len(paths) != 1:
        raise RuntimeError(f"expected one event file for {month}, got {paths}")
    return paths[0]


def append_selected(store: dict[str, list[np.ndarray]], name: str, mask: np.ndarray, **arrays: np.ndarray) -> None:
    for key, values in arrays.items():
        store[f"{name}_{key}"].append(values[mask])


def collect(path: Path) -> dict[str, dict[str, np.ndarray] | int]:
    store: dict[str, list[np.ndarray]] = {
        f"{name}_{key}": []
        for name in ("clock", "bbo", "sign", "midchange")
        for key in ("ts", "symbol", "mid", "micro", "spread")
    }
    previous: dict[str, float | int | None] = {
        "mid": None,
        "symbol": None,
        "bid": None,
        "ask": None,
        "bid_size": None,
        "ask_size": None,
        "signal": None,
    }
    valid_events = 0
    for chunk in iter_zstd_records(path, EVENT_DTYPE, MAGIC_EVENT, rows_per_chunk=2_000_000):
        mask = (
            ((chunk["flags"] & F_LAST) != 0)
            & (chunk["book_valid"] == 1)
            & (chunk["is_snapshot"] == 0)
            & (chunk["bid_px"] > 0)
            & (chunk["ask_px"] > chunk["bid_px"])
        )
        selected = chunk[mask]
        if not len(selected):
            continue
        valid_events += len(selected)
        ts = selected["effective_ts"].astype(np.uint64)
        symbol = selected["symbol"].astype(np.uint64)
        bid_raw = selected["bid_px"].astype(np.float64)
        ask_raw = selected["ask_px"].astype(np.float64)
        bid_size = selected["bid_size"].astype(np.float64)
        ask_size = selected["ask_size"].astype(np.float64)
        mid = (bid_raw + ask_raw) * 0.5 / PRICE_SCALE
        spread = (ask_raw - bid_raw) / PRICE_SCALE
        micro = (bid_size * ask_raw + ask_size * bid_raw) / np.maximum(bid_size + ask_size, 1.0) / PRICE_SCALE
        signal = np.sign(micro - mid)

        bucket = ts // BASE_SAMPLE_NS
        clock = np.r_[(bucket[1:] != bucket[:-1]) | (symbol[1:] != symbol[:-1]), True]
        append_selected(store, "clock", clock, ts=ts, symbol=symbol, mid=mid, micro=micro, spread=spread)

        prev_symbol = np.r_[symbol[0] if previous["symbol"] is None else previous["symbol"], symbol[:-1]]
        prev_mid = np.r_[mid[0] if previous["mid"] is None else previous["mid"], mid[:-1]]
        mid_changed = (mid != prev_mid) | (symbol != prev_symbol)
        append_selected(store, "midchange", mid_changed, ts=ts, symbol=symbol, mid=mid, micro=micro, spread=spread)

        prev_bid = np.r_[bid_raw[0] if previous["bid"] is None else previous["bid"], bid_raw[:-1]]
        prev_ask = np.r_[ask_raw[0] if previous["ask"] is None else previous["ask"], ask_raw[:-1]]
        prev_bid_size = np.r_[bid_size[0] if previous["bid_size"] is None else previous["bid_size"], bid_size[:-1]]
        prev_ask_size = np.r_[ask_size[0] if previous["ask_size"] is None else previous["ask_size"], ask_size[:-1]]
        bbo_changed = (
            (bid_raw != prev_bid)
            | (ask_raw != prev_ask)
            | (bid_size != prev_bid_size)
            | (ask_size != prev_ask_size)
            | (symbol != prev_symbol)
        )
        append_selected(store, "bbo", bbo_changed, ts=ts, symbol=symbol, mid=mid, micro=micro, spread=spread)

        prev_signal = np.r_[signal[0] if previous["signal"] is None else previous["signal"], signal[:-1]]
        sign_changed = (signal != 0) & ((signal != prev_signal) | (symbol != prev_symbol))
        append_selected(store, "sign", sign_changed, ts=ts, symbol=symbol, mid=mid, micro=micro, spread=spread)

        previous.update(
            mid=float(mid[-1]),
            symbol=int(symbol[-1]),
            bid=float(bid_raw[-1]),
            ask=float(ask_raw[-1]),
            bid_size=float(bid_size[-1]),
            ask_size=float(ask_size[-1]),
            signal=float(signal[-1]),
        )

    output: dict[str, dict[str, np.ndarray] | int] = {"valid_f_last_events": valid_events}
    for name in ("clock", "bbo", "sign", "midchange"):
        output[name] = {key: np.concatenate(store[f"{name}_{key}"]) for key in ("ts", "symbol", "mid", "micro", "spread")}
    clock = output["clock"]
    bucket = clock["ts"] // BASE_SAMPLE_NS
    last = np.r_[(bucket[1:] != bucket[:-1]) | (clock["symbol"][1:] != clock["symbol"][:-1]), True]
    output["clock"] = {key: values[last] for key, values in clock.items()}
    return output


def downsample(data: dict[str, np.ndarray], sample_ns: int) -> dict[str, np.ndarray]:
    bucket = data["ts"] // sample_ns
    last = np.r_[(bucket[1:] != bucket[:-1]) | (data["symbol"][1:] != data["symbol"][:-1]), True]
    return {key: values[last] for key, values in data.items()}


def resolve_markout(
    data: dict[str, np.ndarray],
    decision: np.ndarray,
    signal: np.ndarray,
    horizon_ns: int,
    latency_ns: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    target_arrival = data["ts"][decision] + np.uint64(latency_ns)
    arrival = (
        decision.copy()
        if latency_ns == 0
        else np.searchsorted(data["ts"], target_arrival, side="right") - 1
    )
    inside = arrival >= 0
    base, arrival, target_arrival = decision[inside], arrival[inside], target_arrival[inside]
    valid = (
        (data["symbol"][arrival] == data["symbol"][base])
        & (data["ts"][arrival] <= target_arrival)
        & (target_arrival - data["ts"][arrival] <= 1_000_000_000)
    )
    base, arrival, target_arrival = base[valid], arrival[valid], target_arrival[valid]
    target = target_arrival + np.uint64(horizon_ns)
    future = np.searchsorted(data["ts"], target, side="right") - 1
    inside = future >= 0
    base, arrival, future, target = base[inside], arrival[inside], future[inside], target[inside]
    valid = (
        (data["symbol"][future] == data["symbol"][arrival])
        & (data["ts"][future] <= target)
        & (target - data["ts"][future] <= 1_000_000_000)
    )
    base, arrival, future = base[valid], arrival[valid], future[valid]
    markout = signal[base] * (data["mid"][future] - data["mid"][arrival]) / (TICK_NANO / PRICE_SCALE)
    half_spread = data["spread"][arrival] / (2 * TICK_NANO / PRICE_SCALE)
    return base, markout, half_spread


def next_move(
    data: dict[str, np.ndarray],
    changes: dict[str, np.ndarray],
    decision: np.ndarray,
    signal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    position = np.searchsorted(changes["ts"], data["ts"][decision], side="right")
    inside = position < len(changes["ts"])
    base, future = decision[inside], position[inside]
    valid = (
        (changes["symbol"][future] == data["symbol"][base])
        & (changes["ts"][future] - data["ts"][base] <= 60_000_000_000)
    )
    base, future = base[valid], future[valid]
    direction = np.sign(changes["mid"][future] - data["mid"][base])
    return base, direction, (direction == signal[base]).astype(np.float64)


def logistic_fit(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    beta = np.zeros(2, dtype=np.float64)
    for _ in range(30):
        z = np.clip(beta[0] + beta[1] * x, -30, 30)
        probability = 1 / (1 + np.exp(-z))
        weight = np.maximum(probability * (1 - probability), 1e-8)
        gradient = np.array([np.sum(y - probability), np.sum((y - probability) * x)])
        hessian = np.array(
            [
                [np.sum(weight), np.sum(weight * x)],
                [np.sum(weight * x), np.sum(weight * x * x)],
            ]
        )
        step = np.linalg.solve(hessian, gradient)
        beta += step
        if np.max(np.abs(step)) < 1e-9:
            break
    return beta


def probability_metrics(probability: np.ndarray, y: np.ndarray) -> dict[str, object]:
    clipped = np.clip(probability, 1e-9, 1 - 1e-9)
    baseline = float(np.mean(y))
    order = np.argsort(probability)
    calibration = []
    for number, indices in enumerate(np.array_split(order, 10), 1):
        calibration.append(
            {
                "decile": number,
                "samples": len(indices),
                "mean_predicted_up": float(np.mean(probability[indices])),
                "actual_up": float(np.mean(y[indices])),
            }
        )
    return {
        "samples": len(y),
        "majority_class_accuracy_pct": 100 * max(baseline, 1 - baseline),
        "accuracy_pct": 100 * float(np.mean((probability >= 0.5) == y)),
        "brier": float(np.mean((probability - y) ** 2)),
        "baseline_brier": float(np.mean((baseline - y) ** 2)),
        "log_loss": float(-np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped))),
        "baseline_log_loss": float(-np.mean(y * np.log(baseline) + (1 - y) * np.log(1 - baseline))),
        "calibration": calibration,
    }


def analyze_month(
    month: int,
    collected: dict[str, dict[str, np.ndarray] | int],
    beta: np.ndarray | None,
) -> tuple[dict[str, object], np.ndarray]:
    clock50 = collected["clock"]
    changes = collected["midchange"]
    schemes = {
        "clock_50ms": clock50,
        "clock_100ms": downsample(clock50, 100_000_000),
        "clock_250ms": downsample(clock50, 250_000_000),
        "bbo_change": collected["bbo"],
        "microprice_sign_change": collected["sign"],
    }
    output: dict[str, object] = {
        "valid_f_last_events": int(collected["valid_f_last_events"]),
        "sampling_schemes": {},
    }
    for name, data in schemes.items():
        signal = np.sign(data["micro"] - data["mid"])
        decision = np.flatnonzero(signal != 0)
        base, _, correct = next_move(data, changes, decision, signal)
        item: dict[str, object] = {
            "states": len(data["ts"]),
            "nonzero_signal": len(decision),
            "next_mid_samples": len(base),
            "next_mid_accuracy_pct": 100 * float(np.mean(correct)),
            "markout": {},
        }
        for horizon in HORIZONS_NS:
            _, markout, half_spread = resolve_markout(data, decision, signal, horizon)
            item["markout"][f"{horizon / 1e9:g}s"] = {
                "samples": len(markout),
                "mean_ticks": float(np.mean(markout)),
                "positive_pct": 100 * float(np.mean(markout > 0)),
                "naive_taker_value_ticks": float(np.mean(markout - half_spread)),
                "naive_maker_upper_bound_ticks": float(np.mean(markout + half_spread)),
            }
        output["sampling_schemes"][name] = item

    data = schemes["clock_100ms"]
    signal = np.sign(data["micro"] - data["mid"])
    decision = np.flatnonzero(signal != 0)
    base, move, correct = next_move(data, changes, decision, signal)
    half_spread = np.maximum(data["spread"][base] * 0.5, 1e-12)
    x = np.clip((data["micro"][base] - data["mid"][base]) / half_spread, -1, 1)
    y = (move > 0).astype(np.float64)
    if beta is None:
        beta = logistic_fit(x, y)
    probability = 1 / (1 + np.exp(-np.clip(beta[0] + beta[1] * x, -30, 30)))
    output["calibrated_next_move"] = probability_metrics(probability, y)
    output["calibrated_next_move"]["june_logistic_beta"] = beta.tolist()

    markout_maps: dict[str, np.ndarray] = {}
    taker_maps: dict[str, np.ndarray] = {}
    for horizon in (100_000_000, 250_000_000, 500_000_000):
        resolved, markout, spread_cost = resolve_markout(data, base, signal, horizon)
        values = np.full(len(data["ts"]), np.nan)
        taker = np.full(len(data["ts"]), np.nan)
        values[resolved] = markout
        taker[resolved] = markout - spread_cost
        markout_maps[f"{horizon / 1e9:g}s"] = values
        taker_maps[f"{horizon / 1e9:g}s"] = taker
    strength = np.abs(x)
    order = np.argsort(strength)
    deciles = []
    for number, local in enumerate(np.array_split(order, 10), 1):
        indices = base[local]
        record: dict[str, object] = {
            "decile": number,
            "samples": len(indices),
            "coverage_pct": 100 * len(indices) / len(base),
            "strength_min": float(np.min(strength[local])),
            "strength_max": float(np.max(strength[local])),
            "next_mid_accuracy_pct": 100 * float(np.mean(correct[local])),
            "markout": {},
        }
        for label in ("0.1s", "0.25s", "0.5s"):
            valid = np.isfinite(markout_maps[label][indices])
            record["markout"][label] = {
                "samples": int(valid.sum()),
                "mean_ticks": float(np.nanmean(markout_maps[label][indices])),
                "naive_taker_value_ticks": float(np.nanmean(taker_maps[label][indices])),
            }
        deciles.append(record)
    output["strength_deciles"] = deciles

    output["latency"] = {}
    latency_data = schemes["bbo_change"]
    latency_signal = np.sign(latency_data["micro"] - latency_data["mid"])
    latency_decision = np.flatnonzero(latency_signal != 0)
    for latency in LATENCIES_NS:
        item: dict[str, object] = {}
        for horizon in HORIZONS_NS:
            _, markout, spread_cost = resolve_markout(
                latency_data, latency_decision, latency_signal, horizon, latency
            )
            item[f"{horizon / 1e9:g}s"] = {
                "samples": len(markout),
                "mean_ticks": float(np.mean(markout)),
                "naive_taker_value_ticks": float(np.mean(markout - spread_cost)),
            }
        output["latency"][f"{latency / 1e6:g}ms"] = item
    return output, beta


def plot(report: dict[str, object]) -> list[str]:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)
    for axis, month in zip(axes, map(str, MONTHS)):
        deciles = report["months"][month]["strength_deciles"]
        x = [item["decile"] for item in deciles]
        axis.plot(x, [item["next_mid_accuracy_pct"] for item in deciles], marker="o", label="next-mid accuracy")
        axis.set_title(f"Microprice strength deciles: {month}")
        axis.set_xlabel("Strength decile")
        axis.set_ylabel("Accuracy, %")
        axis.grid(alpha=0.2)
    figure.tight_layout()
    path = OUTPUT / "strength-deciles.png"
    figure.savefig(path)
    plt.close(figure)
    paths.append(path.relative_to(ROOT).as_posix())

    figure, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)
    for axis, month in zip(axes, map(str, MONTHS)):
        latency = report["months"][month]["latency"]
        labels = list(latency)
        for horizon in ("0.1s", "0.25s", "0.5s"):
            axis.plot(labels, [latency[label][horizon]["mean_ticks"] for label in labels], marker="o", label=horizon)
        axis.set_title(f"Latency stress: {month}")
        axis.set_xlabel("Decision latency")
        axis.set_ylabel("Directional markout, ticks")
        axis.grid(alpha=0.2)
        axis.legend()
    figure.tight_layout()
    path = OUTPUT / "latency-stress.png"
    figure.savefig(path)
    plt.close(figure)
    paths.append(path.relative_to(ROOT).as_posix())

    figure, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)
    for axis, month in zip(axes, map(str, MONTHS)):
        calibration = report["months"][month]["calibrated_next_move"]["calibration"]
        axis.plot([item["mean_predicted_up"] for item in calibration], [item["actual_up"] for item in calibration], marker="o")
        axis.plot([0.35, 0.65], [0.35, 0.65], color="black", linewidth=0.8)
        axis.set_title(f"June-calibrated probability: {month}")
        axis.set_xlabel("Predicted P(up)")
        axis.set_ylabel("Actual P(up)")
        axis.grid(alpha=0.2)
    figure.tight_layout()
    path = OUTPUT / "calibration.png"
    figure.savefig(path)
    plt.close(figure)
    paths.append(path.relative_to(ROOT).as_posix())
    return paths


def write_markdown(report: dict[str, object]) -> None:
    lines = [
        "# Extended event-level microprice experiment",
        "",
        "Состояние книги считывается только после `F_LAST`; snapshots и invalid book исключены. Logistic calibration обучена только на июне и без переобучения применена к июлю.",
        "",
    ]
    for month in map(str, MONTHS):
        data = report["months"][month]
        cal = data["calibrated_next_move"]
        lines.extend([
            f"## {month}",
            "",
            f"F_LAST events: `{data['valid_f_last_events']:,}`. Calibrated accuracy `{cal['accuracy_pct']:.3f}%` против majority `{cal['majority_class_accuracy_pct']:.3f}%`; Brier `{cal['brier']:.6f}` против baseline `{cal['baseline_brier']:.6f}`; log loss `{cal['log_loss']:.6f}` против `{cal['baseline_log_loss']:.6f}`.",
            "",
            "| Strength decile | Next-mid accuracy | 100ms markout | 250ms markout | 500ms markout | Naive taker 250ms |",
            "|---:|---:|---:|---:|---:|---:|",
        ])
        for item in data["strength_deciles"]:
            lines.append(
                f"| {item['decile']} | {item['next_mid_accuracy_pct']:.2f}% | {item['markout']['0.1s']['mean_ticks']:+.3f}t | {item['markout']['0.25s']['mean_ticks']:+.3f}t | {item['markout']['0.5s']['mean_ticks']:+.3f}t | {item['markout']['0.25s']['naive_taker_value_ticks']:+.3f}t |"
            )
        lines.extend(["", "Sampling schemes:", "", "| Scheme | States | Next-mid accuracy | 100ms markout | 500ms markout |", "|---|---:|---:|---:|---:|"])
        for name, item in data["sampling_schemes"].items():
            lines.append(f"| {name} | {item['states']:,} | {item['next_mid_accuracy_pct']:.2f}% | {item['markout']['0.1s']['mean_ticks']:+.3f}t | {item['markout']['0.5s']['mean_ticks']:+.3f}t |")
        lines.append("")
    lines.extend(["## Ограничения", "", "`Naive taker value` вычитает только наблюдаемый half-spread входа; комиссия, выход, fill probability, queue position и GC→XAUUSD latency/basis не включены. `Maker upper bound` не является реализуемым PnL без модели исполнения.", "", "## Графики", ""])
    for path in report["plots"]:
        lines.extend([f"![{Path(path).stem}](../plots/event-microprice-extended/{Path(path).name})", ""])
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    report: dict[str, object] = {
        "design": {
            "validation_calibration": 202606,
            "comparison": 202607,
            "state": "F_LAST valid non-snapshot reconstructed BBO",
            "clock_sampling_ms": [50, 100, 250],
            "latency_ms": [value / 1e6 for value in LATENCIES_NS],
            "trading_simulation": "none; naive one-way spread-adjusted value only",
        },
        "months": {},
    }
    beta: np.ndarray | None = None
    for month in MONTHS:
        collected = collect(event_path(month))
        report["months"][str(month)], beta = analyze_month(month, collected, beta)
        del collected
    report["plots"] = plot(report)
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_markdown(report)
    print(json.dumps({"report": str(REPORT_JSON), "plots": report["plots"]}, indent=2))


if __name__ == "__main__":
    main()
