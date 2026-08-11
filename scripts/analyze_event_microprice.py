from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gc_mbo.binary import EVENT_DTYPE, MAGIC_EVENT, iter_zstd_records
from gc_mbo.dataset import PRICE_SCALE, TICK_NANO


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "artifacts/features"
REPORT = ROOT / "artifacts/reports/event_microprice_experiment.json"
PLOT = ROOT / "artifacts/plots/vwap-state-transition/event-microprice.png"
MONTHS = (202606, 202607)
F_LAST = np.uint8(128)
SAMPLE_NS = 100_000_000
HORIZONS_NS = (100_000_000, 250_000_000, 500_000_000, 1_000_000_000, 2_000_000_000, 5_000_000_000)


def event_path(month: int) -> Path:
    paths = list(FEATURES.glob(f"*{month}01-*.events.bin.zst"))
    if len(paths) != 1:
        raise RuntimeError(f"expected one event file for {month}, got {paths}")
    return paths[0]


def day_codes(ts: np.ndarray) -> np.ndarray:
    return (ts // np.uint64(86_400_000_000_000)).astype(np.int64)


def bootstrap_days(values: np.ndarray, days: np.ndarray, seed: int) -> list[float]:
    unique, inverse = np.unique(days, return_inverse=True)
    sums = np.bincount(inverse, weights=values, minlength=len(unique)).astype(np.float64)
    counts = np.bincount(inverse, minlength=len(unique)).astype(np.float64)
    rng = np.random.default_rng(seed)
    estimates = np.empty(2000, dtype=np.float64)
    for iteration in range(len(estimates)):
        sample = rng.integers(0, len(unique), len(unique))
        estimates[iteration] = sums[sample].sum() / max(counts[sample].sum(), 1)
    return [float(value) for value in np.quantile(estimates, [0.025, 0.975])]


def collect(path: Path) -> dict[str, np.ndarray | int]:
    sample_ts: list[np.ndarray] = []
    sample_symbol: list[np.ndarray] = []
    sample_mid: list[np.ndarray] = []
    sample_micro: list[np.ndarray] = []
    change_ts: list[np.ndarray] = []
    change_symbol: list[np.ndarray] = []
    change_mid: list[np.ndarray] = []
    previous_mid: float | None = None
    previous_symbol: int | None = None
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
        bid = selected["bid_px"].astype(np.float64)
        ask = selected["ask_px"].astype(np.float64)
        bid_size = selected["bid_size"].astype(np.float64)
        ask_size = selected["ask_size"].astype(np.float64)
        mid = (bid + ask) * 0.5 / PRICE_SCALE
        micro = (bid_size * ask + ask_size * bid) / np.maximum(bid_size + ask_size, 1.0) / PRICE_SCALE

        previous_mid_array = np.r_[mid[0] if previous_mid is None else previous_mid, mid[:-1]]
        previous_symbol_array = np.r_[symbol[0] if previous_symbol is None else previous_symbol, symbol[:-1]]
        changed = (mid != previous_mid_array) | (symbol != previous_symbol_array)
        change_ts.append(ts[changed])
        change_symbol.append(symbol[changed])
        change_mid.append(mid[changed])
        previous_mid = float(mid[-1])
        previous_symbol = int(symbol[-1])

        bucket = ts // SAMPLE_NS
        last_in_bucket = np.r_[(bucket[1:] != bucket[:-1]) | (symbol[1:] != symbol[:-1]), True]
        sample_ts.append(ts[last_in_bucket])
        sample_symbol.append(symbol[last_in_bucket])
        sample_mid.append(mid[last_in_bucket])
        sample_micro.append(micro[last_in_bucket])

    ts = np.concatenate(sample_ts)
    symbol = np.concatenate(sample_symbol)
    mid = np.concatenate(sample_mid)
    micro = np.concatenate(sample_micro)
    bucket = ts // SAMPLE_NS
    last = np.r_[(bucket[1:] != bucket[:-1]) | (symbol[1:] != symbol[:-1]), True]
    return {
        "valid_f_last_events": valid_events,
        "sample_ts": ts[last],
        "sample_symbol": symbol[last],
        "sample_mid": mid[last],
        "sample_micro": micro[last],
        "change_ts": np.concatenate(change_ts),
        "change_symbol": np.concatenate(change_symbol),
        "change_mid": np.concatenate(change_mid),
    }


def analyze(path: Path, seed: int) -> dict[str, object]:
    data = collect(path)
    ts = data["sample_ts"]
    symbol = data["sample_symbol"]
    mid = data["sample_mid"]
    signal = np.sign(data["sample_micro"] - mid)
    decision = np.flatnonzero(signal != 0)
    output: dict[str, object] = {
        "valid_f_last_events": int(data["valid_f_last_events"]),
        "sample_100ms_states": len(ts),
        "nonzero_microprice_samples": len(decision),
        "markout": {},
    }
    for horizon in HORIZONS_NS:
        target = ts[decision] + np.uint64(horizon)
        position = np.searchsorted(ts, target, side="left")
        inside = position < len(ts)
        base = decision[inside]
        future = position[inside]
        allowed_delay = 150_000_000 if horizon < 1_000_000_000 else 200_000_000
        valid = (
            (symbol[future] == symbol[base])
            & (ts[future] >= target[inside])
            & (ts[future] - target[inside] <= allowed_delay)
        )
        base, future = base[valid], future[valid]
        markout = signal[base] * (mid[future] - mid[base]) / (TICK_NANO / PRICE_SCALE)
        label = f"{horizon / 1e9:g}s"
        output["markout"][label] = {
            "samples": len(base),
            "mean_ticks": float(np.mean(markout)),
            "positive_pct": float(np.mean(markout > 0) * 100),
            "day_bootstrap_mean_95ci_ticks": bootstrap_days(markout, day_codes(ts[base]), seed + horizon),
        }

    change_ts = data["change_ts"]
    position = np.searchsorted(change_ts, ts[decision], side="right")
    inside = position < len(change_ts)
    base = decision[inside]
    future = position[inside]
    valid = (
        (data["change_symbol"][future] == symbol[base])
        & (change_ts[future] > ts[base])
        & (change_ts[future] - ts[base] <= 60_000_000_000)
    )
    base, future = base[valid], future[valid]
    move = np.sign(data["change_mid"][future] - mid[base])
    correct = (move == signal[base]).astype(np.float64)
    output["next_mid_move"] = {
        "samples": len(base),
        "accuracy_pct": float(np.mean(correct) * 100),
        "day_bootstrap_accuracy_95ci_pct": [
            100 * value for value in bootstrap_days(correct, day_codes(ts[base]), seed + 99)
        ],
        "mean_wait_ms": float(np.mean((change_ts[future] - ts[base]) / 1e6)),
    }
    return output


def plot(report: dict[str, object]) -> None:
    labels = [f"{value / 1e9:g}s" for value in HORIZONS_NS]
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=155)
    x = np.arange(len(labels))
    width = 0.36
    for offset, month in enumerate(MONTHS):
        metrics = report["months"][str(month)]["markout"]
        axes[0].bar(x + (offset - 0.5) * width, [metrics[label]["mean_ticks"] for label in labels], width, label=str(month))
        axes[1].bar(x + (offset - 0.5) * width, [metrics[label]["positive_pct"] for label in labels], width, label=str(month))
    axes[0].set_title("Event-level microprice directional markout")
    axes[0].set_ylabel("Mean ticks")
    axes[1].set_title("Positive directional markout")
    axes[1].set_ylabel("Percent of all sampled states")
    for axis in axes:
        axis.set_xticks(x, labels)
        axis.grid(axis="y", alpha=0.2)
        axis.legend()
    figure.tight_layout()
    PLOT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(PLOT)
    plt.close(figure)


def main() -> None:
    report: dict[str, object] = {
        "design": {
            "source": "reconstructed Databento GC event stream",
            "state_filter": "F_LAST, book_valid, non-snapshot",
            "sampling": "last complete matching-engine event in each 100ms bucket",
            "horizons_seconds": [value / 1e9 for value in HORIZONS_NS],
            "trading_simulation": "none",
        },
        "months": {},
    }
    for month in MONTHS:
        report["months"][str(month)] = analyze(event_path(month), 20260806 + month)
    plot(report)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(REPORT), "plot": str(PLOT)}, indent=2))


if __name__ == "__main__":
    main()
