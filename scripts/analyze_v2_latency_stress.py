from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import numpy as np
import polars as pl

from walk_forward_consensus import stats


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "artifacts/models/walk_forward_lstm_seed_sweep_v1"
BASE = MODEL / "vote8_exact_trades.parquet"
LATENCIES = {
    "1000ms": MODEL / "vote8_latency_1000ms/ctrader_trades.parquet",
    "5000ms": MODEL / "vote8_latency_5000ms/ctrader_trades.parquet",
}
OUTPUT = ROOT / "artifacts/reports/v2_walk_forward_latency_stress.json"
WINDOW = 20
BOOTSTRAP_ITERATIONS = 20_000


def summarize(frame: pl.DataFrame) -> dict:
    result = stats(frame["ctrader_net_pnl_usd"].to_numpy())
    result["splits"] = {
        split: stats(
            frame.filter(pl.col("split") == split)["ctrader_net_pnl_usd"].to_numpy()
        )
        for split in frame["split"].unique().sort().to_list()
    }
    return result


def causal_gate(frame: pl.DataFrame, window: int = 20) -> dict:
    ordered = frame.sort("entry_ts")
    history: deque[float] = deque(maxlen=window)
    allowed = []
    for pnl in ordered["ctrader_net_pnl_usd"]:
        allowed.append(len(history) == window and sum(history) > 0)
        history.append(float(pnl))
    selected = ordered.filter(pl.Series("allowed", allowed))
    return {
        "shadow_candidates": ordered.height,
        "live_trades": selected.height,
        **summarize(selected),
    }


def gate_pnl(values: np.ndarray, window: int = WINDOW) -> float:
    return float(
        sum(
            values[index]
            for index in range(window, len(values))
            if values[index - window : index].sum() > 0
        )
    )


def moving_block_bootstrap(frame: pl.DataFrame, seed: int) -> dict:
    values = frame.sort("entry_ts")["ctrader_net_pnl_usd"].to_numpy().astype(float)
    rng = np.random.default_rng(seed)
    blocks_needed = (len(values) + WINDOW - 1) // WINDOW
    draws = np.empty(BOOTSTRAP_ITERATIONS, dtype=float)
    for iteration in range(BOOTSTRAP_ITERATIONS):
        starts = rng.integers(0, len(values) - WINDOW + 1, size=blocks_needed)
        path = np.concatenate(
            [values[start : start + WINDOW] for start in starts]
        )[: len(values)]
        draws[iteration] = gate_pnl(path)
    low, median, high = np.quantile(draws, [0.025, 0.5, 0.975])
    return {
        "warning": "Descriptive post-selection moving-block bootstrap.",
        "iterations": BOOTSTRAP_ITERATIONS,
        "block_candidates": WINDOW,
        "ci95_low_usd": float(low),
        "median_usd": float(median),
        "ci95_high_usd": float(high),
        "fraction_nonpositive": float(np.mean(draws <= 0)),
    }


def main() -> None:
    base = pl.read_parquet(BASE).sort("entry_ts")
    latencies = {
        name: pl.read_parquet(path).sort("entry_ts")
        for name, path in LATENCIES.items()
    }
    keys = base.select(["entry_ts", "exit_ts", "direction"]).to_dicts()
    if any(
        keys != frame.select(["entry_ts", "exit_ts", "direction"]).to_dicts()
        for frame in latencies.values()
    ):
        raise RuntimeError("latency artifact does not match the frozen v2 entries")
    report = {
        "policy": "frozen early expanding walk-forward v2 vote8, 0.01 lot, exact cTrader BBO",
        "base_execution": summarize(base),
        "symmetric_latency": {
            name: {
                "raw": summarize(frame),
                "continuous_trailing20_gate_using_delayed_outcomes": causal_gate(frame),
                "moving_block_gate_bootstrap": moving_block_bootstrap(
                    frame, 9_000 + index
                ),
            }
            for index, (name, frame) in enumerate(latencies.items())
        },
        "interpretation": (
            "Selection is frozen; both entry and exit are shifted equally. The gate "
            "is recomputed causally from the delayed outcomes that runtime would observe."
        ),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
