from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl


ROOT = Path(__file__).resolve().parents[1]
TRADES = (
    ROOT
    / "artifacts/models/walk_forward_lstm_seed_sweep_v1/vote8_exact_trades.parquet"
)
OUTPUT = (
    ROOT
    / "artifacts/models/walk_forward_lstm_seed_sweep_v1/vote8_gate_robustness.json"
)
WINDOW = 20
ITERATIONS = 20_000


def gate_pnl(path: np.ndarray) -> float:
    return float(
        sum(
            path[index]
            for index in range(WINDOW, len(path))
            if path[index - WINDOW : index].sum() > 0
        )
    )


def main() -> None:
    pnl = (
        pl.read_parquet(TRADES)
        .sort("entry_ts")["ctrader_net_pnl_usd"]
        .to_numpy()
    )
    rng = np.random.default_rng(20260806)
    blocks_needed = (len(pnl) + WINDOW - 1) // WINDOW
    block_samples = np.empty(ITERATIONS)
    permutation_samples = np.empty(ITERATIONS)
    for iteration in range(ITERATIONS):
        starts = rng.integers(
            0, len(pnl) - WINDOW + 1, size=blocks_needed
        )
        path = np.concatenate(
            [pnl[start : start + WINDOW] for start in starts]
        )[: len(pnl)]
        block_samples[iteration] = gate_pnl(path)
        permutation_samples[iteration] = gate_pnl(rng.permutation(pnl))
    actual = gate_pnl(pnl)
    report = {
        "warning": "Descriptive post-hoc diagnostics; neither bootstrap nor permutation establishes prospective profitability.",
        "shadow_candidates": len(pnl),
        "actual_continuous_gate_pnl_usd": actual,
        "moving_block_bootstrap": {
            "iterations": ITERATIONS,
            "block_candidates": WINDOW,
            "ci95_low_usd": float(np.quantile(block_samples, 0.025)),
            "median_usd": float(np.median(block_samples)),
            "ci95_high_usd": float(np.quantile(block_samples, 0.975)),
            "fraction_nonpositive": float(np.mean(block_samples <= 0)),
        },
        "temporal_order_permutation": {
            "iterations": ITERATIONS,
            "shuffled_median_usd": float(np.median(permutation_samples)),
            "fraction_shuffled_at_least_actual": float(
                np.mean(permutation_samples >= actual)
            ),
        },
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
