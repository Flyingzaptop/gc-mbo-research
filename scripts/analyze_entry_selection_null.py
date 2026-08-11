from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from walk_forward_consensus import load_month, m1_horizon_pnl


ROOT = Path(__file__).resolve().parents[1]
TRADES = ROOT / "artifacts/models/walk_forward_lstm_seed_sweep_v1/vote8_exact_trades.parquet"
OUTPUT = ROOT / "artifacts/reports/entry_selection_null.json"
DRAW_COUNT = 20_000


def summarize(draws: np.ndarray, actual: float) -> dict:
    low, median, high = np.quantile(draws, [0.025, 0.5, 0.975])
    return {
        "draws": len(draws),
        "mean_pnl_usd": float(draws.mean()),
        "median_pnl_usd": float(median),
        "ci95_low_usd": float(low),
        "ci95_high_usd": float(high),
        "fraction_at_least_actual": float(np.mean(draws >= actual)),
    }


def run_split(frame: pl.DataFrame, seed: int) -> dict:
    split = str(frame["split"][0])
    month = int(split.removeprefix("test_"))
    data = load_month(month)
    pnl = m1_horizon_pnl(data, 60).astype(float)
    eligible = np.flatnonzero(
        (data.direction == 1) & (data.wait >= 30) & np.isfinite(pnl)
    )
    by_episode = {
        int(episode): eligible[data.episode[eligible] == episode]
        for episode in np.unique(data.episode[eligible])
    }
    selected_episodes = frame["episode"].to_numpy().astype(np.int64)
    missing = [int(episode) for episode in selected_episodes if int(episode) not in by_episode]
    if missing:
        raise RuntimeError(f"selected episodes missing from eligible pool: {missing[:5]}")
    actual = float(frame["m1_60s_proxy_pnl_usd"].sum())
    rng = np.random.default_rng(seed)

    timing_draws = np.zeros(DRAW_COUNT, dtype=float)
    for episode in selected_episodes:
        choices = by_episode[int(episode)]
        timing_draws += pnl[choices[rng.integers(0, len(choices), DRAW_COUNT)]]

    episodes = np.asarray(sorted(by_episode), dtype=np.int64)
    opportunity_draws = np.zeros(DRAW_COUNT, dtype=float)
    for draw in range(DRAW_COUNT):
        chosen_episodes = rng.choice(episodes, size=len(selected_episodes), replace=False)
        indices = [
            rng.choice(by_episode[int(episode)]) for episode in chosen_episodes
        ]
        opportunity_draws[draw] = pnl[np.asarray(indices, dtype=np.int64)].sum()

    return {
        "split": split,
        "selected_trades": len(selected_episodes),
        "eligible_episodes": len(episodes),
        "actual_proxy_pnl_usd": actual,
        "same_selected_episodes_random_entry_minute": summarize(timing_draws, actual),
        "random_eligible_episodes_and_entry_minute": summarize(
            opportunity_draws, actual
        ),
    }


def main() -> None:
    trades = pl.read_parquet(TRADES).sort("entry_ts")
    rows = [
        run_split(trades.filter(pl.col("split") == split), 8_000 + index)
        for index, split in enumerate(trades["split"].unique().sort().to_list())
    ]
    report = {
        "warning": (
            "Descriptive post-selection M1 proxy randomization. Vote8 was inspected on "
            "these folds, so tail fractions are diagnostics, not prospective p-values."
        ),
        "interpretation": (
            "The timing null keeps the model-selected VWAP episodes and randomizes only "
            "the eligible entry minute. The opportunity null randomizes both episode and minute."
        ),
        "folds": rows,
        "all_folds_actual_proxy_pnl_usd": sum(row["actual_proxy_pnl_usd"] for row in rows),
        "folds_beating_timing_null_median": sum(
            row["actual_proxy_pnl_usd"]
            > row["same_selected_episodes_random_entry_minute"]["median_pnl_usd"]
            for row in rows
        ),
        "folds_beating_opportunity_null_median": sum(
            row["actual_proxy_pnl_usd"]
            > row["random_eligible_episodes_and_entry_minute"]["median_pnl_usd"]
            for row in rows
        ),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
