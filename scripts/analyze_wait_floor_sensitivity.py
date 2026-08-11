from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from walk_forward_consensus import load_month, stats


ROOT = Path(__file__).resolve().parents[1]
EARLY = ROOT / "artifacts/models/walk_forward_lstm_seed_sweep_v1/vote8_exact_trades.parquet"
CURRENT = ROOT / "artifacts/models/lstm_seed_sweep_consensus/votes_8_trades.parquet"
OUTPUT = ROOT / "artifacts/models/wait120_vote8_v1"
WAIT_LEVELS = (30, 45, 60, 75, 90, 120, 150)


def split_stats(frame: pl.DataFrame) -> dict:
    return {
        split: stats(
            frame.filter(pl.col("split") == split)["ctrader_net_pnl_usd"].to_numpy()
        )
        for split in frame["split"].unique().sort().to_list()
    }


def summarize(frame: pl.DataFrame) -> dict:
    return {
        **stats(frame["ctrader_net_pnl_usd"].to_numpy()),
        "splits": split_stats(frame),
    }


def bootstrap(frame: pl.DataFrame, seed: int = 120) -> dict:
    values = frame.sort("entry_ts")["ctrader_net_pnl_usd"].to_numpy().astype(float)
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(0, len(values), size=(20_000, len(values)))].sum(axis=1)
    low, median, high = np.quantile(draws, [0.025, 0.5, 0.975])
    return {
        "warning": "Descriptive IID trade bootstrap after wait-floor inspection.",
        "ci95_low_usd": float(low),
        "median_usd": float(median),
        "ci95_high_usd": float(high),
        "fraction_nonpositive": float(np.mean(draws <= 0)),
    }


def trailing_gate(frame: pl.DataFrame, window: int = 20) -> dict:
    ordered = frame.sort("entry_ts")
    values = ordered["ctrader_net_pnl_usd"].to_numpy().astype(float)
    allowed = [
        index >= window and values[index - window : index].sum() > 0
        for index in range(len(values))
    ]
    live = ordered.filter(pl.Series("allowed", allowed))
    return {
        "shadow_candidates": ordered.height,
        "live_trades": live.height,
        **stats(live["ctrader_net_pnl_usd"].to_numpy()),
        "splits": split_stats(live) if live.height else {},
    }


def concentration(frame: pl.DataFrame) -> dict:
    values = frame["ctrader_net_pnl_usd"].to_numpy().astype(float)
    total = float(values.sum())
    winners = np.sort(values[values > 0])[::-1]
    return {
        "largest_winner_usd": float(winners[0]),
        "largest_winner_share_of_total_pct": float(winners[0] / total * 100),
        "pnl_excluding_largest_winner_usd": float(total - winners[0]),
        "pnl_excluding_two_largest_winners_usd": float(total - winners[:2].sum()),
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    early = pl.read_parquet(EARLY).sort("entry_ts")
    current = pl.read_parquet(CURRENT).sort("entry_ts")
    sensitivity = {}
    for wait in WAIT_LEVELS:
        sensitivity[str(wait)] = {
            "early": summarize(early.filter(pl.col("armed_wait_seconds") >= wait)),
            "current": summarize(current.filter(pl.col("armed_wait_seconds") >= wait)),
        }

    early120 = early.filter(pl.col("armed_wait_seconds") >= 120)
    current120 = current.filter(pl.col("armed_wait_seconds") >= 120)
    early120.write_parquet(OUTPUT / "walk_forward_exact_trades.parquet")
    current120.write_parquet(OUTPUT / "current_exact_trades.parquet")

    proxy120 = {}
    for split in early120["split"].unique().sort().to_list():
        month = int(split.removeprefix("test_"))
        data = load_month(month)
        lookup = {
            (int(ts), int(episode)): index
            for index, (ts, episode) in enumerate(zip(data.ts, data.episode))
        }
        rows = early120.filter(pl.col("split") == split)
        indices = np.asarray(
            [
                lookup[(int(row["entry_ts"]), int(row["episode"]))]
                for row in rows.iter_rows(named=True)
            ],
            dtype=np.int64,
        )
        proxy120[split] = stats(data.pnl[indices])

    latency = {}
    keys = current120.select(["entry_ts", "episode"])
    for milliseconds in (1_000, 2_000, 5_000):
        path = (
            ROOT
            / f"artifacts/models/high_confidence_v1/exit_60s_latency_{milliseconds}ms/ctrader_trades.parquet"
        )
        selected = pl.read_parquet(path).join(keys, on=["entry_ts", "episode"], how="inner")
        if selected.height != current120.height:
            raise RuntimeError(f"latency {milliseconds}ms did not cover all wait120 entries")
        latency[str(milliseconds)] = summarize(selected)

    horizon_paths = {
        15: ROOT / "artifacts/models/high_confidence_v1/horizon_sweep/15s/ctrader_trades.parquet",
        30: ROOT / "artifacts/models/high_confidence_v1/horizon_sweep/30s/ctrader_trades.parquet",
        45: ROOT / "artifacts/models/high_confidence_v1/horizon_sweep/45s/ctrader_trades.parquet",
        60: ROOT / "artifacts/models/high_confidence_v1/exit_60s/ctrader_trades.parquet",
        90: ROOT / "artifacts/models/high_confidence_v1/horizon_sweep/90s/ctrader_trades.parquet",
        120: ROOT / "artifacts/models/high_confidence_v1/ctrader_trades.parquet",
    }
    horizons = {}
    for seconds, path in horizon_paths.items():
        selected = pl.read_parquet(path).join(keys, on=["entry_ts", "episode"], how="inner")
        if selected.height != current120.height:
            raise RuntimeError(f"horizon {seconds}s did not cover all wait120 entries")
        horizons[str(seconds)] = summarize(selected)

    loo_rows = []
    splits = early["split"].unique().sort().to_list()
    for held in splits:
        chosen = max(
            WAIT_LEVELS,
            key=lambda wait: float(
                early.filter(
                    (pl.col("split") != held) & (pl.col("armed_wait_seconds") >= wait)
                )["ctrader_net_pnl_usd"].sum()
            ),
        )
        held_frame = early.filter(
            (pl.col("split") == held) & (pl.col("armed_wait_seconds") >= chosen)
        )
        loo_rows.append(
            {
                "held_split": held,
                "chosen_wait_seconds": chosen,
                **stats(held_frame["ctrader_net_pnl_usd"].to_numpy()),
            }
        )

    report = {
        "warning": (
            "Post-hoc sensitivity: seven wait floors were inspected. Wait120 must be "
            "shadow-only until a new untouched month."
        ),
        "sensitivity": sensitivity,
        "wait120": {
            "walk_forward_exact": summarize(early120),
            "current_exact": summarize(current120),
            "current_latency": latency,
            "current_exit_horizons": horizons,
            "walk_forward_120s_m1_proxy": {
                "warning": "M1 proxy, not exact historical BBO.",
                "splits": proxy120,
                "pnl_usd": sum(row["pnl_usd"] for row in proxy120.values()),
                "positive_test_months": sum(
                    row["pnl_usd"] > 0 for row in proxy120.values()
                ),
            },
            "descriptive_bootstrap": bootstrap(early120),
            "continuous_trailing20_gate": trailing_gate(early120),
            "walk_forward_concentration": concentration(early120),
        },
        "leave_one_test_month_out_selection": {
            "folds": loo_rows,
            "pnl_usd": sum(row["pnl_usd"] for row in loo_rows),
            "positive_test_months": sum(row["pnl_usd"] > 0 for row in loo_rows),
            "interpretation": (
                "Wait120 is not a stable leave-one-month-out winner; adaptive selection "
                "still loses the held April fold."
            ),
        },
    }
    (OUTPUT / "metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
