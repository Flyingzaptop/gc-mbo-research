from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "artifacts/models"
OUTPUT = MODELS / "lstm_seed_sweep_consensus"
SEED_DIRS = {
    42: MODELS / "minute_boundary_lstm_v1",
    43: MODELS / "minute_boundary_lstm_seed43",
    44: MODELS / "minute_boundary_lstm_seed44",
    **{
        seed: MODELS / f"minute_boundary_lstm_seed{seed}"
        for seed in range(45, 50)
    },
}
SCENARIOS = {
    "base": MODELS / "long_only_xgb_v1/exit_60s/ctrader_trades.parquet",
    "latency_1000ms": MODELS
    / "long_only_xgb_v1/exit_60s_latency_1000ms/ctrader_trades.parquet",
    "latency_2000ms": MODELS
    / "long_only_xgb_v1/exit_60s_latency_2000ms/ctrader_trades.parquet",
    "latency_5000ms": MODELS
    / "long_only_xgb_v1/exit_60s_latency_5000ms/ctrader_trades.parquet",
}
KEYS = ["entry_ts", "direction", "episode"]
MINIMUM_ARMED_WAIT_SECONDS = 30.0


def stats(frame: pl.DataFrame) -> dict:
    pnl = frame["ctrader_net_pnl_usd"].to_numpy().astype(np.float64)
    if not len(pnl):
        return {"trades": 0, "net_pnl_usd": 0.0}
    negative = float(-pnl[pnl < 0].sum())
    return {
        "trades": len(pnl),
        "net_pnl_usd": float(pnl.sum()),
        "win_rate_pct": float((pnl > 0).mean() * 100.0),
        "profit_factor": float(pnl[pnl > 0].sum() / negative) if negative else None,
    }


def main() -> None:
    missing = [
        str(path / "model.pt") for path in SEED_DIRS.values() if not (path / "model.pt").is_file()
    ]
    if missing:
        raise FileNotFoundError(f"seed sweep incomplete: {missing}")
    votes = []
    seed_metrics = {}
    for seed, directory in SEED_DIRS.items():
        selected = pl.concat(
            [
                pl.read_parquet(directory / "june_selected_trades.parquet"),
                pl.read_parquet(directory / "july_selected_trades.parquet"),
            ]
        ).select(KEYS).unique()
        votes.append(selected.with_columns(pl.lit(seed).alias("seed")))
        seed_metrics[str(seed)] = json.loads(
            (directory / "metrics.json").read_text(encoding="utf-8")
        )["threshold"]
    vote_counts = (
        pl.concat(votes)
        .group_by(KEYS)
        .agg(pl.col("seed").n_unique().alias("lstm_seed_votes"))
    )
    report = {
        "warning": (
            "Diagnostic post-selection sweep on the already inspected June/July period; "
            "not an untouched test."
        ),
        "seeds": sorted(SEED_DIRS),
        "minimum_armed_wait_seconds": MINIMUM_ARMED_WAIT_SECONDS,
        "thresholds": seed_metrics,
        "minimum_votes": {},
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for minimum_votes in range(1, len(SEED_DIRS) + 1):
        report["minimum_votes"][str(minimum_votes)] = {}
        for scenario, path in SCENARIOS.items():
            frame = (
                pl.read_parquet(path)
                .filter(pl.col("armed_wait_seconds") >= MINIMUM_ARMED_WAIT_SECONDS)
                .join(vote_counts, on=KEYS, how="inner")
                .filter(pl.col("lstm_seed_votes") >= minimum_votes)
                .sort("entry_ts")
            )
            result = {
                "overall": stats(frame),
                "splits": {
                    split: stats(frame.filter(pl.col("split") == split))
                    for split in frame["split"].unique().sort().to_list()
                },
            }
            report["minimum_votes"][str(minimum_votes)][scenario] = result
            if scenario == "base":
                target = OUTPUT / f"votes_{minimum_votes}_trades.parquet"
                frame.write_parquet(target)
    (OUTPUT / "metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
