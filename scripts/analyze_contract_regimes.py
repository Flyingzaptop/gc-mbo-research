from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/reports/contract_regime_audit.json"
SCHEDULE = ROOT / "artifacts/features/contract_schedule.json"
CONDITIONS = ROOT / "data/databento/MBO1007/condition.json"
SOURCES = {
    "v2_walk_forward": ROOT
    / "artifacts/models/walk_forward_lstm_seed_sweep_v1/vote8_exact_trades.parquet",
    "v2_current": ROOT
    / "artifacts/models/lstm_seed_sweep_consensus/votes_8_trades.parquet",
    "v3_walk_forward": ROOT
    / "artifacts/models/wait120_vote8_v1/walk_forward_exact_trades.parquet",
    "v3_current": ROOT
    / "artifacts/models/wait120_vote8_v1/current_exact_trades.parquet",
}


def stats(frame: pl.DataFrame) -> dict[str, object]:
    pnl = frame["ctrader_net_pnl_usd"].to_numpy().astype(np.float64)
    losses = float(-pnl[pnl < 0].sum())
    return {
        "trades": frame.height,
        "trading_days": frame["date"].n_unique(),
        "net_pnl_usd": float(pnl.sum()),
        "win_rate_pct": float((pnl > 0).mean() * 100.0),
        "profit_factor": float(pnl[pnl > 0].sum() / losses) if losses else None,
    }


def load(path: Path, schedule: dict[str, str]) -> pl.DataFrame:
    frame = pl.read_parquet(path).sort("entry_ts").with_columns(
        pl.from_epoch("entry_ts", time_unit="ns").dt.strftime("%Y-%m-%d").alias("date")
    )
    return frame.with_columns(
        pl.col("date").replace_strict(schedule, default="UNKNOWN").alias("gc_contract")
    )


def group(frame: pl.DataFrame) -> dict[str, object]:
    return {
        (contract[0] if isinstance(contract, tuple) else contract): stats(part)
        for contract, part in frame.partition_by("gc_contract", as_dict=True).items()
    }


def session_blocks(frame: pl.DataFrame) -> dict[str, object]:
    def label(value: object) -> str:
        start = int(value[0] if isinstance(value, tuple) else value)
        return f"{start:02d}:00-{start + 3:02d}:59"

    enriched = frame.with_columns(
        (
            pl.from_epoch("entry_ts", time_unit="ns").dt.hour() // 4 * 4
        ).alias("utc_block_start")
    )
    blocks = {
        label(block): stats(part)
        for block, part in enriched.partition_by(
            "utc_block_start", as_dict=True
        ).items()
    }
    split_blocks = {}
    if "split" in enriched.columns:
        for split in enriched["split"].unique().sort().to_list():
            split_blocks[split] = {
                label(block): stats(part)
                for block, part in enriched.filter(
                    pl.col("split") == split
                ).partition_by("utc_block_start", as_dict=True).items()
            }
    return {"overall": blocks, "by_split": split_blocks}


def continuous_gate(frame: pl.DataFrame, window: int = 20) -> pl.DataFrame:
    pnl = frame["ctrader_net_pnl_usd"].to_numpy().astype(np.float64)
    allowed = np.asarray(
        [
            index >= window and pnl[index - window : index].sum() > 0
            for index in range(len(pnl))
        ]
    )
    return frame.filter(pl.Series("allowed", allowed))


def concentration(frame: pl.DataFrame) -> dict[str, object]:
    frame = frame.with_columns(
        pl.from_epoch("entry_ts", time_unit="ns").dt.strftime("%G-W%V").alias("week")
    )
    pnl = frame["ctrader_net_pnl_usd"].to_numpy().astype(np.float64)
    days = frame.group_by("date").agg(pl.col("ctrader_net_pnl_usd").sum().alias("pnl"))
    weeks = frame.group_by("week").agg(pl.col("ctrader_net_pnl_usd").sum().alias("pnl"))
    ordered = np.sort(pnl)
    return {
        "positive_days": days.filter(pl.col("pnl") > 0).height,
        "total_days": days.height,
        "positive_weeks": weeks.filter(pl.col("pnl") > 0).height,
        "total_weeks": weeks.height,
        "pnl_excluding_best_day_usd": float(pnl.sum() - days["pnl"].max()),
        "pnl_excluding_best_week_usd": float(pnl.sum() - weeks["pnl"].max()),
        "largest_trade_share_of_total": float(ordered[-1] / pnl.sum()),
        "pnl_excluding_five_best_trades_usd": float(pnl.sum() - ordered[-5:].sum()),
    }


def main() -> None:
    schedule_rows = json.loads(SCHEDULE.read_text(encoding="utf-8"))
    schedule = {row["date"]: row["symbol"] for row in schedule_rows}
    condition_rows = json.loads(CONDITIONS.read_text(encoding="utf-8"))
    conditions = {row["date"]: row["condition"] for row in condition_rows}
    frames = {name: load(path, schedule) for name, path in SOURCES.items()}
    report = {
        "warning": (
            "Contract buckets are calendar/regime diagnostics, not a tradable rule; "
            "future profitable contracts cannot be known in advance."
        ),
        "datasets": {name: group(frame) for name, frame in frames.items()},
        "databento_condition_counts": {
            name: {
                condition: sum(
                    conditions.get(date, "missing") == condition
                    for date in frame["date"].to_list()
                )
                for condition in sorted(
                    {conditions.get(date, "missing") for date in frame["date"].to_list()}
                )
            }
            for name, frame in frames.items()
        },
        "v2_walk_forward_continuous_trailing20_gate": group(
            continuous_gate(frames["v2_walk_forward"])
        ),
        "v2_walk_forward_concentration": concentration(frames["v2_walk_forward"]),
        "utc_four_hour_blocks": {
            name: session_blocks(frame) for name, frame in frames.items()
        },
        "utc_block_interpretation": (
            "Descriptive only. The profitable block changes by test month; no static "
            "session filter is promoted from this post-hoc breakdown."
        ),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
