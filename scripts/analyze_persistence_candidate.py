from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import numpy as np
import polars as pl

from walk_forward_consensus import stats


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "artifacts/models/persistence_wait120_diagnostic"
OUTPUT = MODEL / "metrics.json"


def summarize(frame: pl.DataFrame) -> dict:
    pnl = frame["ctrader_net_pnl_usd"].to_numpy().astype(float)
    result = stats(pnl)
    result["splits"] = {
        split: stats(
            frame.filter(pl.col("split") == split)["ctrader_net_pnl_usd"].to_numpy()
        )
        for split in frame["split"].unique().sort().to_list()
    }
    return result


def trailing_gate(frame: pl.DataFrame, window: int = 20) -> dict:
    ordered = frame.sort("entry_ts")
    values = ordered["ctrader_net_pnl_usd"].to_numpy().astype(float)
    history: deque[float] = deque(maxlen=window)
    allowed = []
    for value in values:
        allowed.append(len(history) == window and sum(history) > 0)
        history.append(float(value))
    selected = ordered.filter(pl.Series("allowed", allowed))
    return {
        "shadow_candidates": ordered.height,
        "live_trades": selected.height,
        **summarize(selected),
    }


def concentration(frame: pl.DataFrame) -> dict:
    ordered = frame.sort("entry_ts").with_columns(
        pl.from_epoch("entry_ts", time_unit="ns").dt.strftime("%Y-%m-%d").alias("day"),
        pl.from_epoch("entry_ts", time_unit="ns").dt.strftime("%G-W%V").alias("week"),
    )
    values = ordered["ctrader_net_pnl_usd"].to_numpy().astype(float)
    total = float(values.sum())
    winners = np.sort(values[values > 0])[::-1]
    day = ordered.group_by("day").agg(pl.col("ctrader_net_pnl_usd").sum()).sort(
        "ctrader_net_pnl_usd", descending=True
    )
    week = ordered.group_by("week").agg(pl.col("ctrader_net_pnl_usd").sum()).sort(
        "ctrader_net_pnl_usd", descending=True
    )
    return {
        "largest_winner_usd": float(winners[0]),
        "largest_winner_share_pct": float(winners[0] / total * 100),
        "pnl_excluding_largest_winner_usd": float(total - winners[0]),
        "pnl_excluding_top_5_winners_usd": float(total - winners[:5].sum()),
        "positive_days": int((day["ctrader_net_pnl_usd"] > 0).sum()),
        "days": day.height,
        "positive_weeks": int((week["ctrader_net_pnl_usd"] > 0).sum()),
        "weeks": week.height,
        "pnl_excluding_best_day_usd": float(total - day[0, "ctrader_net_pnl_usd"]),
        "pnl_excluding_best_week_usd": float(total - week[0, "ctrader_net_pnl_usd"]),
    }


def main() -> None:
    exact = pl.read_parquet(MODEL / "exact/ctrader_trades.parquet").sort("entry_ts")
    latency = pl.read_parquet(MODEL / "latency_5000ms/ctrader_trades.parquet").sort(
        "entry_ts"
    )
    pnl = exact["ctrader_net_pnl_usd"].to_numpy().astype(float)
    proxy = exact["m1_60s_proxy_pnl_usd"].to_numpy().astype(float)
    stresses = {}
    for extra in (0.25, 0.50, 1.00):
        stressed = pnl - extra
        stresses[f"{extra:.2f}"] = stats(stressed)
    report = {
        "status": "post_hoc_diagnostic_not_release_candidate",
        "policy": (
            "Frozen fold XGBoost + all 8 LSTM above threshold at the same causal minute; "
            "long only; wait>=120s; 60s exit; 0.01 lot."
        ),
        "selection_warning": (
            "Persistence and wait floor were inspected on these test months. Exact BBO "
            "confirms historical behavior but does not restore untouched status."
        ),
        "exact": summarize(exact),
        "latency_5000ms": summarize(latency),
        "continuous_trailing20_gate": trailing_gate(exact),
        "concentration": concentration(exact),
        "extra_roundtrip_cost_stress": stresses,
        "break_even_extra_cost_usd_per_trade": float(pnl.sum() / len(pnl)),
        "m1_proxy_vs_exact": {
            "proxy_pnl_usd": float(proxy.sum()),
            "exact_pnl_usd": float(pnl.sum()),
            "correlation": float(np.corrcoef(proxy, pnl)[0, 1]),
            "mean_absolute_error_usd": float(np.mean(np.abs(proxy - pnl))),
        },
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
