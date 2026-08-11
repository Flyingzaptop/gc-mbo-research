from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/reports/candidate_slippage_stress.json"
SOURCES = {
    "v2_current_raw_shadow": ROOT
    / "artifacts/models/lstm_seed_sweep_consensus/votes_8_trades.parquet",
    "v2_walk_forward_raw_shadow": ROOT
    / "artifacts/models/walk_forward_lstm_seed_sweep_v1/vote8_exact_trades.parquet",
    "v3_current_raw_shadow": ROOT
    / "artifacts/models/wait120_vote8_v1/current_exact_trades.parquet",
    "v3_walk_forward_raw_shadow": ROOT
    / "artifacts/models/wait120_vote8_v1/walk_forward_exact_trades.parquet",
}
EXTRA_ROUNDTRIP_COSTS_USD = (0.0, 0.10, 0.25, 0.50, 1.00, 2.00)


def metrics(pnl: np.ndarray) -> dict[str, object]:
    losses = float(-pnl[pnl < 0].sum())
    bank = 1_000.0 + np.cumsum(pnl)
    previous_peaks = np.maximum.accumulate(np.r_[1_000.0, bank])[:-1]
    return {
        "trades": len(pnl),
        "net_pnl_usd": float(pnl.sum()),
        "win_rate_pct": float((pnl > 0).mean() * 100.0),
        "profit_factor": float(pnl[pnl > 0].sum() / losses) if losses else None,
        "max_drawdown_pct": float(
            np.max(np.maximum((previous_peaks - bank) / previous_peaks, 0.0))
            * 100.0
        ),
    }


def continuous_gate(pnl: np.ndarray, window: int = 20) -> np.ndarray:
    return np.asarray(
        [
            index >= window and pnl[index - window : index].sum() > 0
            for index in range(len(pnl))
        ]
    )


def analyze(frame: pl.DataFrame, *, gate: bool = False) -> dict[str, object]:
    pnl = frame.sort("entry_ts")["ctrader_net_pnl_usd"].to_numpy().astype(np.float64)
    selected = continuous_gate(pnl) if gate else np.ones(len(pnl), dtype=bool)
    realized = pnl[selected]
    return {
        "shadow_candidates": len(pnl),
        "evaluated_trades": int(selected.sum()),
        "break_even_extra_roundtrip_cost_usd": float(realized.sum() / len(realized)),
        "stress": {
            f"extra_${cost:.2f}_per_roundtrip": metrics(realized - cost)
            for cost in EXTRA_ROUNDTRIP_COSTS_USD
        },
    }


def main() -> None:
    frames = {
        name: pl.read_parquet(path).sort("entry_ts")
        for name, path in SOURCES.items()
    }
    report = {
        "interpretation": (
            "Extra cost is adverse fill/slippage per complete 0.01-lot roundtrip, "
            "added on top of observed cTrader spread and exact commission."
        ),
        "datasets": {name: analyze(frame) for name, frame in frames.items()},
        "v2_walk_forward_frozen_base_cost_gate_selection": analyze(
            frames["v2_walk_forward_raw_shadow"], gate=True
        ),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
