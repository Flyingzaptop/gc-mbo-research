from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import xgboost as xgb

from gc_mbo.vwap_entry import build_candidates
from train_horizon_regressor import first_entries, month_from_path
from train_minute_boundary_regressor import (
    DATA,
    JUNE_CUT_NS,
    OUTPUT,
    augmented_features,
    boundary_mask,
    m1_outcome,
)


def export(month: int, output_name: str) -> None:
    metrics = json.loads((OUTPUT / "metrics.json").read_text(encoding="utf-8"))
    horizon = int(metrics["selected_horizon_seconds"])
    report = metrics["horizons"][str(horizon)]
    path = next(p for p in DATA.glob("*.cadence.bin.zst") if month_from_path(p) == month)
    candidates = build_candidates(path, month)
    features, _ = augmented_features(candidates)
    pnl, exit_ts = m1_outcome(candidates, horizon)
    mask = boundary_mask(candidates) & np.isfinite(pnl) & (candidates.retrace_ticks >= 1.0)
    booster = xgb.Booster()
    booster.load_model(OUTPUT / f"model_{horizon}s.ubj")
    score = booster.inplace_predict(features, iteration_range=(0, int(report["best_iteration"]) + 1))
    selected = first_entries(candidates, score, float(report["threshold"]), mask)
    if month == 202606:
        split = np.where(candidates.ts[selected] < JUNE_CUT_NS, "june_calibration", "june_confirmation")
    else:
        split = np.repeat(str(month), len(selected))
    pl.DataFrame(
        {
            "split": split,
            "entry_ts": candidates.ts[selected],
            "exit_ts": exit_ts[selected],
            "direction": candidates.direction[selected],
            "m1_proxy_pnl_usd": pnl[selected],
            "model_score": score[selected],
            "episode": candidates.episode[selected],
            "retrace_ticks": candidates.retrace_ticks[selected],
            "armed_wait_seconds": candidates.armed_wait_seconds[selected],
        }
    ).write_parquet(OUTPUT / output_name)
    print(json.dumps({"month": month, "trades": len(selected), "output": output_name}))


if __name__ == "__main__":
    export(202606, "june_selected_trades.parquet")
