from __future__ import annotations

import gc
import json
import os
from pathlib import Path

import numpy as np
import polars as pl
import torch
import xgboost as xgb

from gc_mbo.context_lstm import ContextLSTM
from gc_mbo.vwap_entry import build_candidates
from train_context_lstm import build_month, first as first_lstm, predict
from train_horizon_regressor import first_entries, month_from_path, simulation
from train_minute_boundary_regressor import DATA, JUNE_CUT_NS, augmented_features, boundary_mask, m1_outcome


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "artifacts/models"
WAIT_SECONDS = float(os.environ.get("MINIMUM_ARMED_WAIT_SECONDS", "30"))
OUTPUT = MODELS / os.environ.get(
    "WAIT_FLOOR_POLICY_OUTPUT", f"lstm_vote2_wait{int(WAIT_SECONDS)}_xgb_v1"
)
XGB_THRESHOLD = -0.07151313793438445
LSTM = (
    (MODELS / "minute_boundary_lstm_v1/model.pt", 0.10691650390624963),
    (MODELS / "minute_boundary_lstm_seed43/model.pt", 0.04153788663903052),
    (MODELS / "minute_boundary_lstm_seed44/model.pt", 0.11883143352640085),
)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    lstm_models = []
    for path, threshold in LSTM:
        model = ContextLSTM().to(device)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        model.eval()
        lstm_models.append((model, threshold))
    xgb_model = xgb.Booster()
    xgb_model.load_model(MODELS / "minute_boundary_xgb_v4/model_120s.ubj")
    files = {month_from_path(path): path for path in DATA.glob("*.cadence.bin.zst")}
    outputs = []
    metrics = {}
    for month in (202606, 202607):
        data = build_month(files[month], month)
        vote_frames = []
        for seed, (model, threshold) in enumerate(lstm_models):
            score = predict(model, data, device)
            selected = first_lstm(
                data.episode,
                score,
                threshold,
                (data.wait >= WAIT_SECONDS) & (data.direction == 1),
            )
            vote_frames.append(
                pl.DataFrame(
                    {
                        "entry_ts": data.ts[selected],
                        "exit_ts": data.exit_ts[selected],
                        "direction": data.direction[selected],
                        "seed": np.repeat(seed, len(selected)),
                    }
                )
            )
        votes = (
            pl.concat(vote_frames)
            .group_by(["entry_ts", "exit_ts", "direction"])
            .agg(pl.col("seed").n_unique().alias("lstm_votes"))
            .filter(pl.col("lstm_votes") >= 2)
        )

        candidates = build_candidates(files[month], month)
        features, _ = augmented_features(candidates)
        pnl, exit_ts = m1_outcome(candidates, 120)
        hour = (candidates.ts.astype(np.int64) // 3_600_000_000_000) % 24
        mask = (
            boundary_mask(candidates)
            & np.isfinite(pnl)
            & (candidates.retrace_ticks >= 1.0)
            & (candidates.armed_wait_seconds >= WAIT_SECONDS)
            & (candidates.direction == 1)
            & (hour <= 15)
        )
        score = xgb_model.inplace_predict(features, iteration_range=(0, 15))
        selected = first_entries(candidates, score, XGB_THRESHOLD, mask)
        split = (
            np.where(
                candidates.ts[selected] < JUNE_CUT_NS,
                "june_calibration",
                "june_confirmation",
            )
            if month == 202606
            else np.repeat("july", len(selected))
        )
        xgb_selected = pl.DataFrame(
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
        )
        consensus = xgb_selected.join(
            votes, on=["entry_ts", "exit_ts", "direction"]
        ).sort("entry_ts")
        consensus = consensus.with_columns(
            (pl.col("entry_ts") + 60_000_000_000).alias("exit_ts")
        )
        outputs.append(consensus)
        metrics[str(month)] = {
            "trades": consensus.height,
            "m1_120s_proxy_pnl_usd": float(consensus["m1_proxy_pnl_usd"].sum()),
        }
        del data, vote_frames, votes, candidates, features, pnl, exit_ts, score, selected
        gc.collect()

    result = pl.concat(outputs).sort("entry_ts")
    result.write_parquet(OUTPUT / "selected_trades_60s.parquet")
    report = {
        "policy": "XGBoost plus at least 2 of 3 LSTM first-cross after 30-second armed wait",
        "minimum_armed_wait_seconds": WAIT_SECONDS,
        "selected_trades": result.height,
        "months": metrics,
    }
    (OUTPUT / "selection_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
