from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import polars as pl
import xgboost as xgb

from gc_mbo.vwap_entry import build_candidates
from train_horizon_regressor import first_entries, month_from_path, simulation, tune_threshold
from train_minute_boundary_regressor import (
    DATA,
    JUNE_CUT_NS,
    augmented_features,
    boundary_mask,
    m1_outcome,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts" / "models" / "minute_boundary_xgb_v5_ensemble"
HORIZON = 120
TARGET_CLIP_USD = 8.0
MODEL_SPECS = (
    (11, 5, 20),
    (23, 6, 30),
    (37, 7, 40),
    (53, 8, 50),
    (71, 9, 60),
)


def eligible(candidates, pnl: np.ndarray) -> np.ndarray:
    hour = (candidates.ts.astype(np.int64) // 3_600_000_000_000) % 24
    return (
        boundary_mask(candidates)
        & np.isfinite(pnl)
        & (candidates.retrace_ticks >= 1.0)
        & (hour <= 15)
    )


def selected_frame(candidates, pnl, exit_ts, score, selected, split) -> pl.DataFrame:
    if isinstance(split, str):
        split_col = np.repeat(split, len(selected))
    else:
        split_col = split
    return pl.DataFrame(
        {
            "split": split_col,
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


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    files = sorted(DATA.glob("*.cadence.bin.zst"))
    train_files = [p for p in files if month_from_path(p) <= 202605]
    validation_file = next(p for p in files if month_from_path(p) == 202606)
    test_file = next(p for p in files if month_from_path(p) == 202607)
    x_parts, y_parts = [], []
    names = None
    for path in train_files:
        month = month_from_path(path)
        print(json.dumps({"stage": "features", "month": month}), flush=True)
        candidates = build_candidates(path, month)
        x, names = augmented_features(candidates)
        pnl, _ = m1_outcome(candidates, HORIZON)
        mask = boundary_mask(candidates) & np.isfinite(pnl) & (candidates.retrace_ticks >= 1.0)
        x_parts.append(x[mask])
        y_parts.append(np.clip(pnl[mask], -TARGET_CLIP_USD, TARGET_CLIP_USD))
        del candidates, x, pnl, mask
        gc.collect()
    x_train, y_train = np.concatenate(x_parts), np.concatenate(y_parts)
    del x_parts, y_parts

    validation = build_candidates(validation_file, 202606)
    val_x, _ = augmented_features(validation)
    val_pnl, val_exit_ts = m1_outcome(validation, HORIZON)
    val_eligible = eligible(validation, val_pnl)
    cal = val_eligible & (validation.ts < JUNE_CUT_NS)
    conf = val_eligible & (validation.ts >= JUNE_CUT_NS)
    dtrain = xgb.QuantileDMatrix(x_train, label=y_train, feature_names=list(names), max_bin=256)
    dval = xgb.QuantileDMatrix(
        val_x[cal], label=np.clip(val_pnl[cal], -TARGET_CLIP_USD, TARGET_CLIP_USD),
        feature_names=list(names), max_bin=256, ref=dtrain,
    )
    val_predictions = []
    iterations = []
    for index, (seed, depth, child) in enumerate(MODEL_SPECS):
        params = {
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
            "tree_method": "hist",
            "device": "cuda",
            "max_bin": 256,
            "max_depth": depth,
            "min_child_weight": child,
            "eta": 0.03,
            "subsample": 0.78,
            "colsample_bytree": 0.82,
            "lambda": 8.0,
            "alpha": 0.5,
            "seed": seed,
        }
        print(json.dumps({"stage": "train", "model": index, "seed": seed, "depth": depth}), flush=True)
        booster = xgb.train(
            params, dtrain, num_boost_round=1200, evals=[(dval, "cal")],
            early_stopping_rounds=80, verbose_eval=100,
        )
        booster.save_model(OUTPUT / f"model_{index}.ubj")
        iteration = int(booster.best_iteration) + 1
        iterations.append(iteration)
        val_predictions.append(booster.inplace_predict(val_x, iteration_range=(0, iteration)))
    val_score = np.mean(val_predictions, axis=0)
    threshold, grid = tune_threshold(validation, val_pnl, val_score, cal)
    cal_selected = first_entries(validation, val_score, threshold, cal)
    conf_selected = first_entries(validation, val_score, threshold, conf)
    split = np.where(validation.ts[np.r_[cal_selected, conf_selected]] < JUNE_CUT_NS, "june_calibration", "june_confirmation")
    selected_frame(
        validation, val_pnl, val_exit_ts, val_score,
        np.r_[cal_selected, conf_selected], split,
    ).write_parquet(OUTPUT / "june_selected_trades.parquet")

    test = build_candidates(test_file, 202607)
    test_x, _ = augmented_features(test)
    test_pnl, test_exit_ts = m1_outcome(test, HORIZON)
    test_eligible = eligible(test, test_pnl)
    test_predictions = []
    for index, iteration in enumerate(iterations):
        booster = xgb.Booster()
        booster.load_model(OUTPUT / f"model_{index}.ubj")
        test_predictions.append(booster.inplace_predict(test_x, iteration_range=(0, iteration)))
    test_score = np.mean(test_predictions, axis=0)
    test_selected = first_entries(test, test_score, threshold, test_eligible)
    selected_frame(test, test_pnl, test_exit_ts, test_score, test_selected, "july").write_parquet(
        OUTPUT / "july_selected_trades.parquet"
    )
    report = {
        "model": "five-model XGBoost expected-PnL ensemble",
        "horizon_seconds": HORIZON,
        "allowed_utc_hours": "00:00 through 15:59",
        "model_specs": MODEL_SPECS,
        "best_iterations": iterations,
        "threshold": threshold,
        "june_calibration": simulation(val_pnl, cal_selected),
        "june_confirmation": simulation(val_pnl, conf_selected),
        "july_test": simulation(test_pnl, test_selected),
        "threshold_grid": grid,
    }
    (OUTPUT / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "threshold_grid"}, indent=2))


if __name__ == "__main__":
    main()
