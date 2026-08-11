from __future__ import annotations

import gc
import json
import os
from pathlib import Path

import numpy as np
import polars as pl
import xgboost as xgb

from gc_mbo.vwap_entry import CandidateSet, SIDE_RESOLVED_VWAP, build_candidates
from train_horizon_regressor import (
    month_from_path,
    regression_metrics,
    simulation,
    tune_threshold,
    first_entries,
)


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "artifacts" / "features"
OUTPUT = Path(
    os.environ.get(
        "MINUTE_MODEL_OUTPUT",
        ROOT / "artifacts" / "models" / "minute_boundary_xgb_v4",
    )
)
CTRADER_M1 = ROOT / "artifacts" / "ctrader" / "xauusd_m1_2025-08-05_2026-08-05.parquet"
HORIZONS = (60, 120)
ALL_IN_COST_USD = 0.30
TARGET_CLIP_USD = 8.0
JUNE_CUT_NS = np.datetime64("2026-06-16T00:00:00", "ns").astype(np.int64)
EXCLUDED_TRAIN_DAYS = {
    value.strip()
    for value in os.environ.get("EXCLUDE_UTC_DAYS", "").split(",")
    if value.strip()
}
PERMUTE_TRAIN_LABELS = os.environ.get("PERMUTE_TRAIN_LABELS", "0") == "1"
VWAP_FEATURE_SEMANTICS = os.environ.get(
    "VWAP_FEATURE_SEMANTICS", SIDE_RESOLVED_VWAP
)


def augmented_features(candidates: CandidateSet) -> tuple[np.ndarray, tuple[str, ...]]:
    ts = candidates.ts.astype(np.int64)
    hour = (ts // 3_600_000_000_000) % 24
    day = ts // 86_400_000_000_000
    weekday = (day + 3) % 7
    extra = np.column_stack(
        [
            np.sin(2 * np.pi * hour / 24),
            np.cos(2 * np.pi * hour / 24),
            np.sin(2 * np.pi * weekday / 7),
            np.cos(2 * np.pi * weekday / 7),
        ]
    ).astype(np.float32)
    names = candidates.feature_names + (
        "hour_sin",
        "hour_cos",
        "weekday_sin",
        "weekday_cos",
    )
    return np.column_stack([candidates.features, extra]), names


def boundary_mask(candidates: CandidateSet) -> np.ndarray:
    seconds = (candidates.ts.astype(np.int64) // 1_000_000_000) % 60
    return seconds == 0


def m1_outcome(candidates: CandidateSet, horizon_seconds: int) -> tuple[np.ndarray, np.ndarray]:
    bars = pl.read_parquet(CTRADER_M1, columns=["minute_utc", "open"]).sort("minute_utc")
    bar_minute = bars["minute_utc"].to_numpy().astype(np.int64)
    bar_open = bars["open"].to_numpy().astype(np.float64)
    minute = candidates.ts.astype(np.int64) // 60_000_000_000

    def lookup(query: np.ndarray) -> np.ndarray:
        pos = np.searchsorted(bar_minute, query)
        clipped = np.minimum(pos, len(bar_minute) - 1)
        valid = (pos < len(bar_minute)) & (bar_minute[clipped] == query)
        out = np.full(len(query), np.nan)
        out[valid] = bar_open[pos[valid]]
        return out

    entry = lookup(minute)
    exit_minute = minute + horizon_seconds // 60
    exit_price = lookup(exit_minute)
    pnl = candidates.direction * (exit_price - entry) - ALL_IN_COST_USD
    return pnl.astype(np.float32), exit_minute * 60_000_000_000


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    files = sorted(DATA.glob("*.cadence.bin.zst"))
    train_files = [p for p in files if month_from_path(p) <= 202605]
    validation_file = next(p for p in files if month_from_path(p) == 202606)
    test_file = next(p for p in files if month_from_path(p) == 202607)

    train_x: list[np.ndarray] = []
    train_y: dict[int, list[np.ndarray]] = {h: [] for h in HORIZONS}
    names: tuple[str, ...] | None = None
    for path in train_files:
        month = month_from_path(path)
        print(json.dumps({"stage": "train_features", "month": month}), flush=True)
        candidates = build_candidates(
            path, month, feature_semantics=VWAP_FEATURE_SEMANTICS
        )
        features, names = augmented_features(candidates)
        edge = boundary_mask(candidates) & (candidates.retrace_ticks >= 1.0)
        outcomes = {h: m1_outcome(candidates, h)[0] for h in HORIZONS}
        valid = edge.copy()
        for h in HORIZONS:
            valid &= np.isfinite(outcomes[h])
        chosen = np.flatnonzero(valid)
        if EXCLUDED_TRAIN_DAYS:
            candidate_days = (
                candidates.ts[chosen]
                .astype("datetime64[ns]")
                .astype("datetime64[D]")
                .astype(str)
            )
            chosen = chosen[~np.isin(candidate_days, list(EXCLUDED_TRAIN_DAYS))]
        train_x.append(features[chosen])
        for h in HORIZONS:
            train_y[h].append(np.clip(outcomes[h][chosen], -TARGET_CLIP_USD, TARGET_CLIP_USD))
        del candidates, features, outcomes, chosen
        gc.collect()

    x_train = np.concatenate(train_x)
    y_train = {h: np.concatenate(v) for h, v in train_y.items()}
    if PERMUTE_TRAIN_LABELS:
        rng = np.random.default_rng(20260806)
        y_train = {h: rng.permutation(values) for h, values in y_train.items()}
    del train_x, train_y

    validation = build_candidates(
        validation_file, 202606, feature_semantics=VWAP_FEATURE_SEMANTICS
    )
    val_x, _ = augmented_features(validation)
    edge = boundary_mask(validation) & (validation.retrace_ticks >= 1.0)
    val_pnl = {h: m1_outcome(validation, h)[0] for h in HORIZONS}
    reports: dict[int, dict] = {}

    for h in HORIZONS:
        finite = edge & np.isfinite(val_pnl[h])
        cal = finite & (validation.ts < JUNE_CUT_NS)
        conf = finite & (validation.ts >= JUNE_CUT_NS)
        target = y_train[h]
        dtrain = xgb.QuantileDMatrix(x_train, label=target, feature_names=list(names), max_bin=256)
        dval = xgb.QuantileDMatrix(
            val_x[cal], label=np.clip(val_pnl[h][cal], -TARGET_CLIP_USD, TARGET_CLIP_USD),
            feature_names=list(names), max_bin=256, ref=dtrain,
        )
        params = {
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
            "tree_method": "hist",
            "device": "cuda",
            "max_bin": 256,
            "max_depth": 7,
            "min_child_weight": 30,
            "eta": 0.035,
            "subsample": 0.8,
            "colsample_bytree": 0.85,
            "lambda": 8.0,
            "alpha": 0.5,
            "seed": 100 + h,
        }
        print(json.dumps({"stage": "train", "horizon": h, "rows": len(target)}), flush=True)
        booster = xgb.train(
            params, dtrain, num_boost_round=1200, evals=[(dval, "june_calibration")],
            early_stopping_rounds=80, verbose_eval=50,
        )
        booster.save_model(OUTPUT / f"model_{h}s.ubj")
        end = booster.best_iteration + 1
        score = booster.inplace_predict(val_x, iteration_range=(0, end))
        threshold, grid = tune_threshold(validation, val_pnl[h], score, cal)
        cal_selected = first_entries(validation, score, threshold, cal)
        conf_selected = first_entries(validation, score, threshold, conf)
        reports[h] = {
            "horizon_seconds": h,
            "best_iteration": int(booster.best_iteration),
            "threshold": threshold,
            "calibration_regression": regression_metrics(val_pnl[h][cal], score[cal]),
            "confirmation_regression": regression_metrics(val_pnl[h][conf], score[conf]),
            "june_calibration": simulation(val_pnl[h], cal_selected),
            "june_confirmation": simulation(val_pnl[h], conf_selected),
            "threshold_grid": grid,
            "top_features": sorted(booster.get_score(importance_type="gain").items(), key=lambda x: x[1], reverse=True)[:20],
        }
        del dtrain, dval, booster, score
        gc.collect()

    viable = [r for r in reports.values() if r["june_calibration"]["pnl_usd"] > 0 and r["june_confirmation"]["pnl_usd"] > 0]
    pool = viable or list(reports.values())
    selected_report = max(pool, key=lambda r: (r["june_confirmation"]["pnl_usd"], r["june_calibration"]["pnl_usd"]))
    h = int(selected_report["horizon_seconds"])

    booster = xgb.Booster()
    booster.load_model(OUTPUT / f"model_{h}s.ubj")
    val_score = booster.inplace_predict(
        val_x, iteration_range=(0, selected_report["best_iteration"] + 1)
    )
    val_finite = edge & np.isfinite(val_pnl[h])
    val_cal = val_finite & (validation.ts < JUNE_CUT_NS)
    val_conf = val_finite & (validation.ts >= JUNE_CUT_NS)
    val_selected = np.r_[
        first_entries(validation, val_score, selected_report["threshold"], val_cal),
        first_entries(validation, val_score, selected_report["threshold"], val_conf),
    ]
    pl.DataFrame({
        "split": np.where(
            validation.ts[val_selected] < JUNE_CUT_NS,
            "june_calibration",
            "june_confirmation",
        ),
        "entry_ts": validation.ts[val_selected],
        "exit_ts": validation.ts[val_selected] + h * 1_000_000_000,
        "direction": validation.direction[val_selected],
        "m1_proxy_pnl_usd": val_pnl[h][val_selected],
        "model_score": val_score[val_selected],
        "episode": validation.episode[val_selected],
        "retrace_ticks": validation.retrace_ticks[val_selected],
        "armed_wait_seconds": validation.armed_wait_seconds[val_selected],
    }).write_parquet(OUTPUT / "june_selected_trades.parquet")

    test = build_candidates(
        test_file, 202607, feature_semantics=VWAP_FEATURE_SEMANTICS
    )
    test_x, _ = augmented_features(test)
    test_pnl, test_exit_ts = m1_outcome(test, h)
    test_mask = boundary_mask(test) & np.isfinite(test_pnl) & (test.retrace_ticks >= 1.0)
    booster = xgb.Booster()
    booster.load_model(OUTPUT / f"model_{h}s.ubj")
    score = booster.inplace_predict(test_x, iteration_range=(0, selected_report["best_iteration"] + 1))
    selected = first_entries(test, score, float(selected_report["threshold"]), test_mask)
    result = simulation(test_pnl, selected)
    result["regression"] = regression_metrics(test_pnl[test_mask], score[test_mask])
    pl.DataFrame({
        "split": np.repeat("july", len(selected)),
        "entry_ts": test.ts[selected],
        "exit_ts": test_exit_ts[selected],
        "direction": test.direction[selected],
        "m1_proxy_pnl_usd": test_pnl[selected],
        "model_score": score[selected],
        "episode": test.episode[selected],
        "retrace_ticks": test.retrace_ticks[selected],
        "armed_wait_seconds": test.armed_wait_seconds[selected],
    }).write_parquet(OUTPUT / "july_selected_trades.parquet")
    report = {
        "status": "post_hoc_m1_proxy_only_requires_exact_bbo_and_walk_forward",
        "model": "XGBoost GPU minute-boundary expected-PnL regressor",
        "training_months": "2025-10 through 2026-05",
        "excluded_train_days": sorted(EXCLUDED_TRAIN_DAYS),
        "permuted_train_labels_control": PERMUTE_TRAIN_LABELS,
        "feature_semantics": VWAP_FEATURE_SEMANTICS,
        "execution_labels": "cTrader XAUUSD M1 open-to-open less $0.30",
        "horizons": reports,
        "selected_horizon_seconds": h,
        "selection_had_positive_both_june_halves": bool(viable),
        "july_test": result,
    }
    (OUTPUT / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
