from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import polars as pl
import xgboost as xgb

from gc_mbo.vwap_entry import CandidateSet, build_candidates
from train_horizon_regressor import first_entries, month_from_path, regression_metrics, simulation
from train_minute_boundary_regressor import (
    DATA,
    JUNE_CUT_NS,
    TARGET_CLIP_USD,
    augmented_features,
    boundary_mask,
    m1_outcome,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts" / "models" / "minute_boundary_xgb_nested_v1"
HORIZON = 120


def eligible(candidates: CandidateSet, pnl: np.ndarray) -> np.ndarray:
    return boundary_mask(candidates) & (candidates.retrace_ticks >= 1.0) & np.isfinite(pnl)


def limit_positions(
    selected: np.ndarray, candidates: CandidateSet, exit_ts: np.ndarray
) -> np.ndarray:
    keep: list[int] = []
    position_exit = -1
    for index in selected:
        entry = int(candidates.ts[index])
        exit_ = int(exit_ts[index])
        if entry >= position_exit:
            keep.append(int(index))
            position_exit = exit_
    return np.asarray(keep, dtype=np.int64)


def select(
    candidates: CandidateSet,
    score: np.ndarray,
    threshold: float,
    mask: np.ndarray,
    exit_ts: np.ndarray,
) -> np.ndarray:
    return limit_positions(first_entries(candidates, score, threshold, mask), candidates, exit_ts)


def tune_nested_threshold(
    candidates: CandidateSet,
    pnl: np.ndarray,
    score: np.ndarray,
    mask: np.ndarray,
    exit_ts: np.ndarray,
) -> tuple[float, list[dict]]:
    quantiles = np.r_[np.linspace(0.70, 0.99, 45), np.linspace(0.991, 0.9999, 55)]
    grid: list[dict] = []
    for threshold in np.unique(np.quantile(score[mask], quantiles)):
        selected = select(candidates, score, float(threshold), mask, exit_ts)
        row = simulation(pnl, selected)
        row["threshold"] = float(threshold)
        grid.append(row)
    active = [row for row in grid if row["trades"] >= 30]
    best = max(active, key=lambda row: (row["pnl_usd"], -row["max_drawdown_pct"]))
    return float(best["threshold"]), grid


def export(
    path: Path,
    split: np.ndarray,
    candidates: CandidateSet,
    pnl: np.ndarray,
    score: np.ndarray,
    exit_ts: np.ndarray,
    selected: np.ndarray,
) -> None:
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
    ).write_parquet(path)


def parameters() -> dict:
    return {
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
        "seed": 220,
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    files = {month_from_path(path): path for path in sorted(DATA.glob("*.cadence.bin.zst"))}
    train_x: list[np.ndarray] = []
    train_y: list[np.ndarray] = []
    may_x: np.ndarray | None = None
    may_y: np.ndarray | None = None
    names: tuple[str, ...] | None = None
    monthly_rows: dict[str, int] = {}
    for month in sorted(month for month in files if month <= 202605):
        candidates = build_candidates(files[month], month)
        features, names = augmented_features(candidates)
        pnl, _ = m1_outcome(candidates, HORIZON)
        mask = eligible(candidates, pnl)
        x = features[mask]
        y = np.clip(pnl[mask], -TARGET_CLIP_USD, TARGET_CLIP_USD)
        monthly_rows[str(month)] = len(y)
        if month == 202605:
            may_x, may_y = x, y
        else:
            train_x.append(x)
            train_y.append(y)
        del candidates, features, pnl, mask, x, y
        gc.collect()

    if may_x is None or may_y is None or names is None:
        raise RuntimeError("May early-stop split is missing")
    core_x = np.concatenate(train_x)
    core_y = np.concatenate(train_y)
    dcore = xgb.QuantileDMatrix(core_x, label=core_y, feature_names=list(names), max_bin=256)
    dmay = xgb.QuantileDMatrix(
        may_x, label=may_y, feature_names=list(names), max_bin=256, ref=dcore
    )
    early = xgb.train(
        parameters(),
        dcore,
        num_boost_round=1200,
        evals=[(dmay, "may_early_stop")],
        early_stopping_rounds=80,
        verbose_eval=50,
    )
    rounds = int(early.best_iteration) + 1
    may_metrics = regression_metrics(
        may_y, early.inplace_predict(may_x, iteration_range=(0, rounds))
    )
    del dcore, dmay, early
    gc.collect()

    full_x = np.concatenate([core_x, may_x])
    full_y = np.concatenate([core_y, may_y])
    dfull = xgb.QuantileDMatrix(full_x, label=full_y, feature_names=list(names), max_bin=256)
    model = xgb.train(parameters(), dfull, num_boost_round=rounds, verbose_eval=False)
    model.save_model(OUTPUT / "model_120s.ubj")
    del dfull, full_x, full_y, core_x, core_y, may_x, may_y, train_x, train_y
    gc.collect()

    june = build_candidates(files[202606], 202606)
    june_x, _ = augmented_features(june)
    june_pnl, june_exit = m1_outcome(june, HORIZON)
    june_mask = eligible(june, june_pnl)
    june_cal = june_mask & (june.ts < JUNE_CUT_NS)
    june_conf = june_mask & (june.ts >= JUNE_CUT_NS)
    june_score = model.inplace_predict(june_x)
    threshold, threshold_grid = tune_nested_threshold(
        june, june_pnl, june_score, june_cal, june_exit
    )
    cal_selected = select(june, june_score, threshold, june_cal, june_exit)
    conf_selected = select(june, june_score, threshold, june_conf, june_exit)
    june_selected = np.sort(np.concatenate([cal_selected, conf_selected]))
    june_selected = limit_positions(june_selected, june, june_exit)
    split = np.where(
        june.ts[june_selected] < JUNE_CUT_NS, "june_calibration", "june_confirmation"
    )
    export(
        OUTPUT / "june_selected_trades.parquet",
        split,
        june,
        june_pnl,
        june_score,
        june_exit,
        june_selected,
    )

    july = build_candidates(files[202607], 202607)
    july_x, _ = augmented_features(july)
    july_pnl, july_exit = m1_outcome(july, HORIZON)
    july_mask = eligible(july, july_pnl)
    july_score = model.inplace_predict(july_x)
    july_selected = select(july, july_score, threshold, july_mask, july_exit)
    export(
        OUTPUT / "july_selected_trades.parquet",
        np.repeat("july", len(july_selected)),
        july,
        july_pnl,
        july_score,
        july_exit,
        july_selected,
    )

    report = {
        "method": "nested temporal XGBoost control",
        "horizon_seconds": HORIZON,
        "early_stop_train": "2025-10 through 2026-04",
        "early_stop_validation": "2026-05",
        "final_train": "2025-10 through 2026-05",
        "threshold_calibration": "2026-06-01 through 2026-06-15",
        "confirmation": "2026-06-16 through 2026-06-30",
        "test": "2026-07",
        "position_limit": "one position at a time",
        "boost_rounds": rounds,
        "threshold": float(threshold),
        "monthly_rows": monthly_rows,
        "may_regression": may_metrics,
        "june_calibration": simulation(june_pnl, cal_selected),
        "june_confirmation": simulation(june_pnl, conf_selected),
        "july_test": simulation(july_pnl, july_selected),
        "july_regression": regression_metrics(july_pnl[july_mask], july_score[july_mask]),
        "threshold_grid": threshold_grid,
    }
    (OUTPUT / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "threshold_grid"}, indent=2))


if __name__ == "__main__":
    main()
