from __future__ import annotations

import gc
import json
import re
from pathlib import Path

import numpy as np
import polars as pl
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

from gc_mbo.binary import load_cadence
from gc_mbo.vwap_entry import PRICE_SCALE, CandidateSet, build_candidates


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "artifacts" / "features"
OUTPUT = ROOT / "artifacts" / "models" / "horizon_entry_xgb_v2_xau_proxy"
CTRADER_M1 = ROOT / "artifacts" / "ctrader" / "xauusd_m1_2025-08-05_2026-08-05.parquet"
HORIZONS = (15, 30, 60, 120)
ALL_IN_COST_USD = 0.30
SEED = 42
JUNE_CUT_NS = np.datetime64("2026-06-16T00:00:00", "ns").astype(np.int64)


def month_from_path(path: Path) -> int:
    match = re.search(r"-(20\d{6})-", path.name)
    if not match:
        raise ValueError(path.name)
    return int(match.group(1)[:6])


def execution_proxy(path: Path) -> np.ndarray:
    rows = load_cadence(path)
    mid = (
        rows["bid_px"].astype(np.float64) + rows["ask_px"].astype(np.float64)
    ) / (2 * PRICE_SCALE)
    minute = rows["ts"].astype(np.int64) // 60_000_000_000
    minute_start = np.r_[
        True,
        (minute[1:] != minute[:-1]) | (rows["symbol"][1:] != rows["symbol"][:-1]),
    ]
    base_index = np.maximum.accumulate(np.where(minute_start, np.arange(len(rows)), 0))
    bars = pl.read_parquet(CTRADER_M1, columns=["minute_utc", "open"]).sort("minute_utc")
    bar_minute = bars["minute_utc"].to_numpy().astype(np.int64)
    bar_open = bars["open"].to_numpy().astype(np.float64)
    positions = np.searchsorted(bar_minute, minute)
    valid = positions < len(bar_minute)
    valid &= bar_minute[np.minimum(positions, len(bar_minute) - 1)] == minute
    xau_open = np.full(len(rows), np.nan)
    xau_open[valid] = bar_open[positions[valid]]
    return xau_open + (mid - mid[base_index])


def horizon_outcome(
    candidates: CandidateSet, price: np.ndarray, horizon_seconds: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    exit_index = np.minimum(
        candidates.raw_index + horizon_seconds, candidates.crossing_index
    )
    entry_price = price[candidates.raw_index]
    exit_price = price[exit_index]
    pnl = candidates.direction * (exit_price - entry_price) - ALL_IN_COST_USD
    return pnl.astype(np.float32), exit_index, exit_price


def episode_sample_indices(episode: np.ndarray, maximum_per_episode: int = 8) -> np.ndarray:
    boundaries = np.r_[0, np.flatnonzero(episode[1:] != episode[:-1]) + 1, len(episode)]
    chunks: list[np.ndarray] = []
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        length = right - left
        if length <= maximum_per_episode:
            chunks.append(np.arange(left, right, dtype=np.int64))
        else:
            chunks.append(
                np.unique(
                    np.rint(np.linspace(left, right - 1, maximum_per_episode)).astype(np.int64)
                )
            )
    return np.concatenate(chunks)


def first_entries(
    candidates: CandidateSet,
    scores: np.ndarray,
    threshold: float,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    eligible = (scores >= threshold) & (candidates.retrace_ticks >= 1.0)
    if mask is not None:
        eligible &= mask
    qualifying = np.flatnonzero(eligible)
    if not len(qualifying):
        return qualifying
    episodes = candidates.episode[qualifying]
    return qualifying[np.r_[True, episodes[1:] != episodes[:-1]]]


def simulation(pnl: np.ndarray, selected: np.ndarray) -> dict:
    selected_pnl = pnl[selected].astype(np.float64)
    bank_path = 1_000.0 + np.cumsum(selected_pnl)
    if len(bank_path):
        peaks = np.maximum.accumulate(np.r_[1_000.0, bank_path])[:-1]
        drawdown = (peaks - bank_path) / peaks
        final_bank = float(bank_path[-1])
        max_drawdown = float(np.maximum(drawdown, 0).max() * 100)
    else:
        final_bank = 1_000.0
        max_drawdown = 0.0
    wins = int(np.sum(selected_pnl > 0))
    positive = float(selected_pnl[selected_pnl > 0].sum())
    negative = float(-selected_pnl[selected_pnl < 0].sum())
    return {
        "final_bank": final_bank,
        "pnl_usd": final_bank - 1_000.0,
        "trades": int(len(selected)),
        "wins": wins,
        "win_rate_pct": 100.0 * wins / len(selected) if len(selected) else 0.0,
        "average_pnl_usd": float(selected_pnl.mean()) if len(selected) else 0.0,
        "profit_factor": positive / negative if negative > 0 else None,
        "max_drawdown_pct": max_drawdown,
    }


def tune_threshold(
    candidates: CandidateSet,
    pnl: np.ndarray,
    scores: np.ndarray,
    mask: np.ndarray,
) -> tuple[float, list[dict]]:
    masked_scores = scores[mask]
    quantiles = np.r_[np.linspace(0.70, 0.99, 40), np.linspace(0.991, 0.9999, 50)]
    thresholds = np.unique(np.quantile(masked_scores, quantiles))
    grid: list[dict] = []
    for threshold in thresholds:
        selected = first_entries(candidates, scores, float(threshold), mask)
        row = simulation(pnl, selected)
        row["threshold"] = float(threshold)
        grid.append(row)
    active = [row for row in grid if row["trades"] >= 30]
    best = max(active, key=lambda row: (row["pnl_usd"], -row["max_drawdown_pct"]))
    return float(best["threshold"]), grid


def metrics(labels: np.ndarray, scores: np.ndarray) -> dict:
    return {
        "samples": int(len(labels)),
        "positive_rate_pct": float(labels.mean() * 100),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    files = sorted(DATA.glob("*.cadence.bin.zst"))
    train_files = [path for path in files if month_from_path(path) <= 202605]
    validation_file = next(path for path in files if month_from_path(path) == 202606)
    test_file = next(path for path in files if month_from_path(path) == 202607)

    train_x: list[np.ndarray] = []
    train_y: dict[int, list[np.ndarray]] = {horizon: [] for horizon in HORIZONS}
    feature_names: tuple[str, ...] | None = None
    train_rows = 0
    for path in train_files:
        month = month_from_path(path)
        print(json.dumps({"stage": "train_features", "month": month}), flush=True)
        candidates = build_candidates(path, month)
        price = execution_proxy(path)
        chosen = episode_sample_indices(candidates.episode)
        month_pnl = {
            horizon: horizon_outcome(candidates, price, horizon)[0]
            for horizon in HORIZONS
        }
        valid = np.ones(len(chosen), dtype=bool)
        for horizon in HORIZONS:
            valid &= np.isfinite(month_pnl[horizon][chosen])
        chosen = chosen[valid]
        train_x.append(candidates.features[chosen])
        for horizon in HORIZONS:
            train_y[horizon].append((month_pnl[horizon][chosen] > 0).astype(np.float32))
        train_rows += len(chosen)
        feature_names = candidates.feature_names
        del candidates, price, chosen, month_pnl
        gc.collect()

    x_train = np.concatenate(train_x)
    y_train = {horizon: np.concatenate(parts) for horizon, parts in train_y.items()}
    del train_x, train_y
    gc.collect()

    print(json.dumps({"stage": "validation_features"}), flush=True)
    validation = build_candidates(validation_file, 202606)
    validation_price = execution_proxy(validation_file)
    validation_pnl = {
        horizon: horizon_outcome(validation, validation_price, horizon)[0]
        for horizon in HORIZONS
    }

    reports: dict[int, dict] = {}
    for horizon in HORIZONS:
        labels = y_train[horizon]
        positives = max(float(labels.sum()), 1.0)
        params = {
            "objective": "binary:logistic",
            "eval_metric": ["logloss", "aucpr"],
            "tree_method": "hist",
            "device": "cuda",
            "max_bin": 256,
            "max_depth": 8,
            "min_child_weight": 20,
            "eta": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.85,
            "lambda": 3.0,
            "alpha": 0.2,
            "scale_pos_weight": float((len(labels) - positives) / positives),
            "seed": SEED + horizon,
        }
        finite = np.isfinite(validation_pnl[horizon])
        calibration_mask = (validation.ts < JUNE_CUT_NS) & finite
        confirmation_mask = (validation.ts >= JUNE_CUT_NS) & finite
        val_labels = (validation_pnl[horizon][calibration_mask] > 0).astype(np.float32)
        dtrain = xgb.QuantileDMatrix(
            x_train,
            label=labels,
            feature_names=list(feature_names),
            max_bin=256,
        )
        dvalidation = xgb.QuantileDMatrix(
            validation.features[calibration_mask],
            label=val_labels,
            feature_names=list(feature_names),
            max_bin=256,
            ref=dtrain,
        )
        print(
            json.dumps({"stage": "train_gpu", "horizon": horizon, "rows": len(labels)}),
            flush=True,
        )
        booster = xgb.train(
            params,
            dtrain,
            num_boost_round=700,
            evals=[(dvalidation, "june_calibration")],
            early_stopping_rounds=50,
            verbose_eval=50,
        )
        booster.save_model(OUTPUT / f"model_{horizon}s.ubj")
        end_iteration = booster.best_iteration + 1
        scores = booster.inplace_predict(
            validation.features, iteration_range=(0, end_iteration)
        )
        threshold, grid = tune_threshold(
            validation, validation_pnl[horizon], scores, calibration_mask
        )
        calibration_selected = first_entries(
            validation, scores, threshold, calibration_mask
        )
        confirmation_selected = first_entries(
            validation, scores, threshold, confirmation_mask
        )
        reports[horizon] = {
            "horizon_seconds": horizon,
            "best_iteration": int(booster.best_iteration),
            "threshold": threshold,
            "calibration_classification": metrics(val_labels, scores[calibration_mask]),
            "confirmation_classification": metrics(
                (validation_pnl[horizon][confirmation_mask] > 0),
                scores[confirmation_mask],
            ),
            "june_calibration": simulation(validation_pnl[horizon], calibration_selected),
            "june_confirmation": simulation(validation_pnl[horizon], confirmation_selected),
            "threshold_grid": grid,
            "top_features": sorted(
                booster.get_score(importance_type="gain").items(),
                key=lambda item: item[1],
                reverse=True,
            )[:15],
        }
        del dtrain, dvalidation, booster, scores, labels, val_labels
        gc.collect()

    viable = [
        report
        for report in reports.values()
        if report["june_calibration"]["pnl_usd"] > 0
        and report["june_confirmation"]["pnl_usd"] > 0
    ]
    pool = viable or list(reports.values())
    selected_report = max(
        pool,
        key=lambda report: (
            report["june_confirmation"]["pnl_usd"],
            report["june_calibration"]["pnl_usd"],
        ),
    )
    selected_horizon = int(selected_report["horizon_seconds"])

    print(json.dumps({"stage": "test_features", "selected_horizon": selected_horizon}), flush=True)
    test = build_candidates(test_file, 202607)
    test_price = execution_proxy(test_file)
    test_pnl, test_exit_index, test_exit_price = horizon_outcome(
        test, test_price, selected_horizon
    )
    booster = xgb.Booster()
    booster.load_model(OUTPUT / f"model_{selected_horizon}s.ubj")
    test_scores = booster.inplace_predict(
        test.features, iteration_range=(0, selected_report["best_iteration"] + 1)
    )
    test_selected = first_entries(
        test,
        test_scores,
        float(selected_report["threshold"]),
        np.isfinite(test_pnl),
    )
    test_result = simulation(test_pnl, test_selected)
    test_finite = np.isfinite(test_pnl)
    test_result["classification"] = metrics(
        test_pnl[test_finite] > 0, test_scores[test_finite]
    )

    selected_rows = {
        "entry_ts": test.ts[test_selected],
        "exit_ts": load_cadence(test_file)["ts"][test_exit_index[test_selected]],
        "direction": test.direction[test_selected],
        "xau_proxy_entry": test_price[test.raw_index[test_selected]],
        "xau_proxy_exit": test_exit_price[test_selected],
        "proxy_pnl_usd": test_pnl[test_selected],
        "model_score": test_scores[test_selected],
        "episode": test.episode[test_selected],
    }
    pl.DataFrame(selected_rows).write_parquet(OUTPUT / "july_selected_trades.parquet")
    report = {
        "model": "XGBoost GPU fixed-horizon entry classifiers",
        "training_months": "2025-10 through 2026-05",
        "june_calibration": "2026-06-01 through 2026-06-15",
        "june_confirmation": "2026-06-16 through 2026-06-30",
        "test": "2026-07",
        "proxy_execution_cost_usd": ALL_IN_COST_USD,
        "label_price": "cTrader M1 open plus Databento intraminute path",
        "train_sample_rows": train_rows,
        "horizons": reports,
        "selected_horizon_seconds": selected_horizon,
        "selection_had_positive_both_june_halves": bool(viable),
        "july_test": test_result,
    }
    (OUTPUT / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
