from __future__ import annotations

import gc
import json
import re
from pathlib import Path

import numpy as np
import polars as pl
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error

from gc_mbo.binary import load_cadence
from gc_mbo.vwap_entry import PRICE_SCALE, CandidateSet, build_candidates


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "artifacts" / "features"
OUTPUT = ROOT / "artifacts" / "models" / "horizon_entry_xgb_v3_regression"
CTRADER_M1 = ROOT / "artifacts" / "ctrader" / "xauusd_m1_2025-08-05_2026-08-05.parquet"
HORIZONS = (15, 30, 60, 120)
ALL_IN_COST_USD = 0.30
TARGET_CLIP_USD = 8.0
SEED = 42
JUNE_CUT_NS = np.datetime64("2026-06-16T00:00:00", "ns").astype(np.int64)


def month_from_path(path: Path) -> int:
    match = re.search(r"-(20\d{6})-", path.name)
    if not match:
        raise ValueError(path.name)
    return int(match.group(1)[:6])


def execution_proxy(path: Path) -> np.ndarray:
    """XAU minute-open bridge plus de-trended intraminute GC residual."""
    rows = load_cadence(path)
    ts = rows["ts"].astype(np.int64)
    symbol = rows["symbol"]
    mid = (rows["bid_px"].astype(np.float64) + rows["ask_px"].astype(np.float64)) / (
        2 * PRICE_SCALE
    )
    minute = ts // 60_000_000_000
    segment_start_mask = np.r_[
        True, (minute[1:] != minute[:-1]) | (symbol[1:] != symbol[:-1])
    ]
    starts = np.flatnonzero(segment_start_mask)
    segment = np.cumsum(segment_start_mask) - 1
    next_starts = np.r_[starts[1:], len(rows) - 1]
    next_index = next_starts[segment]
    base_index = starts[segment]
    contiguous = (symbol[next_index] == symbol) & (minute[next_index] == minute + 1)

    bars = pl.read_parquet(CTRADER_M1, columns=["minute_utc", "open"]).sort(
        "minute_utc"
    )
    bar_minute = bars["minute_utc"].to_numpy().astype(np.int64)
    bar_open = bars["open"].to_numpy().astype(np.float64)

    def map_open(query: np.ndarray) -> np.ndarray:
        pos = np.searchsorted(bar_minute, query)
        clipped = np.minimum(pos, len(bar_minute) - 1)
        valid = (pos < len(bar_minute)) & (bar_minute[clipped] == query)
        result = np.full(len(query), np.nan)
        result[valid] = bar_open[pos[valid]]
        return result

    xau_open = map_open(minute)
    xau_next = map_open(minute + 1)
    fraction = (ts - minute * 60_000_000_000) / 60_000_000_000.0
    valid = contiguous & np.isfinite(xau_open) & np.isfinite(xau_next)

    gc_base = mid[base_index]
    gc_next = mid[next_index]
    gc_trend = gc_base + fraction * (gc_next - gc_base)
    residual = mid - gc_trend
    proxy = xau_open + fraction * (xau_next - xau_open) + residual
    proxy[~valid] = np.nan
    return proxy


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
                    np.rint(np.linspace(left, right - 1, maximum_per_episode)).astype(
                        np.int64
                    )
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
    x = pnl[selected].astype(np.float64)
    path = 1_000.0 + np.cumsum(x)
    if len(path):
        peaks = np.maximum.accumulate(np.r_[1_000.0, path])[:-1]
        drawdown = np.maximum((peaks - path) / peaks, 0)
        final = float(path[-1])
        max_dd = float(drawdown.max() * 100)
    else:
        final, max_dd = 1_000.0, 0.0
    wins = int((x > 0).sum())
    positive = float(x[x > 0].sum())
    negative = float(-x[x < 0].sum())
    return {
        "final_bank": final,
        "pnl_usd": final - 1_000.0,
        "trades": int(len(x)),
        "wins": wins,
        "win_rate_pct": 100.0 * wins / len(x) if len(x) else 0.0,
        "average_pnl_usd": float(x.mean()) if len(x) else 0.0,
        "profit_factor": positive / negative if negative else None,
        "max_drawdown_pct": max_dd,
    }


def tune_threshold(
    candidates: CandidateSet,
    pnl: np.ndarray,
    scores: np.ndarray,
    mask: np.ndarray,
) -> tuple[float, list[dict]]:
    quantiles = np.r_[np.linspace(0.70, 0.99, 45), np.linspace(0.991, 0.9999, 55)]
    thresholds = np.unique(np.quantile(scores[mask], quantiles))
    grid: list[dict] = []
    for threshold in thresholds:
        selected = first_entries(candidates, scores, float(threshold), mask)
        row = simulation(pnl, selected)
        row["threshold"] = float(threshold)
        grid.append(row)
    active = [row for row in grid if row["trades"] >= 30]
    best = max(active, key=lambda row: (row["pnl_usd"], -row["max_drawdown_pct"]))
    return float(best["threshold"]), grid


def regression_metrics(target: np.ndarray, prediction: np.ndarray) -> dict:
    finite = np.isfinite(target) & np.isfinite(prediction)
    y, p = target[finite], prediction[finite]
    return {
        "samples": int(len(y)),
        "mae": float(mean_absolute_error(y, p)),
        "rmse": float(mean_squared_error(y, p) ** 0.5),
        "correlation": float(np.corrcoef(y, p)[0, 1]),
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    files = sorted(DATA.glob("*.cadence.bin.zst"))
    train_files = [p for p in files if month_from_path(p) <= 202605]
    validation_file = next(p for p in files if month_from_path(p) == 202606)
    test_file = next(p for p in files if month_from_path(p) == 202607)

    train_x: list[np.ndarray] = []
    train_y: dict[int, list[np.ndarray]] = {h: [] for h in HORIZONS}
    feature_names: tuple[str, ...] | None = None
    train_rows = 0
    for path in train_files:
        month = month_from_path(path)
        print(json.dumps({"stage": "train_features", "month": month}), flush=True)
        candidates = build_candidates(path, month)
        price = execution_proxy(path)
        chosen = episode_sample_indices(candidates.episode)
        outcomes = {h: horizon_outcome(candidates, price, h)[0] for h in HORIZONS}
        valid = np.ones(len(chosen), dtype=bool)
        for h in HORIZONS:
            valid &= np.isfinite(outcomes[h][chosen])
        chosen = chosen[valid]
        train_x.append(candidates.features[chosen])
        for h in HORIZONS:
            train_y[h].append(np.clip(outcomes[h][chosen], -TARGET_CLIP_USD, TARGET_CLIP_USD))
        train_rows += len(chosen)
        feature_names = candidates.feature_names
        del candidates, price, chosen, outcomes
        gc.collect()

    x_train = np.concatenate(train_x)
    y_train = {h: np.concatenate(parts) for h, parts in train_y.items()}
    del train_x, train_y
    gc.collect()

    print(json.dumps({"stage": "validation_features"}), flush=True)
    validation = build_candidates(validation_file, 202606)
    validation_price = execution_proxy(validation_file)
    validation_pnl = {h: horizon_outcome(validation, validation_price, h)[0] for h in HORIZONS}
    reports: dict[int, dict] = {}

    for h in HORIZONS:
        target = y_train[h]
        finite = np.isfinite(validation_pnl[h])
        cal_mask = (validation.ts < JUNE_CUT_NS) & finite
        conf_mask = (validation.ts >= JUNE_CUT_NS) & finite
        dtrain = xgb.QuantileDMatrix(x_train, label=target, feature_names=list(feature_names), max_bin=256)
        dval = xgb.QuantileDMatrix(
            validation.features[cal_mask],
            label=np.clip(validation_pnl[h][cal_mask], -TARGET_CLIP_USD, TARGET_CLIP_USD),
            feature_names=list(feature_names), max_bin=256, ref=dtrain,
        )
        params = {
            "objective": "reg:pseudohubererror",
            "eval_metric": "mphe",
            "tree_method": "hist",
            "device": "cuda",
            "max_bin": 256,
            "max_depth": 8,
            "min_child_weight": 25,
            "eta": 0.04,
            "subsample": 0.8,
            "colsample_bytree": 0.85,
            "lambda": 5.0,
            "alpha": 0.3,
            "seed": SEED + h,
        }
        print(json.dumps({"stage": "train_gpu_regression", "horizon": h, "rows": len(target)}), flush=True)
        booster = xgb.train(
            params, dtrain, num_boost_round=900, evals=[(dval, "june_calibration")],
            early_stopping_rounds=60, verbose_eval=50,
        )
        booster.save_model(OUTPUT / f"model_{h}s.ubj")
        end = booster.best_iteration + 1
        scores = booster.inplace_predict(validation.features, iteration_range=(0, end))
        threshold, grid = tune_threshold(validation, validation_pnl[h], scores, cal_mask)
        cal_selected = first_entries(validation, scores, threshold, cal_mask)
        conf_selected = first_entries(validation, scores, threshold, conf_mask)
        reports[h] = {
            "horizon_seconds": h,
            "best_iteration": int(booster.best_iteration),
            "threshold": threshold,
            "calibration_regression": regression_metrics(validation_pnl[h][cal_mask], scores[cal_mask]),
            "confirmation_regression": regression_metrics(validation_pnl[h][conf_mask], scores[conf_mask]),
            "june_calibration": simulation(validation_pnl[h], cal_selected),
            "june_confirmation": simulation(validation_pnl[h], conf_selected),
            "threshold_grid": grid,
            "top_features": sorted(booster.get_score(importance_type="gain").items(), key=lambda x: x[1], reverse=True)[:15],
        }
        del target, dtrain, dval, booster, scores
        gc.collect()

    viable = [r for r in reports.values() if r["june_calibration"]["pnl_usd"] > 0 and r["june_confirmation"]["pnl_usd"] > 0]
    pool = viable or list(reports.values())
    selected_report = max(pool, key=lambda r: (r["june_confirmation"]["pnl_usd"], r["june_calibration"]["pnl_usd"]))
    selected_horizon = int(selected_report["horizon_seconds"])

    print(json.dumps({"stage": "test_features", "selected_horizon": selected_horizon}), flush=True)
    test = build_candidates(test_file, 202607)
    test_price = execution_proxy(test_file)
    test_pnl, test_exit_index, test_exit_price = horizon_outcome(test, test_price, selected_horizon)
    booster = xgb.Booster()
    booster.load_model(OUTPUT / f"model_{selected_horizon}s.ubj")
    test_scores = booster.inplace_predict(test.features, iteration_range=(0, selected_report["best_iteration"] + 1))
    selected = first_entries(test, test_scores, float(selected_report["threshold"]), np.isfinite(test_pnl))
    test_result = simulation(test_pnl, selected)
    test_result["regression"] = regression_metrics(test_pnl, test_scores)
    rows = load_cadence(test_file)
    pl.DataFrame({
        "entry_ts": test.ts[selected],
        "exit_ts": rows["ts"][test_exit_index[selected]],
        "direction": test.direction[selected],
        "xau_proxy_entry": test_price[test.raw_index[selected]],
        "xau_proxy_exit": test_exit_price[selected],
        "proxy_pnl_usd": test_pnl[selected],
        "model_score": test_scores[selected],
        "episode": test.episode[selected],
    }).write_parquet(OUTPUT / "july_selected_trades.parquet")
    report = {
        "model": "XGBoost GPU robust expected-PnL regressors",
        "training_months": "2025-10 through 2026-05",
        "june_calibration": "2026-06-01 through 2026-06-15",
        "june_confirmation": "2026-06-16 through 2026-06-30",
        "test": "2026-07",
        "proxy_execution_cost_usd": ALL_IN_COST_USD,
        "label_price": "cTrader M1 open-to-next-open bridge plus de-trended Databento intraminute residual",
        "target_clip_usd": TARGET_CLIP_USD,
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
