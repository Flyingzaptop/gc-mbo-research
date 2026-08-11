from __future__ import annotations

import gc
import json
import re
from pathlib import Path

import numpy as np
import polars as pl
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

from gc_mbo.vwap_entry import CandidateSet, build_candidates, select_first_entries, simulate


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "artifacts" / "features"
OUTPUT = ROOT / "artifacts" / "models" / "vwap_entry_xgb_v4_ctrader_timing"
SEED = 42


def month_from_path(path: Path) -> int:
    match = re.search(r"-(20\d{6})-", path.name)
    if not match:
        raise ValueError(path.name)
    return int(match.group(1)[:6])


def sampled_training_rows(
    candidates: CandidateSet, rng: np.random.Generator, negative_ratio: int = 8
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    labels = candidates.timing_label
    positive = np.flatnonzero(labels)
    negative = np.flatnonzero(~labels)
    negative_count = min(len(negative), max(len(positive) * negative_ratio, 50_000))
    chosen_negative = rng.choice(negative, size=negative_count, replace=False)
    chosen = np.sort(np.r_[positive, chosen_negative])
    return (
        candidates.features[chosen],
        labels[chosen].astype(np.float32),
        candidates.sample_weight[chosen],
    )


def classification_metrics(candidates: CandidateSet, scores: np.ndarray) -> dict:
    labels = candidates.timing_label
    return {
        "samples": len(candidates),
        "positive_rate_pct": float(labels.mean() * 100),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
    }


def ledger_frame(ledger: list[dict], scores: np.ndarray | None = None) -> pl.DataFrame:
    if not ledger:
        return pl.DataFrame(
            schema={
                "ts": pl.Int64,
                "episode": pl.Int64,
                "direction": pl.Int64,
                "entry_mid": pl.Float64,
                "exit_mid": pl.Float64,
                "entry_bid": pl.Float64,
                "entry_ask": pl.Float64,
                "exit_bid": pl.Float64,
                "exit_ask": pl.Float64,
                "entry_px": pl.Float64,
                "exit_px": pl.Float64,
                "gross_ticks": pl.Float64,
                "net_ticks": pl.Float64,
                "regret_ticks": pl.Float64,
                "retrace_ticks": pl.Float64,
                "armed_wait_seconds": pl.Float64,
                "position_lots": pl.Float64,
                "quantity_oz": pl.Float64,
                "round_trip_commission_usd": pl.Float64,
                "notional": pl.Float64,
                "pnl": pl.Float64,
                "bank": pl.Float64,
                "peak_bank": pl.Float64,
            }
        ).with_columns(
            pl.from_epoch("ts", time_unit="ns").dt.replace_time_zone("UTC").alias("time_utc")
        )
    frame = pl.DataFrame(ledger).with_columns(
        pl.from_epoch("ts", time_unit="ns").dt.replace_time_zone("UTC").alias("time_utc")
    )
    return frame


def tune_threshold(candidates: CandidateSet, scores: np.ndarray) -> tuple[float, dict]:
    quantiles = np.r_[np.linspace(0.80, 0.99, 40), np.linspace(0.991, 0.9999, 50)]
    # 1.000001 is an explicit, portable "skip every event" policy.
    thresholds = np.unique(np.r_[1.000001, np.quantile(scores, quantiles)])
    results = []
    for threshold in thresholds:
        selected = select_first_entries(candidates, scores, float(threshold))
        simulation, _ = simulate(candidates, selected)
        simulation["threshold"] = float(threshold)
        simulation["eligible_trades"] = int(len(selected))
        results.append(simulation)
    best = max(results, key=lambda row: (row["final_bank"], -row["max_drawdown_pct"]))
    active = [row for row in results if row["trades"] >= 30]
    best_active = max(
        active or [row for row in results if row["trades"] > 0],
        key=lambda row: (row["final_bank"], -row["max_drawdown_pct"]),
    )
    return float(best["threshold"]), {
        "best": best,
        "best_active_min_30_trades": best_active,
        "grid": results,
    }


def main() -> None:
    rng = np.random.default_rng(SEED)
    files = sorted(DATA.glob("*.cadence.bin.zst"))
    train_files = [path for path in files if month_from_path(path) <= 202605]
    validation_file = next(path for path in files if month_from_path(path) == 202606)
    test_file = next(path for path in files if month_from_path(path) == 202607)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name in ("validation_trades.parquet", "test_trades.parquet", "combined_trades.parquet"):
        stale = OUTPUT / name
        if stale.exists():
            stale.unlink()

    train_x, train_y, train_w = [], [], []
    split_summary = {"train": {"months": [], "candidates": 0, "positives": 0}}
    feature_names = None
    for path in train_files:
        month = month_from_path(path)
        print(json.dumps({"stage": "build_train", "month": month}), flush=True)
        candidates = build_candidates(path, month)
        x, y, w = sampled_training_rows(candidates, rng)
        train_x.append(x)
        train_y.append(y)
        train_w.append(w)
        feature_names = candidates.feature_names
        split_summary["train"]["months"].append(month)
        split_summary["train"]["candidates"] += len(candidates)
        split_summary["train"]["positives"] += int(np.sum(candidates.timing_label))
        del candidates, x, y, w
        gc.collect()

    print(json.dumps({"stage": "build_validation"}), flush=True)
    validation = build_candidates(validation_file, 202606)
    val_x, val_y, val_w = sampled_training_rows(validation, rng, negative_ratio=8)
    x_train = np.concatenate(train_x)
    y_train = np.concatenate(train_y)
    w_train = np.concatenate(train_w)
    del train_x, train_y, train_w
    gc.collect()
    positive_count = max(float(y_train.sum()), 1.0)
    scale_pos_weight = float((len(y_train) - positive_count) / positive_count)
    dtrain = xgb.QuantileDMatrix(
        x_train,
        label=y_train,
        weight=w_train,
        feature_names=list(feature_names),
        max_bin=256,
    )
    dvalidation = xgb.QuantileDMatrix(
        val_x,
        label=val_y,
        weight=val_w,
        feature_names=list(feature_names),
        max_bin=256,
        ref=dtrain,
    )
    params = {
        "objective": "binary:logistic",
        "eval_metric": ["logloss", "aucpr"],
        "tree_method": "hist",
        "device": "cuda",
        "max_bin": 256,
        "max_depth": 8,
        "min_child_weight": 20,
        "eta": 0.05,
        "subsample": 0.80,
        "colsample_bytree": 0.85,
        "lambda": 2.0,
        "alpha": 0.1,
        "scale_pos_weight": scale_pos_weight,
        "seed": SEED,
    }
    evaluations: dict = {}
    print(json.dumps({"stage": "train_gpu", "rows": len(y_train)}), flush=True)
    booster = xgb.train(
        params,
        dtrain,
        num_boost_round=1_000,
        evals=[(dtrain, "train"), (dvalidation, "validation")],
        evals_result=evaluations,
        early_stopping_rounds=60,
        verbose_eval=25,
    )
    booster.save_model(OUTPUT / "model.ubj")
    del dtrain, dvalidation, x_train, y_train, w_train, val_x, val_y, val_w
    gc.collect()

    end_iteration = booster.best_iteration + 1
    validation_scores = booster.inplace_predict(
        validation.features, iteration_range=(0, end_iteration)
    )
    threshold, threshold_search = tune_threshold(validation, validation_scores)
    validation_selected = select_first_entries(validation, validation_scores, threshold)
    validation_sim, validation_ledger = simulate(validation, validation_selected)
    validation_metrics = classification_metrics(validation, validation_scores)
    ledger_frame(validation_ledger).write_parquet(OUTPUT / "validation_trades.parquet")

    print(json.dumps({"stage": "build_test"}), flush=True)
    test = build_candidates(test_file, 202607)
    test_scores = booster.inplace_predict(test.features, iteration_range=(0, end_iteration))
    test_selected = select_first_entries(test, test_scores, threshold)
    test_sim, test_ledger = simulate(test, test_selected)
    test_metrics = classification_metrics(test, test_scores)
    ledger_frame(test_ledger).write_parquet(OUTPUT / "test_trades.parquet")

    forced_threshold = float(threshold_search["best_active_min_30_trades"]["threshold"])
    forced_validation_selected = select_first_entries(validation, validation_scores, forced_threshold)
    forced_validation_sim, _ = simulate(validation, forced_validation_selected)
    forced_test_selected = select_first_entries(test, test_scores, forced_threshold)
    forced_test_sim, _ = simulate(test, forced_test_selected)

    combined_selected_rows = []
    for split, ledger in (("validation", validation_ledger), ("test", test_ledger)):
        for row in ledger:
            combined_selected_rows.append({"split": split, **row})
    # Re-run the two untouched periods as one continuous account.
    combined_val, combined_val_ledger = simulate(validation, validation_selected)
    if combined_val["died"]:
        combined = combined_val
        combined_ledger = [{"split": "validation", **row} for row in combined_val_ledger]
    else:
        combined_test, combined_test_ledger = simulate(
            test,
            test_selected,
            initial_bank=combined_val["final_bank"],
            initial_peak=combined_val["peak_bank"],
        )
        combined_ledger = (
            [{"split": "validation", **row} for row in combined_val_ledger]
            + [{"split": "test", **row} for row in combined_test_ledger]
        )
        combined = {
            "initial_bank": 1_000.0,
            "final_bank": combined_test["final_bank"],
            "peak_bank": combined_test["peak_bank"],
            "trades": len(combined_ledger),
            "wins": sum(row["pnl"] > 0 for row in combined_ledger),
            "died": combined_test["died"],
            "dead_ts": combined_test["dead_ts"],
        }
        combined["win_rate_pct"] = 100.0 * combined["wins"] / max(combined["trades"], 1)
    if combined_ledger:
        pl.DataFrame(combined_ledger).with_columns(
            pl.from_epoch("ts", time_unit="ns").dt.replace_time_zone("UTC").alias("time_utc")
        ).write_parquet(OUTPUT / "combined_trades.parquet")

    importance = booster.get_score(importance_type="gain")
    top_features = sorted(importance.items(), key=lambda item: item[1], reverse=True)[:20]
    report = {
        "model": "XGBoost GPU binary entry classifier",
        "best_iteration": int(booster.best_iteration),
        "best_validation_score": float(booster.best_score),
        "threshold": threshold,
        "assumptions": {
            "train": "2025-10 through 2026-05",
            "validation": "2026-06",
            "test": "2026-07-01 through 2026-07-30",
            "decision_cadence_seconds": 1,
            "rolling_vwap_seconds": 300,
            "armed_after_ticks": 2,
            "exit": "first next mid/VWAP sign crossing",
            "fixed_position_lots": 0.01,
            "ounces_per_lot": 100,
            "fixed_position_ounces": 1,
            "execution_venue": "cTrader XAUUSD",
            "execution_long": "synthetic cTrader ask entry, bid exit",
            "execution_short": "synthetic cTrader bid entry, ask exit",
            "ctrader_spread_usd": 0.03,
            "round_trip_commission_usd": 0.27,
            "round_trip_all_in_usd": 0.30,
            "databento_bbo": "features/signals only; not charged as cTrader execution spread",
            "timing_target": "profitable entry within 1 tick of best executable entry in episode",
            "entry_confirmation": "at least 1 tick retrace from maximum excursion after armed",
            "initial_bank": 1_000,
            "position_sizing": "fixed 0.01 lot (1 oz) every trade",
            "dead_below": 10,
        },
        "split_summary": split_summary,
        "validation_classification": validation_metrics,
        "test_classification": test_metrics,
        "validation_simulation": validation_sim,
        "test_simulation": test_sim,
        "combined_validation_then_test": combined,
        "forced_active_diagnostic": {
            "threshold": forced_threshold,
            "validation": forced_validation_sim,
            "test": forced_test_sim,
        },
        "threshold_search": threshold_search,
        "top_features_by_gain": top_features,
        "training_history": evaluations,
        "params": params,
    }
    (OUTPUT / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
