from __future__ import annotations

import gc
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from audit_fifo_trap_v2 import FEATURES, feature_matrix
from gc_mbo.fifo_horizon import load_fifo_horizon


OUT = Path("artifacts/reports/fill_conditional_poc")
MONTHS = [202510, 202511, 202512, 202601, 202602, 202603, 202604, 202605, 202606, 202607]
INNER_EVAL = [202601, 202602, 202603, 202604, 202605]
TRAIN_FINAL = MONTHS[:8]
LATENCIES_MS = [50, 100, 250, 500]
TTL_NS = 500_000_000
PRICE_SCALE = 1e9
MULTIPLIER = 100.0
COST = 5.0
HORIZON_INDEX = [4, 5, 6, 7, 8, 9, 10, 11]
HORIZON_SECONDS = np.array([1, 2, 5, 10, 30, 60, 120, 300], dtype=np.int32)


def fill_model() -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        objective="binary",
        n_estimators=120,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=7,
        min_child_samples=500,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        random_state=173,
        n_jobs=-1,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
    )


def pnl_model() -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        objective="huber",
        n_estimators=160,
        learning_rate=0.04,
        num_leaves=31,
        max_depth=7,
        min_child_samples=200,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        random_state=173,
        n_jobs=-1,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
    )


def load_latency_rows(month: int, latency_ms: int) -> np.ndarray:
    labels, _, _ = load_fifo_horizon(FEATURES / f"fifo_horizon_conservative_{month}.labels.bin.zst")
    rows = labels[labels["latency_ms"] == latency_ms].copy()
    return rows


def fill_masks(rows: np.ndarray, latency_ms: int) -> tuple[np.ndarray, np.ndarray]:
    cancel_ack = rows["arrival_ts"] + TTL_NS + latency_ms * 1_000_000
    bid = (rows["entry_valid"] == 1) & (rows["bid_fill_ts"] > 0) & (rows["bid_fill_ts"] <= cancel_ack)
    ask = (rows["entry_valid"] == 1) & (rows["ask_fill_ts"] > 0) & (rows["ask_fill_ts"] <= cancel_ack)
    return bid, ask


def markout_valid(rows: np.ndarray, side: int, horizon: int) -> np.ndarray:
    field = "bid_markout_valid_mask" if side > 0 else "ask_markout_valid_mask"
    return (rows[field] & np.uint16(1 << horizon)) != 0


def conditional_target(rows: np.ndarray, side: int, horizon: int) -> np.ndarray:
    if side > 0:
        delta = rows["bid_markout_bid_px"][:, horizon].astype(np.float64) - rows["bid_price_px"].astype(np.float64)
    else:
        delta = rows["ask_price_px"].astype(np.float64) - rows["ask_markout_ask_px"][:, horizon].astype(np.float64)
    return delta / PRICE_SCALE * MULTIPLIER - COST


def append_context(x: np.ndarray, side: int, horizon_seconds: int | None = None) -> np.ndarray:
    extras = 1 if horizon_seconds is None else 2
    output = np.empty((len(x), x.shape[1] + extras), dtype=np.float32)
    output[:, : x.shape[1]] = x
    output[:, x.shape[1]] = float(side)
    if horizon_seconds is not None:
        output[:, x.shape[1] + 1] = np.log1p(horizon_seconds) / np.log1p(300.0)
    return output


def build_fill_training(
    months: list[int], features: dict[int, np.ndarray], labels: dict[int, np.ndarray], latency_ms: int
) -> tuple[np.ndarray, np.ndarray]:
    total = 2 * sum(len(features[month]) for month in months)
    width = next(iter(features.values())).shape[1] + 1
    x_out = np.empty((total, width), dtype=np.float32)
    y_out = np.empty(total, dtype=np.uint8)
    cursor = 0
    for month in months:
        x = features[month]
        bid, ask = fill_masks(labels[month], latency_ms)
        for side, target_values in ((1, bid), (-1, ask)):
            size = len(x)
            x_out[cursor : cursor + size, : x.shape[1]] = x
            x_out[cursor : cursor + size, x.shape[1]] = side
            y_out[cursor : cursor + size] = target_values
            cursor += size
    return x_out, y_out


def build_pnl_training(
    months: list[int], features: dict[int, np.ndarray], labels: dict[int, np.ndarray], latency_ms: int
) -> tuple[np.ndarray, np.ndarray]:
    counts: list[tuple[int, int, int, np.ndarray]] = []
    total = 0
    for month in months:
        bid, ask = fill_masks(labels[month], latency_ms)
        for side, filled in ((1, bid), (-1, ask)):
            for horizon, seconds in zip(HORIZON_INDEX, HORIZON_SECONDS):
                mask = filled & markout_valid(labels[month], side, horizon)
                indices = np.flatnonzero(mask)
                counts.append((month, side, int(seconds), indices))
                total += len(indices)
    width = next(iter(features.values())).shape[1] + 2
    x_out = np.empty((total, width), dtype=np.float32)
    y_out = np.empty(total, dtype=np.float32)
    cursor = 0
    for month, side, seconds, indices in counts:
        size = len(indices)
        x = features[month][indices]
        x_out[cursor : cursor + size, : x.shape[1]] = x
        x_out[cursor : cursor + size, x.shape[1]] = side
        x_out[cursor : cursor + size, x.shape[1] + 1] = np.log1p(seconds) / np.log1p(300.0)
        horizon = HORIZON_INDEX[HORIZON_SECONDS.tolist().index(seconds)]
        y_out[cursor : cursor + size] = conditional_target(labels[month], side, horizon)[indices]
        cursor += size
    return x_out, y_out


def predict_actions(
    month: int,
    latency_ms: int,
    scheme: str,
    x: np.ndarray,
    rows: np.ndarray,
    fill_estimator: lgb.LGBMClassifier,
    pnl_estimator: lgb.LGBMRegressor,
) -> tuple[pd.DataFrame, dict[str, object]]:
    fill_predictions: dict[int, np.ndarray] = {}
    fill_actual: list[np.ndarray] = []
    fill_pred_flat: list[np.ndarray] = []
    bid_fill, ask_fill = fill_masks(rows, latency_ms)
    for side, actual in ((1, bid_fill), (-1, ask_fill)):
        design = append_context(x, side)
        probability = fill_estimator.predict_proba(design)[:, 1]
        fill_predictions[side] = probability
        fill_actual.append(actual.astype(np.uint8))
        fill_pred_flat.append(probability)
        del design

    best_attempt = np.full(len(x), -np.inf, dtype=np.float64)
    best_side = np.zeros(len(x), dtype=np.int8)
    best_horizon = np.zeros(len(x), dtype=np.int16)
    best_fill = np.zeros(len(x), dtype=np.float64)
    best_conditional = np.zeros(len(x), dtype=np.float64)
    pnl_true: list[np.ndarray] = []
    pnl_pred: list[np.ndarray] = []
    for side, filled in ((1, bid_fill), (-1, ask_fill)):
        for horizon, seconds in zip(HORIZON_INDEX, HORIZON_SECONDS):
            design = append_context(x, side, int(seconds))
            conditional = pnl_estimator.predict(design)
            attempt = fill_predictions[side] * conditional
            take = attempt > best_attempt
            best_attempt[take] = attempt[take]
            best_side[take] = side
            best_horizon[take] = horizon
            best_fill[take] = fill_predictions[side][take]
            best_conditional[take] = conditional[take]
            valid = filled & markout_valid(rows, side, horizon)
            if valid.any():
                pnl_true.append(conditional_target(rows, side, horizon)[valid])
                pnl_pred.append(conditional[valid])
            del design, conditional, attempt

    actual_fill = np.concatenate(fill_actual)
    predicted_fill = np.concatenate(fill_pred_flat)
    true_pnl = np.concatenate(pnl_true) if pnl_true else np.array([])
    predicted_pnl = np.concatenate(pnl_pred) if pnl_pred else np.array([])
    metrics = {
        "scheme": scheme,
        "month": month,
        "latency_ms": latency_ms,
        "fill_auc": float(roc_auc_score(actual_fill, predicted_fill)),
        "fill_brier": float(brier_score_loss(actual_fill, predicted_fill)),
        "fill_base_rate": float(actual_fill.mean()),
        "conditional_pnl_mae_usd": float(np.mean(np.abs(true_pnl - predicted_pnl))),
        "conditional_pnl_bias_usd": float(np.mean(predicted_pnl - true_pnl)),
        "conditional_rows": int(len(true_pnl)),
    }
    frame = pd.DataFrame(
        {
            "scheme": scheme,
            "month": month,
            "latency_ms": latency_ms,
            "sample_index": np.arange(len(x), dtype=np.int32),
            "signal_ts": rows["signal_ts"],
            "arrival_ts": rows["arrival_ts"],
            "side": best_side,
            "horizon_index": best_horizon,
            "horizon_s": HORIZON_SECONDS[[HORIZON_INDEX.index(int(value)) for value in best_horizon]],
            "predicted_fill_probability": best_fill,
            "predicted_conditional_net_usd": best_conditional,
            "predicted_attempt_ev_usd": best_attempt,
        }
    )
    return frame, metrics


def train_pair(
    train_months: list[int],
    features: dict[int, np.ndarray],
    labels: dict[int, np.ndarray],
    latency_ms: int,
) -> tuple[lgb.LGBMClassifier, lgb.LGBMRegressor, dict[str, int]]:
    x_fill, y_fill = build_fill_training(train_months, features, labels, latency_ms)
    fill_estimator = fill_model()
    fill_estimator.fit(x_fill, y_fill)
    fill_rows = len(y_fill)
    del x_fill, y_fill
    gc.collect()

    x_pnl, y_pnl = build_pnl_training(train_months, features, labels, latency_ms)
    pnl_estimator = pnl_model()
    pnl_estimator.fit(x_pnl, y_pnl)
    pnl_rows = len(y_pnl)
    del x_pnl, y_pnl
    gc.collect()
    return fill_estimator, pnl_estimator, {"fill_training_rows": fill_rows, "pnl_training_rows": pnl_rows}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    model_dir = OUT / "models"
    model_dir.mkdir(exist_ok=True)
    features: dict[int, np.ndarray] = {}
    schema = None
    for month in MONTHS:
        x, columns = feature_matrix(month)
        if schema is None:
            schema = columns
        elif not np.array_equal(schema, columns):
            raise RuntimeError("feature schema mismatch")
        features[month] = x
    (OUT / "feature_schema.json").write_text(
        json.dumps({"base_features": schema.tolist(), "model_extras": ["side", "log_horizon_1p"]}, indent=2),
        encoding="utf-8",
    )

    all_metrics: list[dict[str, object]] = []
    fold_metadata: list[dict[str, object]] = []
    for latency_ms in LATENCIES_MS:
        labels = {month: load_latency_rows(month, latency_ms) for month in MONTHS}
        for eval_month in INNER_EVAL:
            train_months = [month for month in MONTHS if month < eval_month]
            fill_estimator, pnl_estimator, sizes = train_pair(train_months, features, labels, latency_ms)
            prediction, metrics = predict_actions(
                eval_month,
                latency_ms,
                "walk_forward",
                features[eval_month],
                labels[eval_month],
                fill_estimator,
                pnl_estimator,
            )
            prediction.to_parquet(OUT / f"predictions_walk_forward_{eval_month}_L{latency_ms}.parquet", index=False)
            all_metrics.append(metrics)
            fold_metadata.append(
                {"scheme": "walk_forward", "eval_month": eval_month, "latency_ms": latency_ms, "train_months": train_months, **sizes}
            )
            print(f"WF L{latency_ms} {train_months[0]}..{train_months[-1]} -> {eval_month}")
            del fill_estimator, pnl_estimator, prediction
            gc.collect()

        fill_estimator, pnl_estimator, sizes = train_pair(TRAIN_FINAL, features, labels, latency_ms)
        fill_estimator.booster_.save_model(str(model_dir / f"fill_L{latency_ms}.txt"))
        pnl_estimator.booster_.save_model(str(model_dir / f"conditional_pnl_L{latency_ms}.txt"))
        for eval_month in (202606, 202607):
            prediction, metrics = predict_actions(
                eval_month,
                latency_ms,
                "frozen",
                features[eval_month],
                labels[eval_month],
                fill_estimator,
                pnl_estimator,
            )
            prediction.to_parquet(OUT / f"predictions_frozen_{eval_month}_L{latency_ms}.parquet", index=False)
            all_metrics.append(metrics)
            del prediction
        fold_metadata.append(
            {"scheme": "frozen", "eval_months": [202606, 202607], "latency_ms": latency_ms, "train_months": TRAIN_FINAL, **sizes}
        )
        print(f"FROZEN L{latency_ms} {TRAIN_FINAL[0]}..{TRAIN_FINAL[-1]} -> June/July")
        del fill_estimator, pnl_estimator, labels
        gc.collect()

    pd.DataFrame(all_metrics).to_csv(OUT / "model_metrics.csv", index=False)
    (OUT / "folds.json").write_text(json.dumps(fold_metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
