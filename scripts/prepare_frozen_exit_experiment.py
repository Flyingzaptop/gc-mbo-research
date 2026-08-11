from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_fifo_horizon import BASE_LATENCY_MS, target
from audit_fifo_trap_v2 import FEATURES, H_SIGNAL, feature_matrix, fixed_model
from gc_mbo.fifo_horizon import load_fifo_horizon


OUTPUT = Path("artifacts/reports/frozen_exit_300s")
MONTHS = [202510, 202511, 202512, 202601, 202602, 202603, 202604, 202605, 202606, 202607]
EVAL_MONTHS = MONTHS[3:]
LATENCIES_MS = (50, 100, 250, 500)
TTL_NS = 500_000_000


def base_signal_target(month: int) -> tuple[np.ndarray, np.ndarray]:
    labels, _, _ = load_fifo_horizon(FEATURES / f"fifo_horizon_{month}.labels.bin.zst")
    rows = labels[labels["latency_ms"] == BASE_LATENCY_MS]
    good, y, _, _ = target(rows, H_SIGNAL)
    return good, y


def train_score(train_months: list[int], eval_month: int) -> tuple[np.ndarray, float, float, int]:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    goods: list[np.ndarray] = []
    schema = None
    for month in train_months:
        x, columns = feature_matrix(month)
        good, y = base_signal_target(month)
        if schema is None:
            schema = columns
        elif not np.array_equal(schema, columns):
            raise RuntimeError("training feature schema mismatch")
        xs.append(x)
        ys.append(y)
        goods.append(good)
    x_train = np.concatenate(xs)
    y_train = np.concatenate(ys)
    good_train = np.concatenate(goods)
    model = fixed_model()
    model.fit(x_train[good_train], y_train[good_train])
    train_score_values = model.predict(x_train)
    lower, upper = np.quantile(train_score_values, [0.01, 0.99])
    x_eval, eval_schema = feature_matrix(eval_month)
    if not np.array_equal(schema, eval_schema):
        raise RuntimeError("evaluation feature schema mismatch")
    score = model.predict(x_eval)
    count = int(good_train.sum())
    del xs, ys, goods, x_train, y_train, good_train, train_score_values, model, x_eval
    gc.collect()
    return score, float(lower), float(upper), count


def candidate_pool(
    month: int,
    scheme: str,
    score: np.ndarray,
    lower: float,
    upper: float,
    next_id: int,
) -> tuple[pd.DataFrame, int]:
    labels, _, _ = load_fifo_horizon(FEATURES / f"fifo_horizon_conservative_{month}.labels.bin.zst")
    records: list[dict[str, object]] = []
    signal = np.isfinite(score) & ((score <= lower) | (score >= upper))
    for latency_ms in LATENCIES_MS:
        rows = labels[labels["latency_ms"] == latency_ms]
        if len(rows) != len(score):
            raise RuntimeError(f"label/score mismatch {month}/{latency_ms}")
        eligible = signal & (rows["entry_valid"] == 1)
        for index in np.flatnonzero(eligible):
            side = 1 if score[index] >= upper else -1
            fill_ts = int(rows["bid_fill_ts"][index] if side > 0 else rows["ask_fill_ts"][index])
            arrival_ts = int(rows["arrival_ts"][index])
            cancel_ack_ts = arrival_ts + TTL_NS + latency_ms * 1_000_000
            fillable = fill_ts > 0 and fill_ts <= cancel_ack_ts
            entry_raw = int(rows["bid_price_px"][index] if side > 0 else rows["ask_price_px"][index])
            records.append(
                {
                    "candidate_id": next_id,
                    "scheme": scheme,
                    "month": month,
                    "latency_ms": latency_ms,
                    "sample_index": int(index),
                    "signal_ts": int(rows["signal_ts"][index]),
                    "arrival_ts": arrival_ts,
                    "cancel_ack_ts": cancel_ack_ts,
                    "side": side,
                    "score": float(score[index]),
                    "entry_raw": entry_raw,
                    "instrument_id": int(rows["instrument_id"][index]),
                    "fill_ts": fill_ts if fillable else 0,
                    "fillable": int(fillable),
                }
            )
            next_id += 1
    return pd.DataFrame(records), next_id


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    score_specs: dict[int, list[tuple[str, np.ndarray, float, float]]] = {month: [] for month in EVAL_MONTHS}
    folds: list[dict[str, object]] = []

    for eval_month in EVAL_MONTHS:
        train_months = [month for month in MONTHS if month < eval_month]
        score, lower, upper, count = train_score(train_months, eval_month)
        score_specs[eval_month].append(("walk_forward", score, lower, upper))
        folds.append(
            {
                "scheme": "walk_forward",
                "eval_month": eval_month,
                "train_months": train_months,
                "lower": lower,
                "upper": upper,
                "training_target_rows": count,
            }
        )
        print(f"walk-forward {train_months[0]}..{train_months[-1]} -> {eval_month}: [{lower:.6f}, {upper:.6f}]")

    frozen_score, lower, upper, count = train_score(MONTHS[:8], 202606)
    score_specs[202606].append(("frozen", frozen_score, lower, upper))
    x_july, schema_july = feature_matrix(202607)
    # Refit exactly once to obtain the same frozen model for July; train_score
    # deliberately returns only one evaluation prediction to bound memory.
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    goods: list[np.ndarray] = []
    schema = None
    for month in MONTHS[:8]:
        x, columns = feature_matrix(month)
        good, y = base_signal_target(month)
        schema = columns if schema is None else schema
        if not np.array_equal(schema, columns):
            raise RuntimeError("frozen schema mismatch")
        xs.append(x); ys.append(y); goods.append(good)
    model = fixed_model()
    x_train = np.concatenate(xs); y_train = np.concatenate(ys); good_train = np.concatenate(goods)
    model.fit(x_train[good_train], y_train[good_train])
    frozen_july = model.predict(x_july)
    frozen_train_scores = model.predict(x_train)
    frozen_lower, frozen_upper = [float(value) for value in np.quantile(frozen_train_scores, [0.01, 0.99])]
    if abs(frozen_lower - lower) > 1e-12 or abs(frozen_upper - upper) > 1e-12:
        raise RuntimeError("frozen model reproducibility failure")
    score_specs[202607].append(("frozen", frozen_july, frozen_lower, frozen_upper))
    folds.append(
        {
            "scheme": "frozen",
            "eval_months": [202606, 202607],
            "train_months": MONTHS[:8],
            "lower": frozen_lower,
            "upper": frozen_upper,
            "training_target_rows": count,
        }
    )
    del xs, ys, goods, x_train, y_train, good_train, model, x_july, frozen_train_scores
    gc.collect()

    next_id = 0
    for month in EVAL_MONTHS:
        parts: list[pd.DataFrame] = []
        for scheme, score, score_lower, score_upper in score_specs[month]:
            part, next_id = candidate_pool(month, scheme, score, score_lower, score_upper, next_id)
            parts.append(part)
        pool = pd.concat(parts, ignore_index=True)
        pool.sort_values(["arrival_ts", "candidate_id"], inplace=True)
        pool.to_csv(OUTPUT / f"candidate_pool_{month}.csv", index=False)
        pool[pool.fillable == 1][
            ["candidate_id", "latency_ms", "fill_ts", "side", "entry_raw", "instrument_id"]
        ].to_csv(OUTPUT / f"filled_candidates_{month}.csv", index=False)
        print(f"{month}: candidates={len(pool)} fillable={int(pool.fillable.sum())}")

    (OUTPUT / "folds.json").write_text(json.dumps(folds, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
