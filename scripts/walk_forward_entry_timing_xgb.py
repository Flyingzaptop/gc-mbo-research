from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import xgboost as xgb

from walk_forward_consensus import (
    CACHE,
    CTRADER_M1,
    MonthData,
    first_crossings,
    load_month,
    m1_horizon_pnl,
    stats,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/models/walk_forward_entry_timing_xgb_v1"
FOLDS = (
    (202512, 202601, 202602),
    (202602, 202603, 202604),
    (202604, 202605, 202606),
)
LOOKAHEAD_STEPS = 2
NEAR_BEST_USD = 0.25
WAIT_SECONDS = 30.0
EXIT_SECONDS = 60


def timing_label(data: MonthData, pnl: np.ndarray) -> np.ndarray:
    """Label a profitable entry near the best of now/next two episode rows."""
    label = np.zeros(len(pnl), dtype=np.float32)
    for index in range(len(pnl)):
        right = index + 1
        while (
            right < len(pnl)
            and right <= index + LOOKAHEAD_STEPS
            and data.episode[right] == data.episode[index]
        ):
            right += 1
        best = float(np.max(pnl[index:right]))
        label[index] = float(pnl[index] > 0 and pnl[index] >= best - NEAR_BEST_USD)
    return label


def keep_positions(data: MonthData, selected: np.ndarray) -> np.ndarray:
    kept = []
    exit_ts = -1
    for index in selected:
        if int(data.ts[index]) < exit_ts:
            continue
        kept.append(int(index))
        exit_ts = int(data.ts[index]) + EXIT_SECONDS * 1_000_000_000
    return np.asarray(kept, dtype=np.int64)


def choose(
    data: MonthData, score: np.ndarray, threshold: float, mask: np.ndarray
) -> np.ndarray:
    eligible = mask & (data.direction == 1) & (data.wait >= WAIT_SECONDS)
    return keep_positions(
        data, first_crossings(data, score, threshold, eligible)
    )


def tune(
    data: MonthData,
    score: np.ndarray,
    pnl: np.ndarray,
    calibration: np.ndarray,
) -> float:
    candidates = np.unique(
        np.quantile(
            score[calibration],
            np.r_[np.linspace(0.70, 0.99, 60), np.linspace(0.991, 0.999, 30)],
        )
    )
    rows = []
    for threshold in candidates:
        selected = choose(data, score, float(threshold), calibration)
        result = stats(pnl[selected])
        if result["trades"] >= 20:
            rows.append((result["pnl_usd"], -result["max_drawdown_pct"], threshold))
    if not rows:
        raise RuntimeError("no timing threshold has 20 calibration trades")
    return float(max(rows)[2])


def selected_frame(
    data: MonthData,
    pnl: np.ndarray,
    score: np.ndarray,
    selected: np.ndarray,
    split: str,
) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "split": np.repeat(split, len(selected)),
            "entry_ts": data.ts[selected],
            "exit_ts": data.ts[selected] + EXIT_SECONDS * 1_000_000_000,
            "direction": data.direction[selected],
            "episode": data.episode[selected],
            "armed_wait_seconds": data.wait[selected],
            "timing_probability": score[selected],
            "m1_60s_proxy_pnl_usd": pnl[selected],
        }
    )


def run_fold(train_end: int, validation_month: int, test_month: int) -> dict:
    output = OUTPUT / f"test_{test_month}"
    output.mkdir(parents=True, exist_ok=True)
    train = [
        load_month(month)
        for month in range(202510, train_end + 1)
        if (CACHE / f"{month}.npz").is_file()
    ]
    validation = load_month(validation_month)
    test = load_month(test_month)
    train_pnl = [m1_horizon_pnl(month, EXIT_SECONDS) for month in train]
    train_x = np.concatenate([month.static for month in train])
    train_y = np.concatenate(
        [timing_label(month, pnl) for month, pnl in zip(train, train_pnl)]
    )
    start = np.datetime64(
        f"{validation_month // 100:04d}-{validation_month % 100:02d}-01", "ns"
    ).astype(np.int64)
    calibration = validation.ts < start + 15 * 86_400_000_000_000
    confirmation = ~calibration
    validation_pnl = m1_horizon_pnl(validation, EXIT_SECONDS)
    test_pnl = m1_horizon_pnl(test, EXIT_SECONDS)
    validation_label = timing_label(validation, validation_pnl)
    positive = float(train_y.sum())
    dtrain = xgb.QuantileDMatrix(train_x, label=train_y, max_bin=256)
    dvalidation = xgb.QuantileDMatrix(
        validation.static[calibration],
        label=validation_label[calibration],
        max_bin=256,
        ref=dtrain,
    )
    booster = xgb.train(
        {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "tree_method": "hist",
            "device": "cuda",
            "max_depth": 7,
            "min_child_weight": 30,
            "eta": 0.035,
            "subsample": 0.8,
            "colsample_bytree": 0.85,
            "lambda": 8.0,
            "alpha": 0.5,
            "scale_pos_weight": float((len(train_y) - positive) / positive),
            "seed": 2_000 + test_month,
        },
        dtrain,
        num_boost_round=1_200,
        evals=[
            (
                dvalidation,
                "calibration",
            )
        ],
        early_stopping_rounds=80,
        verbose_eval=False,
    )
    booster.save_model(output / "xgb.ubj")
    end = int(booster.best_iteration) + 1
    val_score = booster.inplace_predict(validation.static, iteration_range=(0, end))
    test_score = booster.inplace_predict(test.static, iteration_range=(0, end))
    threshold = tune(validation, val_score, validation_pnl, calibration)
    cal_selected = choose(validation, val_score, threshold, calibration)
    conf_selected = choose(validation, val_score, threshold, confirmation)
    test_selected = choose(
        test, test_score, threshold, np.ones(len(test.ts), dtype=bool)
    )
    trades = pl.concat(
        [
            selected_frame(
                validation,
                validation_pnl,
                val_score,
                cal_selected,
                "calibration",
            ),
            selected_frame(
                validation,
                validation_pnl,
                val_score,
                conf_selected,
                "confirmation",
            ),
            selected_frame(test, test_pnl, test_score, test_selected, "test"),
        ]
    )
    trades.write_parquet(output / "selected_trades.parquet")
    report = {
        "train_end": train_end,
        "validation_month": validation_month,
        "test_month": test_month,
        "train_samples": len(train_y),
        "positive_label_pct": positive / len(train_y) * 100.0,
        "threshold": threshold,
        "calibration": stats(validation_pnl[cal_selected]),
        "confirmation": stats(validation_pnl[conf_selected]),
        "test": stats(test_pnl[test_selected]),
    }
    (output / "metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    reports = [run_fold(*fold) for fold in FOLDS]
    report = {
        "model": "causal XGBoost entry-timing classifier",
        "label": (
            "current 60s PnL > 0 and within $0.25 of the best entry among "
            "current/next two rows in the same VWAP event"
        ),
        "warning": "Exploratory M1 proxy audit; future rows are used only to build training labels, never inference features.",
        "folds": reports,
    }
    (OUTPUT / "metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
