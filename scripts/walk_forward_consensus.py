from __future__ import annotations

import gc
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
import xgboost as xgb
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from gc_mbo.context_lstm import ContextLSTM
from train_context_lstm import CACHE, MonthData, predict


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(
    os.environ.get(
        "WALK_FORWARD_OUTPUT",
        ROOT / "artifacts/models/walk_forward_consensus_v1",
    )
)
CTRADER_M1 = ROOT / "artifacts/ctrader/xauusd_m1_2025-08-05_2026-08-05.parquet"
FOLDS = (
    (202512, 202601, 202602),
    (202602, 202603, 202604),
    (202604, 202605, 202606),
)
SEEDS = (142, 143, 144)
TARGET_CLIP = 8.0
TRAIN_TARGET_SECONDS = int(os.environ.get("WALK_FORWARD_TARGET_SECONDS", "120"))
WAIT_SECONDS = 30.0
EXIT_SECONDS = 60


@dataclass
class TrainedScores:
    threshold: float
    validation: np.ndarray
    test: np.ndarray


def load_month(month: int) -> MonthData:
    archive = np.load(CACHE / f"{month}.npz")
    return MonthData(
        *(archive[name] for name in (
            "sequence", "static", "pnl", "ts", "exit_ts", "direction",
            "episode", "retrace", "wait",
        ))
    )


def m1_horizon_pnl(data: MonthData, seconds: int) -> np.ndarray:
    if seconds <= 0 or seconds % 60:
        raise ValueError("M1 proxy horizon must be a positive whole minute")
    bars = pl.read_parquet(CTRADER_M1, columns=["minute_utc", "open"]).sort(
        "minute_utc"
    )
    minutes = bars["minute_utc"].to_numpy().astype(np.int64)
    opens = bars["open"].to_numpy().astype(np.float64)
    entry_minute = data.ts.astype(np.int64) // 60_000_000_000

    def lookup(query: np.ndarray) -> np.ndarray:
        positions = np.searchsorted(minutes, query)
        clipped = np.minimum(positions, len(minutes) - 1)
        valid = (positions < len(minutes)) & (minutes[clipped] == query)
        result = np.full(len(query), np.nan)
        result[valid] = opens[positions[valid]]
        return result

    entry = lookup(entry_minute)
    exit_ = lookup(entry_minute + seconds // 60)
    return (data.direction * (exit_ - entry) - 0.30).astype(np.float32)


def first_crossings(
    data: MonthData,
    scores: np.ndarray,
    threshold: float,
    mask: np.ndarray,
) -> np.ndarray:
    qualifying = np.flatnonzero(mask & (scores >= threshold))
    if not len(qualifying):
        return qualifying
    episodes = data.episode[qualifying]
    return qualifying[np.r_[True, episodes[1:] != episodes[:-1]]]


def stats(pnl: np.ndarray) -> dict:
    values = pnl[np.isfinite(pnl)].astype(np.float64)
    if not len(values):
        return {"trades": 0, "pnl_usd": 0.0}
    bank = 1_000.0 + np.cumsum(values)
    peaks = np.maximum.accumulate(np.r_[1_000.0, bank])[:-1]
    negative = float(-values[values < 0].sum())
    return {
        "trades": len(values),
        "pnl_usd": float(values.sum()),
        "win_rate_pct": float((values > 0).mean() * 100.0),
        "profit_factor": (
            float(values[values > 0].sum() / negative) if negative else None
        ),
        "max_drawdown_pct": float(
            np.max(np.maximum((peaks - bank) / peaks, 0.0)) * 100.0
        ),
    }


def tune_threshold(
    data: MonthData,
    scores: np.ndarray,
    calibration: np.ndarray,
    target: np.ndarray,
) -> float:
    quantiles = np.r_[np.linspace(0.70, 0.99, 50), np.linspace(0.991, 0.999, 30)]
    candidates = np.unique(np.quantile(scores[calibration], quantiles))
    rows = []
    for threshold in candidates:
        selected = first_crossings(data, scores, float(threshold), calibration)
        result = stats(target[selected])
        if result["trades"] >= 30:
            rows.append((result["pnl_usd"], -result["max_drawdown_pct"], threshold))
    if not rows:
        raise RuntimeError("threshold grid produced fewer than 30 calibration trades")
    return float(max(rows)[2])


def train_xgb(
    train_static: np.ndarray,
    train_y: np.ndarray,
    validation: MonthData,
    validation_target: np.ndarray,
    test: MonthData,
    calibration: np.ndarray,
    output: Path,
    seed: int,
) -> TrainedScores:
    dtrain = xgb.QuantileDMatrix(
        train_static,
        label=train_y,
        max_bin=256,
    )
    dval = xgb.QuantileDMatrix(
        validation.static[calibration],
        label=np.clip(validation_target[calibration], -TARGET_CLIP, TARGET_CLIP),
        max_bin=256,
        ref=dtrain,
    )
    booster = xgb.train(
        {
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
            "seed": seed,
        },
        dtrain,
        num_boost_round=1_200,
        evals=[(dval, "calibration")],
        early_stopping_rounds=80,
        verbose_eval=False,
    )
    booster.save_model(output / "xgb.ubj")
    end = int(booster.best_iteration) + 1
    val_score = booster.inplace_predict(validation.static, iteration_range=(0, end))
    test_score = booster.inplace_predict(test.static, iteration_range=(0, end))
    threshold = tune_threshold(
        validation, val_score, calibration, validation_target
    )
    return TrainedScores(threshold, val_score, test_score)


def train_lstm(
    train_sequence: np.ndarray,
    train_static: np.ndarray,
    train_y: np.ndarray,
    validation: MonthData,
    validation_target: np.ndarray,
    test: MonthData,
    calibration: np.ndarray,
    output: Path,
    seed: int,
) -> TrainedScores:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda")
    model = ContextLSTM(train_sequence.shape[2], train_static.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(train_sequence),
            torch.from_numpy(train_static),
            torch.from_numpy(train_y),
        ),
        batch_size=1_024,
        shuffle=True,
        pin_memory=True,
        num_workers=0,
    )
    checkpoint = output / f"lstm_seed{seed}.pt"
    best = float("inf")
    bad_epochs = 0
    clipped_validation = np.clip(
        validation_target[calibration], -TARGET_CLIP, TARGET_CLIP
    )
    for epoch in range(1, 16):
        model.train()
        for sequence, static, target in loader:
            optimizer.zero_grad(set_to_none=True)
            sequence = sequence.to(device, dtype=torch.float32, non_blocking=True)
            static = static.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                prediction = model(sequence, static)
                loss = nn.functional.huber_loss(prediction, target, delta=1.0)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        val_score = predict(model, validation, device)
        error = val_score[calibration] - clipped_validation
        val_loss = float(
            np.mean(np.where(np.abs(error) < 1, 0.5 * error**2, np.abs(error) - 0.5))
        )
        print(
            json.dumps(
                {"seed": seed, "epoch": epoch, "calibration_huber": val_loss}
            ),
            flush=True,
        )
        if val_loss < best - 1e-5:
            best = val_loss
            bad_epochs = 0
            torch.save(model.state_dict(), checkpoint)
        else:
            bad_epochs += 1
        if bad_epochs >= 4:
            break
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    val_score = predict(model, validation, device)
    test_score = predict(model, test, device)
    threshold = tune_threshold(
        validation, val_score, calibration, validation_target
    )
    del loader, model, optimizer, scaler
    gc.collect()
    torch.cuda.empty_cache()
    return TrainedScores(threshold, val_score, test_score)


def consensus_indices(
    data: MonthData,
    scores: list[TrainedScores],
    split: str,
    mask: np.ndarray,
) -> np.ndarray:
    selected_sets = []
    for result in scores:
        values = result.validation if split == "validation" else result.test
        chosen = first_crossings(
            data,
            values,
            result.threshold,
            mask & (data.direction == 1),
        )
        selected_sets.append(set(map(int, chosen)))
    common = sorted(set.intersection(*selected_sets)) if selected_sets else []
    common = [index for index in common if data.wait[index] >= WAIT_SECONDS]
    kept = []
    position_exit = -1
    for index in common:
        entry = int(data.ts[index])
        if entry < position_exit:
            continue
        kept.append(index)
        position_exit = entry + EXIT_SECONDS * 1_000_000_000
    return np.asarray(kept, dtype=np.int64)


def selected_frame(
    data: MonthData,
    pnl60: np.ndarray,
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
            "m1_60s_proxy_pnl_usd": pnl60[selected],
        }
    )


def run_fold(train_end: int, validation_month: int, test_month: int) -> dict:
    fold_output = OUTPUT / f"test_{test_month}"
    fold_output.mkdir(parents=True, exist_ok=True)
    train = [load_month(month) for month in range(202510, train_end + 1) if (CACHE / f"{month}.npz").exists()]
    validation = load_month(validation_month)
    test = load_month(test_month)
    train_targets = [
        month.pnl
        if TRAIN_TARGET_SECONDS == 120
        else m1_horizon_pnl(month, TRAIN_TARGET_SECONDS)
        for month in train
    ]
    finite = [np.isfinite(target) for target in train_targets]
    train_sequence = np.concatenate(
        [month.sequence[mask] for month, mask in zip(train, finite)]
    )
    train_static = np.concatenate(
        [month.static[mask] for month, mask in zip(train, finite)]
    )
    train_y = np.clip(
        np.concatenate(
            [target[mask] for target, mask in zip(train_targets, finite)]
        ),
        -TARGET_CLIP,
        TARGET_CLIP,
    )
    del train
    gc.collect()
    start = np.datetime64(
        f"{validation_month // 100:04d}-{validation_month % 100:02d}-01", "ns"
    ).astype(np.int64)
    calibration = validation.ts < start + 15 * 86_400_000_000_000
    confirmation = ~calibration
    validation_target = (
        validation.pnl
        if TRAIN_TARGET_SECONDS == 120
        else m1_horizon_pnl(validation, TRAIN_TARGET_SECONDS)
    )
    score_models = [
        train_xgb(
            train_static,
            train_y,
            validation,
            validation_target,
            test,
            calibration,
            fold_output,
            1_000 + test_month,
        )
    ]
    for seed in SEEDS:
        score_models.append(
            train_lstm(
                train_sequence,
                train_static,
                train_y,
                validation,
                validation_target,
                test,
                calibration,
                fold_output,
                seed + test_month,
            )
        )
    val60 = m1_horizon_pnl(validation, EXIT_SECONDS)
    test60 = m1_horizon_pnl(test, EXIT_SECONDS)
    cal_selected = consensus_indices(
        validation, score_models, "validation", calibration
    )
    conf_selected = consensus_indices(
        validation, score_models, "validation", confirmation
    )
    test_selected = consensus_indices(
        test,
        score_models,
        "test",
        np.ones(len(test.ts), dtype=bool),
    )
    frames = [
        selected_frame(validation, val60, cal_selected, "calibration"),
        selected_frame(validation, val60, conf_selected, "confirmation"),
        selected_frame(test, test60, test_selected, "test"),
    ]
    trades = pl.concat(frames)
    trades.write_parquet(fold_output / "selected_trades.parquet")
    report = {
        "train_end": train_end,
        "validation_month": validation_month,
        "test_month": test_month,
        "thresholds": [result.threshold for result in score_models],
        "train_target_seconds": TRAIN_TARGET_SECONDS,
        "calibration": stats(val60[cal_selected]),
        "confirmation": stats(val60[conf_selected]),
        "test": stats(test60[test_selected]),
    }
    (fold_output / "metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    del train_sequence, train_static, train_y, validation, test, score_models
    gc.collect()
    torch.cuda.empty_cache()
    return report


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    reports = []
    for fold in FOLDS:
        print(json.dumps({"stage": "fold", "fold": fold}), flush=True)
        fold_metrics = OUTPUT / f"test_{fold[2]}" / "metrics.json"
        fold_trades = OUTPUT / f"test_{fold[2]}" / "selected_trades.parquet"
        if fold_metrics.is_file() and fold_trades.is_file():
            reports.append(json.loads(fold_metrics.read_text(encoding="utf-8")))
        else:
            reports.append(run_fold(*fold))
    result = {
        "model": "expanding-window XGBoost + 3 ContextLSTM strict consensus",
        "policy": {
            "long_only": True,
            "minimum_armed_wait_seconds": WAIT_SECONDS,
            "exit_seconds": EXIT_SECONDS,
            "cost_proxy_usd": 0.30,
            "train_target_seconds": TRAIN_TARGET_SECONDS,
        },
        "warning": "M1 proxy only; exact cTrader BBO evaluation is a separate step.",
        "folds": reports,
    }
    (OUTPUT / "metrics.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
