from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from gc_mbo.binary import load_cadence
from gc_mbo.pnl_surface import (
    PnLSurfaceTransformer,
    SurfaceConfig,
    SurfaceMonthDataset,
    surface_cadence_features,
)


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "artifacts/features"
OUTPUT = Path(
    os.environ.get(
        "PNL_SURFACE_OUTPUT",
        ROOT / "artifacts/models/pnl_surface_transformer_v1",
    )
)
CACHE = ROOT / "artifacts/cache/pnl_surface_v1"
PLOT = Path(
    os.environ.get(
        "PNL_SURFACE_PLOT",
        ROOT / "artifacts/plots/pnl-surface-transformer-v1.png",
    )
)
TRAIN_END = 202605
VALIDATION_MONTH = 202606
TEST_MONTH = 202607


def month_from_path(path: Path) -> int:
    match = re.search(r"-(20\d{4})01-", path.name)
    if not match:
        raise ValueError(f"month missing from {path.name}")
    return int(match.group(1))


def feature_cache(path: Path, month: int) -> np.ndarray:
    CACHE.mkdir(parents=True, exist_ok=True)
    cache = CACHE / f"{month}.surface54.float32.npy"
    if cache.is_file():
        features = np.load(cache, mmap_mode="c")
        if features.ndim == 2 and features.shape[1] == 54:
            return features
    rows = load_cadence(path)
    features = surface_cadence_features(rows)
    np.save(cache, features, allow_pickle=False)
    del rows, features
    gc.collect()
    return np.load(cache, mmap_mode="c")


def make_dataset(
    path: Path,
    *,
    horizon: int,
    context: int,
    sample_every: int,
    maximum_samples: int,
) -> SurfaceMonthDataset:
    month = month_from_path(path)
    rows = load_cadence(path)
    features = feature_cache(path, month)
    if len(features) != len(rows):
        raise RuntimeError(f"feature cache row mismatch for {month}")
    return SurfaceMonthDataset(
        rows,
        SurfaceConfig(
            horizon_seconds=horizon,
            context_seconds=context,
            sample_every_seconds=sample_every,
            maximum_samples=maximum_samples,
        ),
        state_features=features,
    )


def curve_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    target_scale: torch.Tensor,
    slope_scale: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    if mode == "horizon_normalized_mse":
        point = ((prediction - target) / target_scale).square().mean()
        predicted_slope = prediction[:, 1:] - prediction[:, :-1]
        target_slope = target[:, 1:] - target[:, :-1]
        slope = ((predicted_slope - target_slope) / slope_scale).square().mean()
        return point + 0.10 * slope
    if mode == "horizon_normalized_shape_mse":
        point = ((prediction - target) / target_scale).square().mean()
        predicted_shape = prediction - prediction.mean(dim=1, keepdim=True)
        target_shape = target - target.mean(dim=1, keepdim=True)
        shape_scale = target_shape.square().mean(dim=1, keepdim=True).sqrt().clamp_min(0.05)
        shape = ((predicted_shape - target_shape) / shape_scale).square().mean()
        return point + shape

    point = nn.functional.smooth_l1_loss(prediction, target, beta=0.5)
    predicted_slope = prediction[:, 1:] - prediction[:, :-1]
    target_slope = target[:, 1:] - target[:, :-1]
    slope = nn.functional.smooth_l1_loss(
        predicted_slope, target_slope, beta=0.25
    )
    return point + 0.15 * slope


def target_scales(
    by_month: dict[int, Path],
    train_months: list[int],
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, int]:
    total = np.zeros((args.horizon, 2), dtype=np.float64)
    total_sq = np.zeros_like(total)
    slope_total = np.zeros((args.horizon - 1, 2), dtype=np.float64)
    slope_total_sq = np.zeros_like(slope_total)
    count = 0
    for month in train_months:
        dataset = make_dataset(
            by_month[month],
            horizon=args.horizon,
            context=args.context,
            sample_every=args.sample_every,
            maximum_samples=args.samples_per_train_month,
        )
        target = dataset.forward.astype(np.float64, copy=False)
        slope = np.diff(target, axis=1)
        total += target.sum(axis=0)
        total_sq += np.square(target).sum(axis=0)
        slope_total += slope.sum(axis=0)
        slope_total_sq += np.square(slope).sum(axis=0)
        count += len(target)
        del dataset, target, slope
        gc.collect()
    target_variance = np.maximum(total_sq / count - np.square(total / count), 0)
    slope_variance = np.maximum(
        slope_total_sq / count - np.square(slope_total / count), 0
    )
    return (
        np.maximum(np.sqrt(target_variance), 0.05).astype(np.float32),
        np.maximum(np.sqrt(slope_variance), 0.02).astype(np.float32),
        count,
    )


def loader(dataset: SurfaceMonthDataset, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=True,
        drop_last=shuffle,
    )


def train_month(
    model: PnLSurfaceTransformer,
    dataset: SurfaceMonthDataset,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    batch_size: int,
    target_scale: torch.Tensor,
    slope_scale: torch.Tensor,
    loss_mode: str,
) -> tuple[float, int]:
    model.train()
    total = 0.0
    samples = 0
    for state, backward, target, _ in loader(dataset, batch_size, True):
        optimizer.zero_grad(set_to_none=True)
        state = state.to(device, non_blocking=True)
        backward = backward.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            prediction = model(state, backward)
            loss = curve_loss(
                prediction, target, target_scale, slope_scale, loss_mode
            )
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        total += float(loss.detach()) * len(target)
        samples += len(target)
    return total / max(samples, 1), samples


def sustainable_components(surface: np.ndarray) -> tuple[np.ndarray, ...]:
    positive_area = np.maximum(surface, 0).mean(axis=1)
    profitable_fraction = (surface > 0).mean(axis=1)
    q25 = np.quantile(surface, 0.25, axis=1)
    return positive_area, profitable_fraction, q25


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    if not len(a) or np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


@torch.inference_mode()
def evaluate(
    model: PnLSurfaceTransformer,
    dataset: SurfaceMonthDataset,
    device: torch.device,
    batch_size: int,
    keep_examples: bool = False,
) -> tuple[dict[str, object], dict[str, np.ndarray] | None]:
    model.eval()
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    timestamps: list[np.ndarray] = []
    for state, backward, target, ts in loader(dataset, batch_size, False):
        with torch.autocast("cuda", dtype=torch.float16):
            prediction = model(
                state.to(device, non_blocking=True),
                backward.to(device, non_blocking=True),
            )
        predictions.append(prediction.float().cpu().numpy())
        targets.append(target.numpy())
        timestamps.append(ts.numpy())
    predicted = np.concatenate(predictions)
    actual = np.concatenate(targets)
    ts = np.concatenate(timestamps)
    error = predicted - actual
    pred_area, pred_fraction, pred_q25 = sustainable_components(predicted)
    true_area, true_fraction, true_q25 = sustainable_components(actual)
    predicted_direction = np.argmax(pred_area, axis=1)
    actual_direction = np.argmax(true_area, axis=1)
    centered_pred = predicted - predicted.mean(axis=1, keepdims=True)
    centered_true = actual - actual.mean(axis=1, keepdims=True)
    numerator = (centered_pred * centered_true).sum(axis=1)
    denominator = np.sqrt(
        (centered_pred**2).sum(axis=1) * (centered_true**2).sum(axis=1)
    )
    per_curve_correlation = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator > 0,
    )
    metrics: dict[str, object] = {
        "samples": len(actual),
        "mae_usd": float(np.abs(error).mean()),
        "rmse_usd": float(np.sqrt((error**2).mean())),
        "flat_correlation": correlation(predicted, actual),
        "median_curve_correlation": float(np.median(per_curve_correlation)),
        "mean_curve_correlation": float(np.mean(per_curve_correlation)),
        "centered_curve_mae_usd": float(
            np.abs(centered_pred - centered_true).mean()
        ),
        "positive_sign_accuracy_pct": float(
            ((predicted > 0) == (actual > 0)).mean() * 100
        ),
        "sustainable_best_direction_accuracy_pct": float(
            (predicted_direction == actual_direction).mean() * 100
        ),
        "positive_area_mae_usd": float(np.abs(pred_area - true_area).mean()),
        "profitable_fraction_mae": float(
            np.abs(pred_fraction - true_fraction).mean()
        ),
        "q25_mae_usd": float(np.abs(pred_q25 - true_q25).mean()),
        "mae_by_direction_usd": {
            "long": float(np.abs(error[:, :, 0]).mean()),
            "short": float(np.abs(error[:, :, 1]).mean()),
        },
        "mae_by_horizon_usd": [
            float(value) for value in np.abs(error).mean(axis=(0, 2))
        ],
    }
    examples = None
    if keep_examples:
        rng = np.random.default_rng(20260806)
        chosen = np.sort(rng.choice(len(actual), size=min(3, len(actual)), replace=False))
        examples = {
            "prediction": predicted[chosen],
            "target": actual[chosen],
            "ts": ts[chosen],
        }
    return metrics, examples


def plot_examples(examples: dict[str, np.ndarray], horizon: int) -> None:
    PLOT.parent.mkdir(parents=True, exist_ok=True)
    x = np.arange(1, horizon + 1)
    figure, axes = plt.subplots(len(examples["ts"]), 2, figsize=(14, 9), sharex=True)
    axes = np.atleast_2d(axes)
    for row, ts in enumerate(examples["ts"]):
        for direction, label in enumerate(("Long", "Short")):
            axis = axes[row, direction]
            axis.plot(x, examples["target"][row, :, direction], label="teacher F", linewidth=1.5)
            axis.plot(x, examples["prediction"][row, :, direction], label="predicted F", linewidth=1.5)
            axis.axhline(0, color="black", linewidth=0.7)
            axis.set_title(f"{label} | {np.datetime64(int(ts), 'ns')}")
            axis.set_ylabel("Net PnL, USD / 0.01 lot")
            axis.grid(alpha=0.25)
    axes[-1, 0].set_xlabel("Horizon, seconds")
    axes[-1, 1].set_xlabel("Horizon, seconds")
    axes[0, 0].legend()
    figure.tight_layout()
    figure.savefig(PLOT, dpi=160)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--samples-per-train-month", type=int, default=12_000)
    parser.add_argument("--evaluation-samples", type=int, default=20_000)
    parser.add_argument("--sample-every", type=int, default=5)
    parser.add_argument("--horizon", type=int, default=120)
    parser.add_argument("--context", type=int, default=120)
    parser.add_argument(
        "--loss-mode",
        choices=(
            "raw_huber",
            "horizon_normalized_mse",
            "horizon_normalized_shape_mse",
        ),
        default="raw_huber",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    random.seed(20260806)
    np.random.seed(20260806)
    torch.manual_seed(20260806)
    torch.cuda.manual_seed_all(20260806)
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    files = sorted(FEATURES.glob("*.cadence.bin.zst"))
    by_month = {month_from_path(path): path for path in files}
    train_months = sorted(month for month in by_month if month <= TRAIN_END)
    target_scale_np, slope_scale_np, scale_samples = target_scales(
        by_month, train_months, args
    )
    np.savez(
        OUTPUT / "target_stats.npz",
        target_scale=target_scale_np,
        slope_scale=slope_scale_np,
        samples=np.int64(scale_samples),
    )
    target_scale = torch.from_numpy(target_scale_np).to(device)
    slope_scale = torch.from_numpy(slope_scale_np).to(device)
    model = PnLSurfaceTransformer(
        context_seconds=args.context,
        horizon_seconds=args.horizon,
        model_dim=64,
        heads=4,
        layers=2,
        feedforward_dim=192,
        dropout=0.1,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=3e-4, weight_decay=1e-4
    )
    scaler = torch.amp.GradScaler("cuda")
    history = []
    best_mae = float("inf")
    for epoch in range(1, args.epochs + 1):
        month_rows = []
        for month in train_months:
            dataset = make_dataset(
                by_month[month],
                horizon=args.horizon,
                context=args.context,
                sample_every=args.sample_every,
                maximum_samples=args.samples_per_train_month,
            )
            loss, samples = train_month(
                model,
                dataset,
                optimizer,
                scaler,
                device,
                args.batch_size,
                target_scale,
                slope_scale,
                args.loss_mode,
            )
            month_rows.append({"month": month, "loss": loss, "samples": samples})
            print(json.dumps({"epoch": epoch, **month_rows[-1]}), flush=True)
            del dataset
            gc.collect()
        validation = make_dataset(
            by_month[VALIDATION_MONTH],
            horizon=args.horizon,
            context=args.context,
            sample_every=args.sample_every,
            maximum_samples=args.evaluation_samples,
        )
        validation_metrics, _ = evaluate(
            model, validation, device, args.batch_size
        )
        row = {
            "epoch": epoch,
            "train": month_rows,
            "validation": validation_metrics,
        }
        history.append(row)
        print(json.dumps({"epoch": epoch, "validation": validation_metrics}), flush=True)
        selection_value = float(
            validation_metrics["centered_curve_mae_usd"]
            if args.loss_mode == "horizon_normalized_shape_mse"
            else validation_metrics["mae_usd"]
        )
        if selection_value < best_mae:
            best_mae = selection_value
            torch.save(model.state_dict(), OUTPUT / "model.pt")
        del validation
        gc.collect()

    model.load_state_dict(
        torch.load(OUTPUT / "model.pt", map_location=device, weights_only=True)
    )
    validation = make_dataset(
        by_month[VALIDATION_MONTH],
        horizon=args.horizon,
        context=args.context,
        sample_every=args.sample_every,
        maximum_samples=args.evaluation_samples,
    )
    test = make_dataset(
        by_month[TEST_MONTH],
        horizon=args.horizon,
        context=args.context,
        sample_every=args.sample_every,
        maximum_samples=args.evaluation_samples,
    )
    validation_metrics, _ = evaluate(model, validation, device, args.batch_size)
    test_metrics, examples = evaluate(
        model, test, device, args.batch_size, keep_examples=True
    )
    assert examples is not None
    plot_examples(examples, args.horizon)
    report = {
        "status": "first_gpu_baseline_not_trading_policy",
        "model": "encoder-only Transformer reproducing full forward PnL surface",
        "target": "unsmoothed F[t,h,d] for every h=1..H and long/short",
        "execution_proxy": (
            "reconstructed Databento GC BBO with 0.01-lot/1oz price-dependent "
            "cTrader commission; not full historical cTrader XAUUSD BBO"
        ),
        "input": (
            "120 causal seconds of 54 book/order-flow/all-trade-VWAP features "
            "plus complete current backward PnL surface"
        ),
        "split": {
            "train": "2025-10 through 2026-05",
            "validation": "2026-06",
            "test": "2026-07",
        },
        "config": vars(args),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "device": torch.cuda.get_device_name(0),
        "loss": (
            "per-horizon normalized MSE(raw curve) + per-sample normalized centered-shape MSE"
            if args.loss_mode == "horizon_normalized_shape_mse"
            else (
                "per-horizon normalized MSE(raw curve) + 0.10 * normalized MSE(first difference)"
                if args.loss_mode == "horizon_normalized_mse"
                else "SmoothL1(raw curve) + 0.15 * SmoothL1(first difference)"
            )
        ),
        "target_smoothing": "none",
        "scale_samples": scale_samples,
        "history": history,
        "validation": validation_metrics,
        "test": test_metrics,
        "plot": PLOT.relative_to(ROOT).as_posix(),
    }
    (OUTPUT / "metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in report.items() if key != "history"}, indent=2))


if __name__ == "__main__":
    main()
