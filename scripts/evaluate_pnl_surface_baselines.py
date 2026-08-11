from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np

from train_pnl_surface_transformer import (
    FEATURES,
    ROOT,
    TEST_MONTH,
    TRAIN_END,
    VALIDATION_MONTH,
    make_dataset,
    month_from_path,
    sustainable_components,
)


MODEL_METRICS = ROOT / "artifacts/models/pnl_surface_transformer_v1/metrics.json"
OUTPUT = ROOT / "artifacts/reports/pnl_surface_baselines.json"


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    error = prediction - target
    pred_area, _, _ = sustainable_components(prediction)
    true_area, _, _ = sustainable_components(target)
    pred_centered = prediction - prediction.mean(axis=1, keepdims=True)
    true_centered = target - target.mean(axis=1, keepdims=True)
    numerator = (pred_centered * true_centered).sum(axis=1)
    denominator = np.sqrt(
        (pred_centered**2).sum(axis=1) * (true_centered**2).sum(axis=1)
    )
    curve_correlation = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator > 0,
    )
    return {
        "mae_usd": float(np.abs(error).mean()),
        "rmse_usd": float(np.sqrt((error**2).mean())),
        "flat_correlation": correlation(prediction, target),
        "median_curve_correlation": float(np.median(curve_correlation)),
        "mean_curve_correlation": float(np.mean(curve_correlation)),
        "centered_curve_mae_usd": float(
            np.abs(pred_centered - true_centered).mean()
        ),
        "positive_sign_accuracy_pct": float(
            ((prediction > 0) == (target > 0)).mean() * 100
        ),
        "sustainable_best_direction_accuracy_pct": float(
            (np.argmax(pred_area, axis=1) == np.argmax(true_area, axis=1)).mean()
            * 100
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-metrics", type=Path, default=MODEL_METRICS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    files = sorted(FEATURES.glob("*.cadence.bin.zst"))
    by_month = {month_from_path(path): path for path in files}
    target_sum = np.zeros((120, 2), dtype=np.float64)
    count = 0
    for month in sorted(month for month in by_month if month <= TRAIN_END):
        dataset = make_dataset(
            by_month[month],
            horizon=120,
            context=120,
            sample_every=5,
            maximum_samples=12_000,
        )
        target_sum += dataset.forward.sum(axis=0)
        count += len(dataset)
        del dataset
        gc.collect()
    train_mean = (target_sum / count).astype(np.float32)
    transformer = json.loads(args.model_metrics.read_text(encoding="utf-8"))
    report: dict[str, object] = {
        "train_mean_samples": count,
        "note": "All baselines use identical surfaces and evaluation timestamps.",
        "splits": {},
    }
    for name, month in (("validation", VALIDATION_MONTH), ("test", TEST_MONTH)):
        dataset = make_dataset(
            by_month[month],
            horizon=120,
            context=120,
            sample_every=5,
            maximum_samples=20_000,
        )
        target = dataset.forward
        predictions = {
            "zero": np.zeros_like(target),
            "train_mean_curve": np.broadcast_to(train_mean, target.shape),
            "backward_momentum": dataset.backward,
            "backward_direction_swap": dataset.backward[:, :, ::-1],
        }
        split = {
            key: metrics(value, target) for key, value in predictions.items()
        }
        split["transformer"] = {
            key: transformer[name][key]
            for key in (
                "mae_usd",
                "rmse_usd",
                "flat_correlation",
                "median_curve_correlation",
                "mean_curve_correlation",
                "centered_curve_mae_usd",
                "positive_sign_accuracy_pct",
                "sustainable_best_direction_accuracy_pct",
            )
            if key in transformer[name]
        }
        report["splits"][name] = split
        del dataset
        gc.collect()
    report["decision"] = (
        "Transformer must beat zero/train-mean on MAE and backward baselines on "
        "curve/direction metrics before any trading simulation."
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
