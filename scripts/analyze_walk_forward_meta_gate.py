from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from walk_forward_consensus import FOLDS, load_month, m1_horizon_pnl, stats


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/models/walk_forward_consensus_v1"
VOTE8 = ROOT / "artifacts/models/walk_forward_lstm_seed_sweep_v1/vote8_exact_trades.parquet"
OUTPUT = ROOT / "artifacts/models/walk_forward_meta_gate_v1"


def lookup_indices(data, rows: pl.DataFrame) -> np.ndarray:
    lookup = {
        (int(ts), int(episode)): index
        for index, (ts, episode) in enumerate(zip(data.ts, data.episode))
    }
    return np.asarray(
        [lookup[(int(row["entry_ts"]), int(row["episode"]))] for row in rows.iter_rows(named=True)],
        dtype=np.int64,
    )


def features(data, indices: np.ndarray) -> np.ndarray:
    ts = data.ts[indices].astype(np.int64)
    hour = (ts // 3_600_000_000_000) % 24
    minute = (ts // 60_000_000_000) % 60
    phase = 2.0 * np.pi * (hour * 60 + minute) / (24 * 60)
    extras = np.column_stack(
        [
            data.wait[indices],
            data.retrace[indices],
            np.sin(phase),
            np.cos(phase),
        ]
    ).astype(np.float32)
    return np.column_stack([data.static[indices], extras])


def exact_summary(frame: pl.DataFrame) -> dict:
    return stats(frame["ctrader_net_pnl_usd"].to_numpy())


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    exact = pl.read_parquet(VOTE8).sort("entry_ts")
    methods: dict[str, list[pl.DataFrame]] = {
        "ridge": [],
        "ridge_min30": [],
        "logistic": [],
        "logistic_min30": [],
    }
    diagnostics = []

    for _, validation_month, test_month in FOLDS:
        validation = load_month(validation_month)
        test = load_month(test_month)
        base = pl.read_parquet(BASE / f"test_{test_month}/selected_trades.parquet")
        train_rows = base.filter(pl.col("split").is_in(["calibration", "confirmation"]))
        train_indices = lookup_indices(validation, train_rows)
        test_rows = exact.filter(pl.col("split") == f"test_{test_month}")
        test_indices = lookup_indices(test, test_rows)
        train_x = features(validation, train_indices)
        test_x = features(test, test_indices)
        train_y = m1_horizon_pnl(validation, 60)[train_indices].astype(np.float64)

        ridge = make_pipeline(StandardScaler(), Ridge(alpha=100.0))
        ridge.fit(train_x, np.clip(train_y, -8.0, 8.0))
        ridge_score = ridge.predict(test_x)
        logistic = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.1, class_weight="balanced", max_iter=2_000),
        )
        logistic.fit(train_x, train_y > 0)
        logistic_score = logistic.predict_proba(test_x)[:, 1] - 0.5

        fold_diag = {
            "test_month": test_month,
            "meta_train_trades": len(train_y),
            "meta_train_proxy_pnl_usd": float(train_y.sum()),
            "ungated": exact_summary(test_rows),
        }
        for name, score in (("ridge", ridge_score), ("logistic", logistic_score)):
            selected = test_rows.filter(pl.Series("selected", score > 0))
            selected = selected.with_columns(pl.Series("meta_score", score[score > 0]))
            methods[name].append(selected)
            methods[f"{name}_min30"].append(
                selected if len(train_y) >= 30 else selected.head(0)
            )
            fold_diag[name] = exact_summary(selected)
            fold_diag[f"{name}_min30"] = exact_summary(
                selected if len(train_y) >= 30 else selected.head(0)
            )
        diagnostics.append(fold_diag)

    summaries = {}
    for name, frames in methods.items():
        combined = pl.concat(frames).sort("entry_ts")
        combined.write_parquet(OUTPUT / f"{name}_exact_trades.parquet")
        summaries[name] = exact_summary(combined)
        summaries[name]["positive_test_months"] = sum(
            frame.height > 0 and float(frame["ctrader_net_pnl_usd"].sum()) > 0
            for frame in frames
        )

    result = {
        "warning": (
            "Experimental nested meta-gate. Trained only on each fold's validation "
            "3/3-consensus candidates and tested on unseen 8/8 exact candidates. "
            "Not eligible for live selection without a new lock-box month."
        ),
        "fixed_models": {
            "ridge_alpha": 100.0,
            "logistic_C": 0.1,
            "threshold": 0.0,
            "minimum_meta_training_samples_variant": 30,
        },
        "overall_exact": summaries,
        "folds": diagnostics,
    }
    (OUTPUT / "metrics.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
