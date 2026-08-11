from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import xgboost as xgb

from walk_forward_consensus import FOLDS, first_crossings, load_month, m1_horizon_pnl, stats


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/models/walk_forward_consensus_v1"
OUTPUT = ROOT / "artifacts/models/walk_forward_xgb_wait30_v1"
WAIT_SECONDS = 30.0
EXIT_SECONDS = 60


def select(data, score: np.ndarray, threshold: float, mask: np.ndarray) -> np.ndarray:
    # first_crossings consumes the episode. An early crossing is removed after
    # selection, so the strategy cannot reconsider the same episode later.
    first = first_crossings(
        data,
        score,
        threshold,
        mask & (data.direction == 1),
    )
    eligible = first[data.wait[first] >= WAIT_SECONDS]
    kept: list[int] = []
    position_exit = -1
    for index in eligible:
        entry = int(data.ts[index])
        if entry < position_exit:
            continue
        kept.append(int(index))
        position_exit = entry + EXIT_SECONDS * 1_000_000_000
    return np.asarray(kept, dtype=np.int64)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fold_reports = []
    frames = []
    for _, validation_month, test_month in FOLDS:
        fold_dir = BASE / f"test_{test_month}"
        trained = json.loads((fold_dir / "metrics.json").read_text(encoding="utf-8"))
        threshold = float(trained["thresholds"][0])
        model = xgb.Booster()
        model.load_model(fold_dir / "xgb.ubj")
        validation = load_month(validation_month)
        test = load_month(test_month)
        val_score = model.inplace_predict(validation.static)
        test_score = model.inplace_predict(test.static)
        month_start = np.datetime64(
            f"{validation_month // 100:04d}-{validation_month % 100:02d}-01", "ns"
        ).astype(np.int64)
        calibration = validation.ts < month_start + 15 * 86_400_000_000_000
        selections = {
            "calibration": (validation, val_score, calibration),
            "confirmation": (validation, val_score, ~calibration),
            "test": (test, test_score, np.ones(len(test.ts), dtype=bool)),
        }
        report = {
            "validation_month": validation_month,
            "test_month": test_month,
            "xgb_threshold": threshold,
        }
        for split, (data, scores, mask) in selections.items():
            chosen = select(data, scores, threshold, mask)
            pnl = m1_horizon_pnl(data, EXIT_SECONDS)
            report[split] = stats(pnl[chosen])
            if split == "test":
                frames.append(
                    pl.DataFrame(
                        {
                            "split": [f"test_{test_month}"] * len(chosen),
                            "entry_ts": data.ts[chosen],
                            "exit_ts": data.ts[chosen]
                            + EXIT_SECONDS * 1_000_000_000,
                            "direction": data.direction[chosen],
                            "episode": data.episode[chosen],
                            "armed_wait_seconds": data.wait[chosen],
                            "xgb_score": scores[chosen],
                            "m1_60s_proxy_pnl_usd": pnl[chosen],
                        }
                    )
                )
        fold_reports.append(report)

    trades = pl.concat(frames).sort("entry_ts")
    trades.write_parquet(OUTPUT / "test_proxy_trades.parquet")
    overall = stats(trades["m1_60s_proxy_pnl_usd"].to_numpy())
    result = {
        "warning": (
            "Walk-forward M1 proxy only. It includes a fixed $0.30 cost but not "
            "historical variable cTrader spread; do not compare it directly with exact BBO PnL."
        ),
        "policy": {
            "model": "fold-local XGBoost",
            "long_only": True,
            "minimum_armed_wait_seconds": WAIT_SECONDS,
            "consume_early_episode": True,
            "exit_seconds": EXIT_SECONDS,
            "one_position_no_overlap": True,
        },
        "overall_test_proxy": overall,
        "folds": fold_reports,
    }
    (OUTPUT / "metrics.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
