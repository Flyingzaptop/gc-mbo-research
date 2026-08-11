from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import xgboost as xgb

from gc_mbo.binary import load_cadence
from gc_mbo.dataset import NS_SECOND, PRICE_SCALE
from gc_mbo.mbo_lines import TICK_SIZE
from gc_mbo.state_transition import build_state_series


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "artifacts/features"
REPORT_JSON = ROOT / "artifacts/reports/incoming_trade_price_quantiles.json"
REPORT_MD = ROOT / "artifacts/reports/incoming_trade_price_quantiles.md"
MONTHS = (202606, 202607)
HORIZONS = (10, 30, 60)
QUANTILES = np.asarray([0.1, 0.5, 0.9])


def cadence_path(month: int) -> Path:
    paths = list(FEATURES.glob(f"*{month}01-*.cadence.bin.zst"))
    if len(paths) != 1:
        raise RuntimeError(paths)
    return paths[0]


def dataset(month: int, horizon: int):
    cache = np.load(FEATURES / f"fourth_competing_risks_{month}.npz")
    rows = load_cadence(cadence_path(month))
    series = build_state_series(rows)
    cadence_index, first = np.unique(cache["cadence_index"], return_index=True)
    future = cadence_index + horizon
    inside = future < len(rows)
    cadence_index, future, first = cadence_index[inside], future[inside], first[inside]
    continuous = (
        (rows["symbol"][future] == rows["symbol"][cadence_index])
        & (rows["ts"][future].astype(np.int64) - rows["ts"][cadence_index].astype(np.int64) == horizon * NS_SECOND)
    )
    cadence_index, future, first = cadence_index[continuous], future[continuous], first[continuous]
    volume_prefix = np.r_[0.0, np.cumsum(series.trade_volume, dtype=np.float64)]
    notional_prefix = np.r_[0.0, np.cumsum(series.trade_notional, dtype=np.float64)]
    volume = volume_prefix[future + 1] - volume_prefix[cadence_index + 1]
    notional = notional_prefix[future + 1] - notional_prefix[cadence_index + 1]
    traded = volume > 0
    incoming = np.divide(notional[traded], volume[traded]) / PRICE_SCALE
    target = (incoming - series.mid[cadence_index[traded]]) / TICK_SIZE
    return cache["X"][first[traded], :37], target.astype(np.float32)


def main():
    result = {"design": {"train": 202606, "validation": 202607, "quantiles": QUANTILES.tolist(), "target": "future incoming trade VWAP minus current mid, GC ticks"}, "horizons": {}}
    for horizon in HORIZONS:
        X_train, y_train = dataset(202606, horizon)
        X_valid, y_valid = dataset(202607, horizon)
        if len(y_train) > 400_000:
            rng = np.random.default_rng(20260806 + horizon)
            keep = np.sort(rng.choice(len(y_train), 400_000, replace=False))
            X_train, y_train = X_train[keep], y_train[keep]
        model = xgb.XGBRegressor(
            objective="reg:quantileerror", quantile_alpha=QUANTILES,
            n_estimators=220, max_depth=7, learning_rate=0.045, subsample=0.8,
            colsample_bytree=0.8, reg_lambda=4.0, tree_method="hist", device="cuda",
            n_jobs=4, random_state=20260806 + horizon,
        )
        model.fit(X_train, y_train, verbose=False)
        prediction = model.predict(X_valid)
        lower, median, upper = prediction.T
        result["horizons"][f"{horizon}s"] = {
            "train_samples": int(len(y_train)), "validation_samples": int(len(y_valid)),
            "baseline_current_mid_mae_ticks": float(np.mean(np.abs(y_valid))),
            "p50_mae_ticks": float(np.mean(np.abs(median - y_valid))),
            "p50_bias_ticks": float(np.mean(median - y_valid)),
            "p10_p90_coverage_pct": float(100 * np.mean((y_valid >= lower) & (y_valid <= upper))),
            "p10_p90_mean_width_ticks": float(np.mean(upper - lower)),
        }
    REPORT_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    lines = ["# Incoming trade-price quantiles", "", "June train; July validation. Target: volume-weighted average price of trades arriving over the next horizon, expressed relative to current mid in GC ticks.", "", "| Horizon | Samples | Current-mid MAE | Model P50 MAE | Bias | P10–P90 coverage | Width |", "|---:|---:|---:|---:|---:|---:|---:|"]
    for horizon, item in result["horizons"].items():
        lines.append(f"| {horizon} | {item['validation_samples']:,} | {item['baseline_current_mid_mae_ticks']:.3f}t | {item['p50_mae_ticks']:.3f}t | {item['p50_bias_ticks']:+.3f}t | {item['p10_p90_coverage_pct']:.2f}% | {item['p10_p90_mean_width_ticks']:.3f}t |")
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
