from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from gc_mbo.fifo_horizon import load_fifo_horizon


FEATURES = Path("artifacts/features")
OUT = Path("artifacts/reports/fill_conditional_poc")
INNER_MONTHS = [202601, 202602, 202603, 202604, 202605]
DEV_MONTHS = [202606, 202607]
LATENCIES_MS = [50, 100, 250, 500]
TTL_NS = 500_000_000
PRICE_SCALE = 1e9
MULTIPLIER = 100.0
COST = 5.0
HORIZONS_NS = np.array(
    [50_000_000, 100_000_000, 250_000_000, 500_000_000, 1_000_000_000, 2_000_000_000,
     5_000_000_000, 10_000_000_000, 30_000_000_000, 60_000_000_000, 120_000_000_000,
     300_000_000_000, 600_000_000_000, 1_800_000_000_000],
    dtype=np.int64,
)
THRESHOLD_QUANTILES = [0.90, 0.95, 0.975, 0.99, 0.995]


def labels(month: int, latency_ms: int) -> np.ndarray:
    all_rows, _, _ = load_fifo_horizon(FEATURES / f"fifo_horizon_conservative_{month}.labels.bin.zst")
    return all_rows[all_rows["latency_ms"] == latency_ms]


def markout_valid(rows: np.ndarray, side: int, horizon: int) -> np.ndarray:
    field = "bid_markout_valid_mask" if side > 0 else "ask_markout_valid_mask"
    return (rows[field] & np.uint16(1 << horizon)) != 0


def load_predictions(scheme: str, month: int, latency_ms: int) -> pd.DataFrame:
    return pd.read_parquet(OUT / f"predictions_{scheme}_{month}_L{latency_ms}.parquet")


def executable_net(rows: np.ndarray, index: int, side: int, horizon: int) -> tuple[float, int, int]:
    entry = int(rows["bid_price_px"][index] if side > 0 else rows["ask_price_px"][index])
    if side > 0:
        exit_raw = int(rows["bid_markout_bid_px"][index, horizon])
        gross = (exit_raw - entry) / PRICE_SCALE * MULTIPLIER
    else:
        exit_raw = int(rows["ask_markout_ask_px"][index, horizon])
        gross = (entry - exit_raw) / PRICE_SCALE * MULTIPLIER
    return float(gross - COST), entry, exit_raw


def grid_excursion(rows: np.ndarray, index: int, side: int, entry: int, exit_horizon: int) -> tuple[float, float]:
    field = "bid_markout_valid_mask" if side > 0 else "ask_markout_valid_mask"
    mask = int(rows[field][index])
    values: list[float] = []
    for horizon in range(exit_horizon + 1):
        if mask & (1 << horizon):
            exit_raw = int(rows["bid_markout_bid_px"][index, horizon] if side > 0 else rows["ask_markout_ask_px"][index, horizon])
            gross = (exit_raw - entry if side > 0 else entry - exit_raw) / PRICE_SCALE * MULTIPLIER
            values.append(float(gross))
    return (max(values), min(values)) if values else (float("nan"), float("nan"))


def simulate_month(prediction: pd.DataFrame, rows: np.ndarray, threshold: float) -> tuple[pd.DataFrame, dict[str, int]]:
    if len(prediction) != len(rows):
        raise RuntimeError("prediction/label mismatch")
    next_free = 0
    attempts = no_fills = forced_early = invalid_entries = 0
    records: list[dict[str, object]] = []
    for item in prediction.itertuples(index=False):
        if not np.isfinite(item.predicted_attempt_ev_usd) or item.predicted_attempt_ev_usd < threshold:
            continue
        index = int(item.sample_index)
        if int(rows["entry_valid"][index]) == 0:
            invalid_entries += 1
            continue
        arrival = int(rows["arrival_ts"][index])
        if arrival < next_free:
            continue
        attempts += 1
        side = int(item.side)
        desired_horizon = int(item.horizon_index)
        fill = int(rows["bid_fill_ts"][index] if side > 0 else rows["ask_fill_ts"][index])
        cancel_ack = arrival + TTL_NS + int(item.latency_ms) * 1_000_000
        if fill == 0 or fill > cancel_ack:
            no_fills += 1
            next_free = cancel_ack
            continue

        actual_horizon = desired_horizon
        if not bool(markout_valid(rows, side, desired_horizon)[index]):
            valid = [h for h in range(desired_horizon, -1, -1) if bool(markout_valid(rows, side, h)[index])]
            if valid:
                actual_horizon = valid[0]
                forced_early += 1
            else:
                # Conservative immediate flat close: only commission is charged.
                actual_horizon = -1
                forced_early += 1
        if actual_horizon >= 0:
            net, entry, exit_raw = executable_net(rows, index, side, actual_horizon)
            exit_ts = fill + int(HORIZONS_NS[actual_horizon])
            grid_mfe, grid_mae = grid_excursion(rows, index, side, entry, actual_horizon)
        else:
            entry = int(rows["bid_price_px"][index] if side > 0 else rows["ask_price_px"][index])
            exit_raw = entry
            net = -COST
            exit_ts = fill
            grid_mfe = grid_mae = 0.0
        next_free = exit_ts
        day = pd.Timestamp(fill, unit="ns", tz="UTC").strftime("%Y-%m-%d")
        week = pd.Timestamp(fill, unit="ns", tz="UTC").strftime("%G-W%V")
        records.append(
            {
                "scheme": item.scheme,
                "month": int(item.month),
                "latency_ms": int(item.latency_ms),
                "sample_index": index,
                "signal_ts": int(item.signal_ts),
                "arrival_ts": arrival,
                "cancel_ack_ts": cancel_ack,
                "fill_ts": fill,
                "exit_ts": exit_ts,
                "side": side,
                "side_name": "long" if side > 0 else "short",
                "desired_horizon_s": int(item.horizon_s),
                "actual_horizon_s": 0 if actual_horizon < 0 else float(HORIZONS_NS[actual_horizon] / 1e9),
                "predicted_fill_probability": float(item.predicted_fill_probability),
                "predicted_conditional_net_usd": float(item.predicted_conditional_net_usd),
                "predicted_attempt_ev_usd": float(item.predicted_attempt_ev_usd),
                "entry_raw": entry,
                "entry_price": entry / PRICE_SCALE,
                "exit_raw": exit_raw,
                "exit_price": exit_raw / PRICE_SCALE,
                "gross_usd": net + COST,
                "net_usd": net,
                "grid_mfe_usd": grid_mfe,
                "grid_mae_usd": grid_mae,
                "forced_early": int(actual_horizon != desired_horizon),
                "day": day,
                "week": week,
            }
        )
    return pd.DataFrame(records), {
        "attempts": attempts,
        "no_fills": no_fills,
        "forced_early": forced_early,
        "invalid_entries": invalid_entries,
    }


def simulate(
    scheme: str, months: list[int], latency_ms: int, threshold: float
) -> tuple[pd.DataFrame, dict[str, int]]:
    ledgers: list[pd.DataFrame] = []
    counters = {"attempts": 0, "no_fills": 0, "forced_early": 0, "invalid_entries": 0}
    for month in months:
        prediction = load_predictions(scheme, month, latency_ms)
        ledger, month_counts = simulate_month(prediction, labels(month, latency_ms), threshold)
        if len(ledger):
            ledgers.append(ledger)
        for key, value in month_counts.items():
            counters[key] += value
    return (pd.concat(ledgers, ignore_index=True) if ledgers else pd.DataFrame()), counters


def weekly_block_lcb(ledger: pd.DataFrame, seed: int) -> tuple[float, float, int, int]:
    if len(ledger) == 0:
        return float("nan"), float("nan"), 0, 0
    weekly = ledger.groupby("week").net_usd.agg(["sum", "size"])
    if len(weekly) < 8 or int(weekly["size"].sum()) < 50:
        return float("nan"), float(ledger.net_usd.mean()), len(weekly), len(ledger)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(weekly), size=(10_000, len(weekly)))
    sums = weekly["sum"].to_numpy()[indices].sum(axis=1)
    counts = weekly["size"].to_numpy()[indices].sum(axis=1)
    ev = sums / np.maximum(counts, 1)
    # 99% one-sided lower bound: conservative for five candidate thresholds.
    return float(np.quantile(ev, 0.01)), float(ledger.net_usd.mean()), len(weekly), len(ledger)


def threshold_grid(predictions: pd.DataFrame) -> list[tuple[float, float]]:
    finite = predictions.loc[np.isfinite(predictions.predicted_attempt_ev_usd), "predicted_attempt_ev_usd"].to_numpy()
    if len(finite) == 0:
        return []
    values = np.quantile(finite, THRESHOLD_QUANTILES)
    return [(quantile, float(value)) for quantile, value in zip(THRESHOLD_QUANTILES, values)]


def calibration(months: list[int]) -> tuple[pd.DataFrame, dict[str, object]]:
    predictions = pd.concat([load_predictions("walk_forward", month, 50) for month in months], ignore_index=True)
    rows: list[dict[str, object]] = []
    for rank, (quantile, threshold) in enumerate(threshold_grid(predictions)):
        ledger, counters = simulate("walk_forward", months, 50, threshold)
        lcb, ev, weeks, trades = weekly_block_lcb(ledger, 9200 + rank)
        rows.append(
            {
                "history_months": ",".join(str(month) for month in months),
                "quantile": quantile,
                "threshold_attempt_ev_usd": threshold,
                "weekly_block_lcb99_conditional_ev_usd": lcb,
                "realized_conditional_ev_usd": ev,
                "weeks": weeks,
                "trades": trades,
                "net_sum_usd": float(ledger.net_usd.sum()) if len(ledger) else 0.0,
                **counters,
            }
        )
    frame = pd.DataFrame(rows)
    eligible = frame[
        frame.weekly_block_lcb99_conditional_ev_usd.notna()
        & (frame.weekly_block_lcb99_conditional_ev_usd > 0)
    ]
    if len(eligible):
        best = eligible.sort_values(
            ["weekly_block_lcb99_conditional_ev_usd", "trades"], ascending=[False, False]
        ).iloc[0]
        decision = {
            "action": "trade",
            "threshold_attempt_ev_usd": float(best.threshold_attempt_ev_usd),
            "quantile": float(best.quantile),
            "lcb99": float(best.weekly_block_lcb99_conditional_ev_usd),
        }
    else:
        decision = {"action": "no_trade", "threshold_attempt_ev_usd": None, "quantile": None, "lcb99": 0.0}
    return frame, decision


def main() -> None:
    OUT.mkdir(exist_ok=True)
    all_calibration: list[pd.DataFrame] = []
    nested_rows: list[dict[str, object]] = []
    for eval_month in INNER_MONTHS[2:]:
        history = [month for month in INNER_MONTHS if month < eval_month]
        frame, decision = calibration(history)
        frame.insert(0, "outer_eval_month", eval_month)
        all_calibration.append(frame)
        if decision["action"] == "trade":
            ledger, counters = simulate("walk_forward", [eval_month], 50, float(decision["threshold_attempt_ev_usd"]))
            net = float(ledger.net_usd.sum()) if len(ledger) else 0.0
            trades = len(ledger)
        else:
            counters = {"attempts": 0, "no_fills": 0, "forced_early": 0, "invalid_entries": 0}
            net = 0.0
            trades = 0
        nested_rows.append(
            {
                "eval_month": eval_month,
                "history_months": ",".join(str(month) for month in history),
                **decision,
                "eval_trades": trades,
                "eval_net_usd": net,
                **counters,
            }
        )

    final_calibration, final_decision = calibration(INNER_MONTHS)
    final_calibration.insert(0, "outer_eval_month", 0)
    all_calibration.append(final_calibration)
    pd.concat(all_calibration, ignore_index=True).to_csv(OUT / "threshold_calibration.csv", index=False)
    pd.DataFrame(nested_rows).to_csv(OUT / "nested_walk_forward.csv", index=False)

    if len(final_calibration):
        exploratory = final_calibration.sort_values(
            ["weekly_block_lcb99_conditional_ev_usd", "trades"], ascending=[False, False], na_position="last"
        ).iloc[0]
        exploratory_threshold = float(exploratory.threshold_attempt_ev_usd)
    else:
        exploratory_threshold = float("inf")

    counterfactual_ledgers: list[pd.DataFrame] = []
    summary_rows: list[dict[str, object]] = []
    for latency_ms in LATENCIES_MS:
        for month in DEV_MONTHS:
            ledger, counters = simulate("frozen", [month], latency_ms, exploratory_threshold)
            if len(ledger):
                ledger["group_id"] = f"exploratory_{month}_L{latency_ms}"
                counterfactual_ledgers.append(ledger)
                daily = ledger.groupby("day").net_usd.sum()
                total = float(ledger.net_usd.sum())
                top5 = float(daily.nlargest(5).sum() / total) if total > 0 else float("nan")
                equity = ledger.net_usd.cumsum().to_numpy()
                peak = np.maximum.accumulate(np.r_[0.0, equity])[1:]
                dd = float((equity - peak).min())
                positive_days = float((daily > 0).mean())
            else:
                total = 0.0; top5 = float("nan"); dd = 0.0; positive_days = float("nan")
            summary_rows.append(
                {
                    "policy": "exploratory_best_nonzero_lcb",
                    "month": month,
                    "latency_ms": latency_ms,
                    "threshold_attempt_ev_usd": exploratory_threshold,
                    "trades": len(ledger),
                    "net_sum_usd": total,
                    "closed_drawdown_usd": dd,
                    "positive_day_rate": positive_days,
                    "top5_day_profit_share": top5,
                    **counters,
                }
            )

    counterfactual = pd.concat(counterfactual_ledgers, ignore_index=True) if counterfactual_ledgers else pd.DataFrame()
    counterfactual.to_csv(OUT / "exploratory_counterfactual_ledger.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(OUT / "exploratory_counterfactual_summary_pre_mtm.csv", index=False)
    if len(counterfactual):
        for month, block in counterfactual.groupby("month"):
            block[["group_id", "fill_ts", "exit_ts", "side", "entry_raw", "net_usd"]].to_csv(
                OUT / f"mtm_ledger_{int(month)}.csv", index=False
            )
        daily = counterfactual.groupby(["month", "latency_ms", "day"], as_index=False).agg(
            trades=("net_usd", "size"), net_usd=("net_usd", "sum")
        )
        daily.to_csv(OUT / "daily_pnl.csv", index=False)
        direction = counterfactual.groupby(["month", "latency_ms", "side_name"], as_index=False).agg(
            trades=("net_usd", "size"), net_usd=("net_usd", "sum"), ev_usd=("net_usd", "mean")
        )
        direction.to_csv(OUT / "direction_breakdown.csv", index=False)

    decision_payload = {
        "primary_policy": final_decision,
        "no_trade_baseline_lcb": 0.0,
        "exploratory_threshold_attempt_ev_usd": exploratory_threshold,
        "threshold_source": "walk-forward January-May, latency 50ms",
        "development_months": DEV_MONTHS,
        "untouched_test": None,
    }
    (OUT / "decision.json").write_text(json.dumps(decision_payload, indent=2), encoding="utf-8")
    print(json.dumps(decision_payload, indent=2))
    print(pd.DataFrame(summary_rows).to_string(index=False))


if __name__ == "__main__":
    main()
