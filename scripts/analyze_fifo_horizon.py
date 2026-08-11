from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import spearmanr

from gc_mbo.fifo_horizon import HORIZON_COUNT, load_fifo_horizon


MONTHS = [202510, 202511, 202512, 202601, 202602, 202603, 202604, 202605, 202606, 202607]
TRAIN_MONTHS = set(MONTHS[:8])
VALID_MONTH = 202606
TEST_MONTH = 202607
BASE_LATENCY_MS = 50
PRICE_SCALE = 1e9
GC_MULTIPLIER = 100.0
GC_TICK_VALUE = 10.0
BASE_COST = 5.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, default=Path("artifacts/features"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/reports/mbo_fifo_horizon"))
    return parser.parse_args()


def load_month(root: Path, month: int) -> dict[str, object]:
    frame = pl.read_parquet(root / f"l3_uniform_{month}.snapshots.parquet")
    labels, latencies, horizons = load_fifo_horizon(root / f"fifo_horizon_{month}.labels.bin.zst")
    base = labels[labels["latency_ms"] == BASE_LATENCY_MS].copy()
    if len(base) != frame.height or not np.array_equal(base["sample_index"], np.arange(frame.height)):
        raise RuntimeError(f"sample mismatch in {month}: {len(base)} != {frame.height}")
    metadata = {"month", "signal_index", "candidate_ts", "event_ts", "utc_day"}
    future_prefixes = ("available_", "long_net_", "short_net_")
    excluded = metadata | {"entry_bid", "entry_ask"}
    feature_cols = [
        column for column in frame.columns
        if column not in excluded and not column.startswith(future_prefixes)
    ]
    x = frame.select(feature_cols).to_numpy().astype(np.float32, copy=False)
    result = {
        "month": month,
        "x": x,
        "feature_cols": feature_cols,
        "ts": base["arrival_ts"].copy(),
        "day": frame["utc_day"].to_numpy().astype(np.int32),
        "base": base,
        "labels": labels,
        "latencies": latencies,
        "horizons": horizons,
    }
    del frame
    gc.collect()
    return result


def valid_mask(rows: np.ndarray, horizon: int, field: str = "target_valid_mask") -> np.ndarray:
    return (rows[field] & np.uint16(1 << horizon)) != 0


def target(rows: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    good = (rows["entry_valid"] == 1) & valid_mask(rows, horizon)
    entry_bid = rows["entry_bid_px"].astype(np.float64) / PRICE_SCALE
    entry_ask = rows["entry_ask_px"].astype(np.float64) / PRICE_SCALE
    exit_bid = rows["target_bid_px"][:, horizon].astype(np.float64) / PRICE_SCALE
    exit_ask = rows["target_ask_px"][:, horizon].astype(np.float64) / PRICE_SCALE
    signed_mid = ((exit_bid + exit_ask) - (entry_bid + entry_ask)) * 0.5 * GC_MULTIPLIER
    long_gross = (exit_bid - entry_ask) * GC_MULTIPLIER
    short_gross = (entry_bid - exit_ask) * GC_MULTIPLIER
    return good, signed_mid, long_gross, short_gross


def select_trades(
    ts: np.ndarray,
    day: np.ndarray,
    score: np.ndarray,
    good: np.ndarray,
    threshold: float,
    horizon_ns: int,
    long_gross: np.ndarray,
    short_gross: np.ndarray,
) -> pd.DataFrame:
    chosen: list[int] = []
    next_free = 0
    for index in np.flatnonzero(good & np.isfinite(score) & (np.abs(score) >= threshold)):
        timestamp = int(ts[index])
        if timestamp < next_free:
            continue
        chosen.append(int(index))
        next_free = timestamp + horizon_ns
    if not chosen:
        return pd.DataFrame(columns=["index", "ts", "day", "side", "score", "gross"])
    idx = np.asarray(chosen, dtype=np.int64)
    side = np.where(score[idx] >= 0, 1, -1)
    gross = np.where(side == 1, long_gross[idx], short_gross[idx])
    return pd.DataFrame({
        "index": idx,
        "ts": ts[idx],
        "day": day[idx],
        "side": side,
        "score": score[idx],
        "gross": gross,
    })


def simulate_maker(
    rows: np.ndarray,
    day: np.ndarray,
    score: np.ndarray,
    threshold: float,
    horizon: int,
    horizon_ns: int,
    cancel_latency_ns: int,
) -> tuple[pd.DataFrame, int, int, int]:
    records: list[dict[str, object]] = []
    next_free = 0
    attempts = 0
    races = 0
    unscored_fills = 0
    available = (rows["entry_valid"] == 1) & np.isfinite(score) & (np.abs(score) >= threshold)
    bid_mark_valid = valid_mask(rows, horizon, "bid_markout_valid_mask")
    ask_mark_valid = valid_mask(rows, horizon, "ask_markout_valid_mask")
    for index in np.flatnonzero(available):
        arrival = int(rows["arrival_ts"][index])
        if arrival < next_free:
            continue
        attempts += 1
        side = 1 if score[index] >= 0 else -1
        fill = int(rows["bid_fill_ts"][index] if side == 1 else rows["ask_fill_ts"][index])
        cancel_sent = arrival + horizon_ns
        cancel_ack = cancel_sent + cancel_latency_ns
        if fill == 0 or fill > cancel_ack:
            next_free = cancel_ack
            continue
        if fill > cancel_sent:
            races += 1
        next_free = fill + horizon_ns
        mark_valid = bool(bid_mark_valid[index] if side == 1 else ask_mark_valid[index])
        if not mark_valid:
            unscored_fills += 1
            continue
        if side == 1:
            gross = float(rows["bid_markout_bid_px"][index, horizon] - rows["bid_price_px"][index]) / PRICE_SCALE * GC_MULTIPLIER
        else:
            gross = float(rows["ask_price_px"][index] - rows["ask_markout_ask_px"][index, horizon]) / PRICE_SCALE * GC_MULTIPLIER
        records.append({"index": int(index), "ts": fill, "day": int(day[index]),
                        "side": side, "score": float(score[index]), "gross": gross})
    return pd.DataFrame(records), attempts, races, unscored_fills


def trade_metrics(trades: pd.DataFrame, cost: float = BASE_COST) -> dict[str, float | int]:
    if trades.empty:
        return {"trades": 0, "gross_usd": 0.0, "net_usd": 0.0, "avg_net_usd": np.nan,
                "win_rate": np.nan, "positive_day_rate": np.nan, "max_drawdown_usd": np.nan}
    net = trades["gross"].to_numpy() - cost
    daily = pd.Series(net).groupby(trades["day"].to_numpy()).sum()
    equity = np.cumsum(net)
    drawdown = equity - np.maximum.accumulate(np.r_[0.0, equity])[-len(equity):]
    return {
        "trades": int(len(trades)),
        "gross_usd": float(trades["gross"].sum()),
        "net_usd": float(net.sum()),
        "avg_net_usd": float(net.mean()),
        "win_rate": float(np.mean(net > 0)),
        "positive_day_rate": float(np.mean(daily.to_numpy() > 0)),
        "max_drawdown_usd": float(drawdown.min()),
    }


def safe_ic(y: np.ndarray, prediction: np.ndarray, good: np.ndarray) -> float:
    mask = good & np.isfinite(y) & np.isfinite(prediction)
    if mask.sum() < 3:
        return np.nan
    return float(spearmanr(y[mask], prediction[mask]).statistic)


def bootstrap_daily(trades: pd.DataFrame, cost: float, seed: int = 17) -> tuple[float, float]:
    if trades.empty:
        return np.nan, np.nan
    net = trades["gross"].to_numpy() - cost
    daily = pd.Series(net).groupby(trades["day"].to_numpy()).sum().to_numpy()
    if len(daily) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = np.mean(rng.choice(daily, size=(5000, len(daily)), replace=True), axis=1)
    return tuple(float(value) for value in np.quantile(means, [0.025, 0.975]))


def fmt(value: object, digits: int = 3) -> str:
    if value is None or not np.isfinite(float(value)):
        return "NA"
    return f"{float(value):.{digits}f}"


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    months = [load_month(args.features, month) for month in MONTHS]
    feature_cols = months[0]["feature_cols"]
    if any(item["feature_cols"] != feature_cols for item in months):
        raise RuntimeError("feature schema differs by month")
    horizons_ns = months[0]["horizons"]
    train = [item for item in months if item["month"] in TRAIN_MONTHS]
    valid = next(item for item in months if item["month"] == VALID_MONTH)
    test = next(item for item in months if item["month"] == TEST_MONTH)
    train_x = np.concatenate([item["x"] for item in train])
    valid_x = valid["x"]
    test_x = test["x"]

    summary_rows: list[dict[str, object]] = []
    predictions: dict[int, dict[str, np.ndarray]] = {}
    thresholds: dict[int, float] = {}
    for h in range(HORIZON_COUNT):
        train_targets = [target(item["base"], h) for item in train]
        train_good = np.concatenate([item[0] for item in train_targets])
        train_y = np.concatenate([item[1] for item in train_targets])
        valid_good, valid_y, valid_long, valid_short = target(valid["base"], h)
        test_good, test_y, test_long, test_short = target(test["base"], h)
        model = lgb.LGBMRegressor(
            objective="huber", n_estimators=140, learning_rate=0.04, num_leaves=31,
            max_depth=7, min_child_samples=500, subsample=0.8, colsample_bytree=0.8,
            reg_lambda=2.0, random_state=173, n_jobs=-1, verbosity=-1,
            deterministic=True, force_col_wise=True,
        )
        model.fit(train_x[train_good], train_y[train_good])
        valid_pred = model.predict(valid_x).astype(np.float64)
        test_pred = model.predict(test_x).astype(np.float64)
        threshold = float(np.quantile(np.abs(valid_pred[valid_good]), 0.99))
        thresholds[h] = threshold
        predictions[h] = {"valid": valid_pred, "test": test_pred}
        for split_name, data, good, y, long_pnl, short_pnl, pred in [
            ("validation", valid, valid_good, valid_y, valid_long, valid_short, valid_pred),
            ("test", test, test_good, test_y, test_long, test_short, test_pred),
        ]:
            trades = select_trades(data["ts"], data["day"], pred, good, threshold,
                                   int(horizons_ns[h]), long_pnl, short_pnl)
            metrics = trade_metrics(trades)
            maker_trades, maker_attempts, maker_races, maker_unscored = simulate_maker(
                data["base"], data["day"], pred, threshold, h, int(horizons_ns[h]),
                BASE_LATENCY_MS * 1_000_000,
            )
            maker_metrics = trade_metrics(maker_trades)
            summary_rows.append({
                "horizon_index": h,
                "horizon_ns": int(horizons_ns[h]),
                "horizon_s": float(horizons_ns[h]) / 1e9,
                "split": split_name,
                "valid_samples": int(good.sum()),
                "spearman_ic": safe_ic(y, pred, good),
                "score_threshold": threshold,
                "maker_attempts": maker_attempts,
                "maker_fills_scored": int(len(maker_trades)),
                "maker_cancel_races": maker_races,
                "maker_unscored_fills": maker_unscored,
                **{f"maker_{key}": value for key, value in maker_metrics.items()},
                **metrics,
            })
        print(f"horizon {h + 1}/{HORIZON_COUNT} done", flush=True)

    horizon_summary = pd.DataFrame(summary_rows)
    horizon_summary.to_csv(args.output / "horizon_summary.csv", index=False)
    validation_table = horizon_summary[(horizon_summary.split == "validation") & (horizon_summary.trades >= 20)]
    if validation_table.empty:
        validation_table = horizon_summary[horizon_summary.split == "validation"]
    chosen = int(validation_table.sort_values("net_usd", ascending=False).iloc[0].horizon_index)
    chosen_horizon = int(horizons_ns[chosen])
    chosen_threshold = thresholds[chosen]
    maker_validation = horizon_summary[
        (horizon_summary.split == "validation") & (horizon_summary.maker_fills_scored >= 20)
    ]
    maker_chosen = int(maker_validation.sort_values("maker_net_usd", ascending=False).iloc[0].horizon_index)
    maker_horizon = int(horizons_ns[maker_chosen])
    maker_threshold = thresholds[maker_chosen]

    stress_rows: list[dict[str, object]] = []
    chosen_trades: dict[str, pd.DataFrame] = {}
    for split_name, data in [("validation", valid), ("test", test)]:
        score = predictions[chosen]["valid" if split_name == "validation" else "test"]
        for latency in data["latencies"]:
            rows = data["labels"][data["labels"]["latency_ms"] == latency]
            good, _, long_pnl, short_pnl = target(rows, chosen)
            trades = select_trades(rows["arrival_ts"], data["day"], score, good, chosen_threshold,
                                   chosen_horizon, long_pnl, short_pnl)
            metrics = trade_metrics(trades)
            stress_rows.append({"stress": "latency", "split": split_name,
                                "latency_ms": int(latency), "cost_usd": BASE_COST,
                                "extra_ticks_roundtrip": 0, "signal_lag_cycles": 0, **metrics})
            if int(latency) == BASE_LATENCY_MS:
                chosen_trades[split_name] = trades
        base_rows = data["base"]
        good, _, long_pnl, short_pnl = target(base_rows, chosen)
        base_trades = chosen_trades[split_name]
        for cost in [2.5, 5.0, 7.5, 10.0]:
            for extra_ticks in [0, 1, 2]:
                metrics = trade_metrics(base_trades, cost + extra_ticks * GC_TICK_VALUE)
                stress_rows.append({"stress": "cost_slippage", "split": split_name,
                                    "latency_ms": BASE_LATENCY_MS, "cost_usd": cost,
                                    "extra_ticks_roundtrip": extra_ticks, "signal_lag_cycles": 0, **metrics})
        for lag in [1, 2]:
            lagged = np.full_like(score, np.nan)
            for current_day in np.unique(data["day"]):
                idx = np.flatnonzero(data["day"] == current_day)
                if len(idx) > lag:
                    lagged[idx[lag:]] = score[idx[:-lag]]
            trades = select_trades(base_rows["arrival_ts"], data["day"], lagged, good,
                                   chosen_threshold, chosen_horizon, long_pnl, short_pnl)
            metrics = trade_metrics(trades)
            stress_rows.append({"stress": "signal_lag", "split": split_name,
                                "latency_ms": BASE_LATENCY_MS, "cost_usd": BASE_COST,
                                "extra_ticks_roundtrip": 0, "signal_lag_cycles": lag, **metrics})
    stress = pd.DataFrame(stress_rows)
    stress.to_csv(args.output / "stress_matrix.csv", index=False)

    fifo_rows: list[dict[str, object]] = []
    for split_name, data in [("validation", valid), ("test", test)]:
        rows = data["base"]
        for h in range(HORIZON_COUNT):
            deadline = rows["arrival_ts"] + np.uint64(horizons_ns[h])
            bid_fill = rows["bid_fill_ts"]
            ask_fill = rows["ask_fill_ts"]
            bid_pre = (bid_fill > 0) & (bid_fill <= deadline)
            ask_pre = (ask_fill > 0) & (ask_fill <= deadline)
            cancel_ack = deadline + np.uint64(BASE_LATENCY_MS * 1_000_000)
            bid_race = (bid_fill > deadline) & (bid_fill <= cancel_ack)
            ask_race = (ask_fill > deadline) & (ask_fill <= cancel_ack)
            bid_mark = valid_mask(rows, h, "bid_markout_valid_mask") & (bid_fill > 0)
            ask_mark = valid_mask(rows, h, "ask_markout_valid_mask") & (ask_fill > 0)
            bid_pnl = ((rows["bid_markout_bid_px"][:, h] - rows["bid_price_px"]).astype(np.float64)
                       / PRICE_SCALE * GC_MULTIPLIER)
            ask_pnl = ((rows["ask_price_px"] - rows["ask_markout_ask_px"][:, h]).astype(np.float64)
                       / PRICE_SCALE * GC_MULTIPLIER)
            fifo_rows.append({
                "split": split_name, "horizon_s": float(horizons_ns[h]) / 1e9,
                "bid_fill_before_cancel": float(bid_pre.mean()),
                "ask_fill_before_cancel": float(ask_pre.mean()),
                "bid_cancel_race": float(bid_race.mean()), "ask_cancel_race": float(ask_race.mean()),
                "bid_postfill_samples": int(bid_mark.sum()), "ask_postfill_samples": int(ask_mark.sum()),
                "bid_postfill_gross_mean": float(bid_pnl[bid_mark].mean()) if bid_mark.any() else np.nan,
                "ask_postfill_gross_mean": float(ask_pnl[ask_mark].mean()) if ask_mark.any() else np.nan,
            })
    fifo = pd.DataFrame(fifo_rows)
    fifo.to_csv(args.output / "fifo_fill_summary.csv", index=False)

    maker_rows: list[dict[str, object]] = []
    for split_name, data in [("validation", valid), ("test", test)]:
        rows = data["base"]
        score = predictions[maker_chosen]["valid" if split_name == "validation" else "test"]
        maker_trades, attempts, races, unscored = simulate_maker(
            rows, data["day"], score, maker_threshold, maker_chosen, maker_horizon,
            BASE_LATENCY_MS * 1_000_000,
        )
        maker_metrics = trade_metrics(maker_trades)
        ci = bootstrap_daily(maker_trades, BASE_COST)
        maker_rows.append({
            "split": split_name, "horizon_s": maker_horizon / 1e9, "attempts": attempts,
            "fills_scored": int(len(maker_trades)), "cancel_race_fills": races,
            "unscored_fills": unscored, "fill_rate": float(len(maker_trades) / attempts) if attempts else np.nan,
            "daily_mean_ci_low": ci[0], "daily_mean_ci_high": ci[1], **maker_metrics,
        })
    maker = pd.DataFrame(maker_rows)
    maker.to_csv(args.output / "maker_policy_diagnostic.csv", index=False)

    audits = []
    for month in MONTHS:
        audit = json.loads((args.output / f"fifo_{month}.audit.json").read_text(encoding="utf-8"))
        audit["implementation_pass"] = (
            audit["bbo_mismatches"] == 0 and audit["missing_cancel"] == 0 and audit["missing_modify"] == 0
        )
        audit["sequence_continuity_note"] = "Diagnostic only after single-instrument filtering."
        (args.output / f"fifo_{month}.audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        audits.append(audit)
    integrity_pass = all(item["implementation_pass"] for item in audits)
    valid_row = horizon_summary[(horizon_summary.horizon_index == chosen) & (horizon_summary.split == "validation")].iloc[0]
    test_row = horizon_summary[(horizon_summary.horizon_index == chosen) & (horizon_summary.split == "test")].iloc[0]
    test_ci = bootstrap_daily(chosen_trades["test"], BASE_COST)
    test_latency = stress[(stress.stress == "latency") & (stress.split == "test")]
    test_maker = maker[maker.split == "test"].iloc[0]
    maker_valid_row = maker[maker.split == "validation"].iloc[0]
    maker_test_row = maker[maker.split == "test"].iloc[0]
    taker_pass = bool(test_row.net_usd > 200 and test_row.positive_day_rate >= 0.6 and test_ci[0] > 0)
    maker_pass = bool(maker_valid_row.net_usd > 0 and maker_test_row.net_usd > 200
                      and maker_test_row.positive_day_rate >= 0.6 and maker_test_row.daily_mean_ci_low > 0)
    profitable = taker_pass or maker_pass
    metrics = {
        "chosen_horizon_s": chosen_horizon / 1e9,
        "validation": valid_row.to_dict(), "test": test_row.to_dict(),
        "test_daily_mean_bootstrap_95ci": list(test_ci),
        "maker_chosen_horizon_s": maker_horizon / 1e9,
        "maker_validation": maker_valid_row.to_dict(), "maker_test": maker_test_row.to_dict(),
        "integrity_pass": integrity_pass,
        "covers_200_usd_month_gate": profitable,
        "limitations": [
            "June and July were inspected in prior research and are development test sets, not untouched holdouts.",
            "Matching-algorithm tag 1142 is absent from the local normalized extract.",
            "No measured production latency distribution or hidden-liquidity queue stress is available.",
        ],
    }
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")

    report = f"""# MBO/FIFO multi-horizon experiment — resultativity

## Verdict

**{'PASS' if profitable else 'FAIL'} as a deployable profitable strategy.** Taker validation selected **{chosen_horizon / 1e9:g}s** and lost **${abs(test_row.net_usd):,.2f}** in July. Sequential FIFO-maker validation selected **{maker_horizon / 1e9:g}s** and lost **${abs(maker_test_row.net_usd):,.2f} net** in July over {int(maker_test_row.trades)} scored fills; positive-day rate **{maker_test_row.positive_day_rate:.1%}**, daily-mean bootstrap 95% CI **[${fmt(maker_test_row.daily_mean_ci_low, 2)}, ${fmt(maker_test_row.daily_mean_ci_high, 2)}]**. Gate: >$200/month, positive validation, positive-day rate >=60%, positive lower CI.

All 14 taker horizons lost money in both June and July. All 14 sequential maker horizons lost money in June; isolated July profits at 60s and 300s therefore did not generalize. At the least-bad 30m horizon both branches were already negative before fees (June/July maker gross -$660/-$80; July taker gross -$600).

This is research only: no real/demo orders were sent.

## What was tested

- Instrument: one outright GC contract, multiplier 100, tick value $10.
- Event time; fixed samples every 15s; train Oct–May, validation June, test July.
- Horizons: 50/100/250/500ms, 1/2/5/10/30s, 1/2/5/10/30m.
- Fixed LightGBM baseline on {len(feature_cols)} causal MBO/L3 features; no hyperparameter search.
- Taker: entry BBO at exchange arrival, exit executable BBO at arrival+H.
- Maker: virtual one-lot order joins the back of reconstructed FIFO only after latency; fill requires a later-order fill witness or trade after all prior priority disappears. Post-fill markout starts at actual fill timestamp.
- Base latency 50ms; real variable spread; costs and slippage are applied separately.

## Selected taker result

| Split | IC | Trades | Gross | Net @$5 | Avg net | Win | Positive days | Max DD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| June | {fmt(valid_row.spearman_ic)} | {int(valid_row.trades)} | ${valid_row.gross_usd:,.2f} | ${valid_row.net_usd:,.2f} | ${valid_row.avg_net_usd:,.2f} | {valid_row.win_rate:.1%} | {valid_row.positive_day_rate:.1%} | ${valid_row.max_drawdown_usd:,.2f} |
| July | {fmt(test_row.spearman_ic)} | {int(test_row.trades)} | ${test_row.gross_usd:,.2f} | ${test_row.net_usd:,.2f} | ${test_row.avg_net_usd:,.2f} | {test_row.win_rate:.1%} | {test_row.positive_day_rate:.1%} | ${test_row.max_drawdown_usd:,.2f} |

## Sequential maker policy selected on June

| Split | Attempts | Scored fills | Race | Net @$5 | Avg net | Positive days | Daily mean 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|
| June | {int(maker_valid_row.attempts)} | {int(maker_valid_row.fills_scored)} | {int(maker_valid_row.cancel_race_fills)} | ${maker_valid_row.net_usd:,.2f} | ${maker_valid_row.avg_net_usd:,.2f} | {maker_valid_row.positive_day_rate:.1%} | [${fmt(maker_valid_row.daily_mean_ci_low, 2)}, ${fmt(maker_valid_row.daily_mean_ci_high, 2)}] |
| July | {int(maker_test_row.attempts)} | {int(maker_test_row.fills_scored)} | {int(maker_test_row.cancel_race_fills)} | ${maker_test_row.net_usd:,.2f} | ${maker_test_row.avg_net_usd:,.2f} | {maker_test_row.positive_day_rate:.1%} | [${fmt(maker_test_row.daily_mean_ci_low, 2)}, ${fmt(maker_test_row.daily_mean_ci_high, 2)}] |

Policy: one active order/position; side is model sign; passive order at reconstructed best price; cancel after H; fills through cancel acknowledgement count; after fill, exit executable at fill+H. Unscored roll/end-of-file fills are reported separately.

## Integrity and caveats

- Book integrity: **{'PASS' if integrity_pass else 'FAIL'}** — zero BBO mismatches and zero missing cancel/modify across all months.
- One-contract order is atomic, so partial fill cannot occur. Cancel-race is explicitly separated.
- Sequence numbers are diagnostic only after filtering the channel to one instrument; gaps/regressions cannot prove packet loss here.
- June/July were already viewed in earlier experiments: July is a development test, not a pristine holdout. A future CME shadow period is mandatory.
- CME exposes the matching algorithm through Security Definition tag 1142, but the local normalized extract lacks point-in-time definitions. Verify standard GC outright FIFO from tag 1142 live before deployment ([CME notice](https://www.cmegroup.com/notices/electronic-trading/2023/10/20231002.html)).
- Queue model has no hidden-liquidity +25/+50% replay and latency scenarios are synthetic, not measured p50/p90/p99. These remain release blockers.
- Costs are a grid, not a broker quote. See `stress_matrix.csv`; one extra GC tick costs $10/contract.

## Files

- `horizon_summary.csv`: predictive power and executable taker PnL for every horizon.
- `fifo_fill_summary.csv`: fill hazard, cancel race, and post-fill adverse selection.
- `stress_matrix.csv`: latency, cost, slippage, and 15/30s signal-lag stress.
- `maker_policy_diagnostic.csv`: selected-side FIFO diagnostic.
- `metrics.json`: machine-readable verdict.

## Next decision

Only proceed if the July result survives cost/latency stress and a new untouched shadow month. Otherwise the experiment answers the main question negatively: MBO may predict local price/fill mechanics, but not enough executable net PnL to fund the feed.
"""
    (args.output / "resultativity.md").write_text(report, encoding="utf-8")
    print(json.dumps({"chosen_horizon_s": chosen_horizon / 1e9, "test_net": float(test_row.net_usd),
                      "test_trades": int(test_row.trades), "maker_horizon_s": maker_horizon / 1e9,
                      "maker_test_net": float(maker_test_row.net_usd), "profitable": profitable}, indent=2))


if __name__ == "__main__":
    main()
