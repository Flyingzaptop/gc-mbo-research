from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_fifo_horizon import BASE_COST, GC_MULTIPLIER, PRICE_SCALE, target, valid_mask
from audit_fifo_trap_v2 import (
    FEATURES,
    FIXED_COOLDOWN_NS,
    H_HOLD,
    TICK_RAW,
    feature_matrix,
    fit_frozen_score,
    independent,
    pnl_metrics,
    trap_variant_mask,
    utc_days_sessions,
)
from gc_mbo.fifo_horizon import load_fifo_horizon


OUTPUT = Path("artifacts/reports/fifo_latency_stress")
LATENCIES_MS = (50, 100, 250, 500)
TTLS_S = (0.5, 1.0)
HOLD_NS = 1_800_000_000_000
SPLITS = ((202606, "june"), (202607, "july"))


def labels_at(path: Path, latency_ms: int) -> np.ndarray:
    labels, _, _ = load_fifo_horizon(path)
    rows = labels[labels["latency_ms"] == latency_ms].copy()
    if len(rows) * 6 != len(labels):
        raise RuntimeError(f"unexpected latency layout: {path}")
    return rows


def frozen_cell(
    split: str,
    latency_ms: int,
    ttl_s: float,
    rows: np.ndarray,
    score: np.ndarray,
    lower: float,
    upper: float,
) -> tuple[dict[str, object], pd.DataFrame]:
    ttl_ns = int(ttl_s * 1e9)
    days, sessions = utc_days_sessions(rows["arrival_ts"])
    signal = np.isfinite(score) & ((score <= lower) | (score >= upper))
    candidates = signal & (rows["entry_valid"] == 1)
    bid_valid = valid_mask(rows, H_HOLD, "bid_markout_valid_mask")
    ask_valid = valid_mask(rows, H_HOLD, "ask_markout_valid_mask")
    next_free = 0
    attempts = no_fills = invalid_exits = 0
    records: list[dict[str, object]] = []

    for index in np.flatnonzero(candidates):
        arrival = int(rows["arrival_ts"][index])
        if arrival < next_free:
            continue
        attempts += 1
        side = 1 if score[index] >= upper else -1
        fill = int(rows["bid_fill_ts"][index] if side > 0 else rows["ask_fill_ts"][index])
        cancel_sent = arrival + ttl_ns
        cancel_ack = cancel_sent + latency_ms * 1_000_000
        if fill == 0 or fill > cancel_ack:
            no_fills += 1
            next_free = cancel_ack
            continue
        next_free = fill + HOLD_NS
        okay = bool(bid_valid[index] if side > 0 else ask_valid[index])
        if not okay:
            invalid_exits += 1
            continue
        entry = int(rows["bid_price_px"][index] if side > 0 else rows["ask_price_px"][index])
        exit_price = int(rows["bid_markout_bid_px"][index, H_HOLD] if side > 0 else rows["ask_markout_ask_px"][index, H_HOLD])
        gross = float(exit_price - entry if side > 0 else entry - exit_price) / PRICE_SCALE * GC_MULTIPLIER
        records.append(
            {
                "split": split,
                "latency_ms": latency_ms,
                "ttl_s": ttl_s,
                "sample_index": int(index),
                "signal_ts": int(rows["signal_ts"][index]),
                "arrival_ts": arrival,
                "fill_ts": fill,
                "exit_ts": fill + HOLD_NS,
                "day": days[index],
                "session": sessions[index],
                "side": "long" if side > 0 else "short",
                "spread_ticks": int(round((rows["entry_ask_px"][index] - rows["entry_bid_px"][index]) / TICK_RAW)),
                "score": float(score[index]),
                "entry_price": entry / PRICE_SCALE,
                "exit_price": exit_price / PRICE_SCALE,
                "gross_usd": gross,
                "net_usd": gross - BASE_COST,
                "signal_age_at_fill_ms": (fill - int(rows["signal_ts"][index])) / 1e6,
                "resting_age_at_fill_ms": (fill - arrival) / 1e6,
                "queue_ahead_qty": int(rows["bid_ahead_qty"][index] if side > 0 else rows["ask_ahead_qty"][index]),
                "queue_ahead_orders": int(rows["bid_ahead_orders"][index] if side > 0 else rows["ask_ahead_orders"][index]),
            }
        )

    blotter = pd.DataFrame(records)
    values = blotter.net_usd.to_numpy() if len(blotter) else np.array([])
    trade_days = blotter.day.to_numpy() if len(blotter) else np.array([])
    metrics = pnl_metrics(values, trade_days, with_ci=True)
    metrics.update(
        {
            "split": split,
            "latency_ms": latency_ms,
            "ttl_s": ttl_s,
            "raw_signal_candidates": int(signal.sum()),
            "eligible_candidates": int(candidates.sum()),
            "sequential_attempts": attempts,
            "no_fills": no_fills,
            "invalid_exits": invalid_exits,
            "fill_rate_per_attempt": len(blotter) / attempts if attempts else np.nan,
            "win_rate": float((blotter.net_usd > 0).mean()) if len(blotter) else np.nan,
            "mean_signal_age_at_fill_ms": float(blotter.signal_age_at_fill_ms.mean()) if len(blotter) else np.nan,
        }
    )
    return metrics, blotter


def frozen_stress() -> tuple[pd.DataFrame, pd.DataFrame]:
    fitted, lower, upper, schema = fit_frozen_score()
    summaries: list[dict[str, object]] = []
    blotters: list[pd.DataFrame] = []
    for month, split in SPLITS:
        x, columns = feature_matrix(month)
        if not np.array_equal(schema, columns):
            raise RuntimeError("feature schema mismatch")
        score = fitted.predict(x)
        path = FEATURES / f"fifo_horizon_conservative_{month}.labels.bin.zst"
        for latency_ms in LATENCIES_MS:
            rows = labels_at(path, latency_ms)
            if len(rows) != len(score):
                raise RuntimeError(f"score/label mismatch {month}/{latency_ms}")
            for ttl_s in TTLS_S:
                metrics, blotter = frozen_cell(split, latency_ms, ttl_s, rows, score, lower, upper)
                summaries.append(metrics)
                blotters.append(blotter)
    summary = pd.DataFrame(summaries)
    blotter = pd.concat(blotters, ignore_index=True)
    summary.to_csv(OUTPUT / "frozen_ml_latency_summary.csv", index=False)
    blotter.to_csv(OUTPUT / "frozen_ml_latency_blotter.csv", index=False)
    daily = (
        blotter.groupby(["split", "latency_ms", "ttl_s", "day"], as_index=False)
        .agg(trades=("net_usd", "size"), gross_usd=("gross_usd", "sum"), net_usd=("net_usd", "sum"))
    )
    daily.to_csv(OUTPUT / "frozen_ml_latency_daily.csv", index=False)
    return summary, blotter


def trap_data(month: int, latency_ms: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    metadata = pd.read_csv(FEATURES / f"trap_v2_{month}.csv")
    rows = labels_at(FEATURES / f"trap_v2_fifo_{month}.labels.bin.zst", latency_ms)
    if len(metadata) != len(rows):
        raise RuntimeError(f"trap metadata mismatch {month}/{latency_ms}")
    days, _ = utc_days_sessions(rows["arrival_ts"])
    return metadata, rows, days, metadata.direction.to_numpy(dtype=np.int8)


def trap_taker_stress() -> pd.DataFrame:
    output: list[dict[str, object]] = []
    for month, split in SPLITS:
        for latency_ms in LATENCIES_MS:
            metadata, rows, days, direction = trap_data(month, latency_ms)
            variant = trap_variant_mask(metadata, "break_reclaim", 500)
            good, _, long_pnl, short_pnl = target(rows, H_HOLD)
            executable = np.where(direction > 0, long_pnl, short_pnl)
            idx = independent(rows["arrival_ts"], variant & good, FIXED_COOLDOWN_NS)
            net = executable[idx] - BASE_COST
            output.append(
                {
                    "split": split,
                    "latency_ms": latency_ms,
                    "pattern": "break_reclaim",
                    "survival_ms": 500,
                    "hold_s": 1800.0,
                    "candidate_events": int(variant.sum()),
                    "independent_events": int(len(idx)),
                    **pnl_metrics(net, days[idx], with_ci=True),
                }
            )
    result = pd.DataFrame(output)
    result.to_csv(OUTPUT / "trap_taker_latency_summary.csv", index=False)
    return result


def trap_maker_cell(
    split: str,
    latency_ms: int,
    ttl_s: float,
    metadata: pd.DataFrame,
    rows: np.ndarray,
    days: np.ndarray,
    direction: np.ndarray,
) -> dict[str, object]:
    variant = trap_variant_mask(metadata, "break_reclaim", 500)
    ttl_ns = int(ttl_s * 1e9)
    bid_valid = valid_mask(rows, H_HOLD, "bid_markout_valid_mask")
    ask_valid = valid_mask(rows, H_HOLD, "ask_markout_valid_mask")
    next_free = 0
    attempts = stale = fills = races = 0
    values: list[float] = []
    value_days: list[str] = []
    for index in np.flatnonzero(variant):
        arrival = int(rows["arrival_ts"][index])
        if arrival < next_free or rows["entry_valid"][index] == 0:
            continue
        attempts += 1
        side = int(direction[index])
        price = int(rows["bid_price_px"][index] if side > 0 else rows["ask_price_px"][index])
        if price == 0:
            stale += 1
            next_free = arrival + ttl_ns + latency_ms * 1_000_000
            continue
        fill = int(rows["bid_fill_ts"][index] if side > 0 else rows["ask_fill_ts"][index])
        cancel_sent = arrival + ttl_ns
        cancel_ack = cancel_sent + latency_ms * 1_000_000
        if fill == 0 or fill > cancel_ack:
            next_free = cancel_ack
            continue
        fills += 1
        races += int(fill > cancel_sent)
        next_free = fill + HOLD_NS
        okay = bool(bid_valid[index] if side > 0 else ask_valid[index])
        if not okay:
            continue
        exit_price = int(rows["bid_markout_bid_px"][index, H_HOLD] if side > 0 else rows["ask_markout_ask_px"][index, H_HOLD])
        gross = float(exit_price - price if side > 0 else price - exit_price) / PRICE_SCALE * GC_MULTIPLIER
        values.append(gross - BASE_COST)
        value_days.append(days[index])
    result = {
        "split": split,
        "latency_ms": latency_ms,
        "ttl_s": ttl_s,
        "pattern": "break_reclaim",
        "survival_ms": 500,
        "post_fill_hold_s": 1800.0,
        "attempts": attempts,
        "stale_attacked_level": stale,
        "fills": fills,
        "cancel_race_fills": races,
        "fill_rate": fills / attempts if attempts else np.nan,
        **pnl_metrics(np.asarray(values), np.asarray(value_days), with_ci=True),
    }
    return result


def trap_maker_stress() -> pd.DataFrame:
    output: list[dict[str, object]] = []
    for month, split in SPLITS:
        for latency_ms in LATENCIES_MS:
            metadata, rows, days, direction = trap_data(month, latency_ms)
            for ttl_s in TTLS_S:
                output.append(trap_maker_cell(split, latency_ms, ttl_s, metadata, rows, days, direction))
    result = pd.DataFrame(output)
    result.to_csv(OUTPUT / "trap_maker_latency_summary.csv", index=False)
    return result


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frozen, blotter = frozen_stress()
    trap_taker = trap_taker_stress()
    trap_maker = trap_maker_stress()
    metrics = {
        "latencies_ms": list(LATENCIES_MS),
        "frozen_rows": frozen.to_dict(orient="records"),
        "trap_taker_rows": trap_taker.to_dict(orient="records"),
        "trap_maker_rows": trap_maker.to_dict(orient="records"),
        "frozen_blotter_rows": int(len(blotter)),
        "constraints": {
            "hyperparameters_retuned": False,
            "mGC_MBO": "BLOCKED: not present",
            "august_september_shadow": "BLOCKED: local GC MBO ends 2026-07-30",
            "orders_sent": False,
        },
    }
    (OUTPUT / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")
    print(
        frozen[
            ["split", "latency_ms", "ttl_s", "trades", "net_sum_usd", "max_drawdown_usd", "positive_day_rate"]
        ].to_string(index=False)
    )
    print("\nTrap taker policy:\n", trap_taker[["split", "latency_ms", "trades", "net_sum_usd"]].to_string(index=False))
    print("\nTrap targeted maker:\n", trap_maker[["split", "latency_ms", "ttl_s", "attempts", "stale_attacked_level", "trades", "net_sum_usd"]].to_string(index=False))


if __name__ == "__main__":
    main()
