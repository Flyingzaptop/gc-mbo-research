from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl

from gc_mbo.fifo_horizon import HORIZON_COUNT, load_fifo_horizon
from analyze_fifo_horizon import BASE_COST, BASE_LATENCY_MS, GC_MULTIPLIER, PRICE_SCALE, target, valid_mask


FEATURES = Path("artifacts/features")
OUTPUT = Path("artifacts/reports/fifo_trap_v2")
MONTHS = [202510, 202511, 202512, 202601, 202602, 202603, 202604, 202605, 202606, 202607]
H_SIGNAL = 1  # frozen 100ms model
H_HOLD = 13  # frozen 30m holding period
TTLS_S = (0.5, 1.0)
TICK_RAW = 100_000_000
FIXED_COOLDOWN_NS = 1_800_000_000_000


def feature_matrix(month: int) -> tuple[np.ndarray, np.ndarray]:
    frame = pl.read_parquet(FEATURES / f"l3_uniform_{month}.snapshots.parquet")
    excluded = {"month", "signal_index", "candidate_ts", "event_ts", "utc_day", "entry_bid", "entry_ask"}
    future_prefixes = ("available_", "long_net_", "short_net_")
    columns = [c for c in frame.columns if c not in excluded and not c.startswith(future_prefixes)]
    return frame.select(columns).to_numpy().astype(np.float32, copy=False), np.asarray(columns)


def fixed_model() -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        objective="huber", n_estimators=140, learning_rate=0.04, num_leaves=31,
        max_depth=7, min_child_samples=500, subsample=0.8, colsample_bytree=0.8,
        reg_lambda=2.0, random_state=173, n_jobs=-1, verbosity=-1,
        deterministic=True, force_col_wise=True,
    )


def base_labels(path: Path) -> tuple[np.ndarray, np.ndarray]:
    labels, _, horizons = load_fifo_horizon(path)
    return labels[labels["latency_ms"] == BASE_LATENCY_MS].copy(), horizons


def utc_days_sessions(ts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    utc = pd.to_datetime(ts, unit="ns", utc=True)
    local = utc.tz_convert("America/New_York")
    minutes = local.hour.to_numpy() * 60 + local.minute.to_numpy()
    regular = (minutes >= 8 * 60 + 20) & (minutes < 13 * 60 + 30) & (local.dayofweek.to_numpy() < 5)
    days = utc.strftime("%Y-%m-%d").to_numpy()
    return days, np.where(regular, "regular", "overnight")


def independent(ts: np.ndarray, eligible: np.ndarray, cooldown_ns: int) -> np.ndarray:
    chosen: list[int] = []
    next_free = 0
    for index in np.flatnonzero(eligible):
        now = int(ts[index])
        if now >= next_free:
            chosen.append(int(index))
            next_free = now + cooldown_ns
    return np.asarray(chosen, dtype=np.int64)


def pnl_metrics(values: np.ndarray, days: np.ndarray, with_ci: bool = False) -> dict[str, float | int]:
    if len(values) == 0:
        return {"trades": 0, "net_ev_usd": np.nan, "net_sum_usd": 0.0, "positive_day_rate": np.nan,
                "max_drawdown_usd": np.nan, "top5_day_profit_share": np.nan,
                "monthly_net_ci_low": np.nan, "monthly_net_ci_high": np.nan}
    daily = pd.Series(values).groupby(days).sum().sort_index()
    equity = np.cumsum(values)
    peaks = np.maximum.accumulate(np.r_[0.0, equity])[1:]
    total = float(values.sum())
    top5 = float(daily.nlargest(5).sum() / total) if total > 0 else np.nan
    result = {
        "trades": int(len(values)), "net_ev_usd": float(values.mean()), "net_sum_usd": total,
        "positive_day_rate": float((daily > 0).mean()), "max_drawdown_usd": float((equity - peaks).min()),
        "top5_day_profit_share": top5,
    }
    if with_ci and len(daily) >= 2:
        rng = np.random.default_rng(8841)
        samples = rng.choice(daily.to_numpy(), size=(5000, len(daily)), replace=True).sum(axis=1)
        result["monthly_net_ci_low"], result["monthly_net_ci_high"] = [float(x) for x in np.quantile(samples, [0.025, 0.975])]
    else:
        result["monthly_net_ci_low"] = np.nan
        result["monthly_net_ci_high"] = np.nan
    return result


def load_trap_split(months: list[int]) -> dict[str, object]:
    metadata_parts = []
    row_parts = []
    for month in months:
        metadata = pd.read_csv(FEATURES / f"trap_v2_{month}.csv")
        rows, horizons = base_labels(FEATURES / f"trap_v2_fifo_{month}.labels.bin.zst")
        if len(metadata) != len(rows):
            raise RuntimeError(f"trap v2 mismatch {month}")
        metadata["month"] = month
        metadata_parts.append(metadata)
        row_parts.append(rows)
    metadata = pd.concat(metadata_parts, ignore_index=True)
    rows = np.concatenate(row_parts)
    days, sessions = utc_days_sessions(rows["arrival_ts"])
    spread_ticks = np.rint((rows["entry_ask_px"] - rows["entry_bid_px"]) / TICK_RAW).astype(np.int16)
    spread_bucket = np.select([spread_ticks <= 1, spread_ticks == 2, spread_ticks <= 4], ["1", "2", "3-4"], default="5+")
    return {"metadata": metadata, "rows": rows, "horizons": horizons, "days": days,
            "sessions": sessions, "spread_ticks": spread_ticks, "spread_bucket": spread_bucket}


def trap_variant_mask(metadata: pd.DataFrame, pattern: str, survival: int) -> np.ndarray:
    return (metadata.pattern.to_numpy() == pattern) & (metadata.survival_ms.to_numpy() == survival)


def trap_taker_values(data: dict[str, object], horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = data["rows"]
    good, mid, long_pnl, short_pnl = target(rows, horizon)
    direction = data["metadata"].direction.to_numpy(dtype=np.int8)
    mid_signed = direction * mid
    executable = np.where(direction > 0, long_pnl, short_pnl)
    return good, mid_signed, executable


def trap_lifetime_and_policy(splits: list[tuple[str, dict[str, object]]]) -> None:
    fixed_rows: list[dict[str, object]] = []
    policy_rows: list[dict[str, object]] = []
    breakdown_rows: list[dict[str, object]] = []
    patterns = ("strict_hold", "break_reclaim")
    survivals = (100, 250, 500)
    for split, data in splits:
        metadata = data["metadata"]
        for pattern in patterns:
            for survival in survivals:
                variant = trap_variant_mask(metadata, pattern, survival)
                fixed_idx = independent(data["rows"]["arrival_ts"], variant, FIXED_COOLDOWN_NS)
                for h, horizon_ns in enumerate(data["horizons"]):
                    good, mid_signed, executable = trap_taker_values(data, h)
                    idx = fixed_idx[good[fixed_idx]]
                    net = executable[idx] - BASE_COST
                    fixed_rows.append({
                        "split": split, "pattern": pattern, "survival_ms": survival,
                        "horizon_s": float(horizon_ns) / 1e9, "fixed_event_set_count": int(len(fixed_idx)),
                        "scored_events": int(len(idx)), "signed_mid_mean_usd": float(mid_signed[idx].mean()) if len(idx) else np.nan,
                        "executable_mean_usd": float(executable[idx].mean()) if len(idx) else np.nan,
                        **pnl_metrics(net, data["days"][idx], with_ci=True),
                    })
                    policy_idx = independent(data["rows"]["arrival_ts"], variant & good, int(horizon_ns))
                    policy_net = executable[policy_idx] - BASE_COST
                    policy_rows.append({
                        "split": split, "pattern": pattern, "survival_ms": survival,
                        "horizon_s": float(horizon_ns) / 1e9, "candidate_events": int(variant.sum()),
                        "independent_events": int(len(policy_idx)), **pnl_metrics(policy_net, data["days"][policy_idx]),
                    })
                    for dimension, values in [
                        ("direction", np.where(metadata.direction.to_numpy() > 0, "long", "short")),
                        ("session", data["sessions"]),
                        ("spread_ticks", data["spread_bucket"]),
                    ]:
                        for value in np.unique(values):
                            sub = idx[values[idx] == value]
                            sub_net = executable[sub] - BASE_COST
                            breakdown_rows.append({
                                "split": split, "pattern": pattern, "survival_ms": survival,
                                "horizon_s": float(horizon_ns) / 1e9, "dimension": dimension, "value": value,
                                "events": int(len(sub)), "signed_mid_mean_usd": float(mid_signed[sub].mean()) if len(sub) else np.nan,
                                "executable_mean_usd": float(executable[sub].mean()) if len(sub) else np.nan,
                                **pnl_metrics(sub_net, data["days"][sub]),
                            })
    pd.DataFrame(fixed_rows).to_csv(OUTPUT / "trap_v2_lifetime_fixed.csv", index=False)
    pd.DataFrame(policy_rows).to_csv(OUTPUT / "trap_v2_taker_policy.csv", index=False)
    pd.DataFrame(breakdown_rows).to_csv(OUTPUT / "trap_v2_breakdowns.csv", index=False)


def trap_maker_cell(data: dict[str, object], variant: np.ndarray, ttl_ns: int, post: int, post_ns: int) -> dict[str, object]:
    rows = data["rows"]
    direction = data["metadata"].direction.to_numpy(dtype=np.int8)
    bid_valid = valid_mask(rows, post, "bid_markout_valid_mask")
    ask_valid = valid_mask(rows, post, "ask_markout_valid_mask")
    next_free = 0
    attempts = fills = races = stale_level = 0
    pnls: list[float] = []
    pnl_days: list[str] = []
    ages: list[float] = []
    for index in np.flatnonzero(variant):
        arrival = int(rows["arrival_ts"][index])
        if arrival < next_free or rows["entry_valid"][index] == 0:
            continue
        attempts += 1
        side = int(direction[index])
        price = int(rows["bid_price_px"][index] if side > 0 else rows["ask_price_px"][index])
        if price == 0:
            stale_level += 1
            next_free = arrival + ttl_ns + BASE_LATENCY_MS * 1_000_000
            continue
        fill = int(rows["bid_fill_ts"][index] if side > 0 else rows["ask_fill_ts"][index])
        cancel_sent = arrival + ttl_ns
        cancel_ack = cancel_sent + BASE_LATENCY_MS * 1_000_000
        if fill == 0 or fill > cancel_ack:
            next_free = cancel_ack
            continue
        fills += 1
        races += int(fill > cancel_sent)
        ages.append((fill - arrival) / 1e9)
        next_free = fill + post_ns
        okay = bool(bid_valid[index] if side > 0 else ask_valid[index])
        if not okay:
            continue
        if side > 0:
            gross = float(rows["bid_markout_bid_px"][index, post] - price) / PRICE_SCALE * GC_MULTIPLIER
        else:
            gross = float(price - rows["ask_markout_ask_px"][index, post]) / PRICE_SCALE * GC_MULTIPLIER
        pnls.append(gross - BASE_COST)
        pnl_days.append(data["days"][index])
    result = {
        "attempts": attempts, "stale_attacked_level": stale_level, "fills": fills,
        "cancel_race_fills": races, "fill_rate": fills / attempts if attempts else np.nan,
        "signal_age_mean_s": float(np.mean(ages)) if ages else np.nan,
        "signal_age_median_s": float(np.median(ages)) if ages else np.nan,
        "signal_age_p90_s": float(np.quantile(ages, 0.9)) if ages else np.nan,
    }
    result.update(pnl_metrics(np.asarray(pnls), np.asarray(pnl_days)))
    return result


def trap_maker_matrix(splits: list[tuple[str, dict[str, object]]]) -> None:
    output: list[dict[str, object]] = []
    for split, data in splits:
        metadata = data["metadata"]
        for pattern in ("strict_hold", "break_reclaim"):
            for survival in (100, 250, 500):
                variant = trap_variant_mask(metadata, pattern, survival)
                for ttl in data["horizons"]:
                    for post, post_ns in enumerate(data["horizons"]):
                        output.append({
                            "split": split, "pattern": pattern, "survival_ms": survival,
                            "order_ttl_s": float(ttl) / 1e9, "post_fill_horizon_s": float(post_ns) / 1e9,
                            **trap_maker_cell(data, variant, int(ttl), post, int(post_ns)),
                        })
    pd.DataFrame(output).to_csv(OUTPUT / "trap_v2_maker_matrix.csv", index=False)


def trap_candidate_blotter(splits: list[tuple[str, dict[str, object]]]) -> None:
    records = []
    for split, data in splits:
        metadata = data["metadata"]
        rows = data["rows"]
        variant = trap_variant_mask(metadata, "break_reclaim", 500)
        good, mid_signed, executable = trap_taker_values(data, H_HOLD)
        idx = independent(rows["arrival_ts"], variant, FIXED_COOLDOWN_NS)
        idx = idx[good[idx]]
        direction = metadata.direction.to_numpy(dtype=np.int8)
        for index in idx:
            side = int(direction[index])
            entry = int(rows["entry_ask_px"][index] if side > 0 else rows["entry_bid_px"][index])
            exit_price = int(rows["target_bid_px"][index, H_HOLD] if side > 0 else rows["target_ask_px"][index, H_HOLD])
            grid = []
            for h in range(HORIZON_COUNT):
                if int(rows["target_valid_mask"][index]) & (1 << h):
                    px = int(rows["target_bid_px"][index, h] if side > 0 else rows["target_ask_px"][index, h])
                    grid.append(float(px - entry if side > 0 else entry - px) / PRICE_SCALE * GC_MULTIPLIER)
            records.append({
                "split": split, "sample_index": int(index), "signal_ts": int(rows["signal_ts"][index]),
                "day": data["days"][index], "session": data["sessions"][index],
                "side": "long" if side > 0 else "short", "level_px": metadata.level_px.iloc[index] / PRICE_SCALE,
                "attack_qty": int(metadata.attack_qty.iloc[index]),
                "attack_depth_ratio": float(metadata.attack_depth_ratio.iloc[index]),
                "attack_share_60s": float(metadata.attack_share_60s.iloc[index]),
                "spread_ticks": int(data["spread_ticks"][index]), "entry_price": entry / PRICE_SCALE,
                "exit_price": exit_price / PRICE_SCALE, "signed_mid_usd": float(mid_signed[index]),
                "gross_usd": float(executable[index]), "net_usd": float(executable[index] - BASE_COST),
                "grid_mfe_usd": max(grid) if grid else np.nan, "grid_mae_usd": min(grid) if grid else np.nan,
            })
    blotter = pd.DataFrame(records)
    blotter.to_csv(OUTPUT / "trap_v2_reclaim500_30m_blotter.csv", index=False)
    if len(blotter):
        daily = blotter.groupby(["split", "day"]).agg(trades=("net_usd", "size"), gross_usd=("gross_usd", "sum"),
                                                        net_usd=("net_usd", "sum"), wins=("net_usd", lambda x: int((x > 0).sum()))).reset_index()
        daily.to_csv(OUTPUT / "trap_v2_reclaim500_30m_daily.csv", index=False)


def trap_monthly() -> None:
    output = []
    for month in MONTHS:
        data = load_trap_split([month])
        metadata = data["metadata"]
        for pattern in ("strict_hold", "break_reclaim"):
            for survival in (100, 250, 500):
                variant = trap_variant_mask(metadata, pattern, survival)
                fixed_idx = independent(data["rows"]["arrival_ts"], variant, FIXED_COOLDOWN_NS)
                for h, horizon_ns in enumerate(data["horizons"]):
                    good, _, executable = trap_taker_values(data, h)
                    idx = fixed_idx[good[fixed_idx]]
                    output.append({"month": month, "pattern": pattern, "survival_ms": survival,
                                   "horizon_s": float(horizon_ns) / 1e9, "events": int(len(idx)),
                                   **pnl_metrics(executable[idx] - BASE_COST, data["days"][idx])})
    pd.DataFrame(output).to_csv(OUTPUT / "trap_v2_monthly.csv", index=False)


def fit_frozen_score() -> tuple[lgb.LGBMRegressor, float, float, np.ndarray]:
    xs, ys, goods = [], [], []
    schema = None
    for month in MONTHS[:8]:
        x, columns = feature_matrix(month)
        rows, _ = base_labels(FEATURES / f"fifo_horizon_{month}.labels.bin.zst")
        good, y, _, _ = target(rows, H_SIGNAL)
        xs.append(x)
        ys.append(y)
        goods.append(good)
        if schema is None:
            schema = columns
        elif not np.array_equal(schema, columns):
            raise RuntimeError("feature schema mismatch")
    x_train = np.concatenate(xs)
    y_train = np.concatenate(ys)
    good_train = np.concatenate(goods)
    fitted = fixed_model()
    fitted.fit(x_train[good_train], y_train[good_train])
    train_prediction = fitted.predict(x_train)
    return fitted, float(np.quantile(train_prediction, 0.01)), float(np.quantile(train_prediction, 0.99)), schema


def grid_excursion(rows: np.ndarray, index: int, side: int, entry_price: int) -> tuple[float, float]:
    values: list[float] = []
    mask_field = "bid_markout_valid_mask" if side > 0 else "ask_markout_valid_mask"
    mask = int(rows[mask_field][index])
    for horizon in range(HORIZON_COUNT):
        if mask & (1 << horizon):
            if side > 0:
                value = float(rows["bid_markout_bid_px"][index, horizon] - entry_price) / PRICE_SCALE * GC_MULTIPLIER
            else:
                value = float(entry_price - rows["ask_markout_ask_px"][index, horizon]) / PRICE_SCALE * GC_MULTIPLIER
            values.append(value)
    return (max(values), min(values)) if values else (np.nan, np.nan)


def frozen_blotter(
    split: str, rows: np.ndarray, score: np.ndarray, lower: float, upper: float,
    ttl_s: float, days: np.ndarray, sessions: np.ndarray,
) -> pd.DataFrame:
    ttl_ns = int(ttl_s * 1e9)
    hold_ns = 1_800_000_000_000
    next_free = 0
    records: list[dict[str, object]] = []
    bid_valid = valid_mask(rows, H_HOLD, "bid_markout_valid_mask")
    ask_valid = valid_mask(rows, H_HOLD, "ask_markout_valid_mask")
    for index in np.flatnonzero(np.isfinite(score) & ((score <= lower) | (score >= upper)) & (rows["entry_valid"] == 1)):
        arrival = int(rows["arrival_ts"][index])
        if arrival < next_free:
            continue
        side = 1 if score[index] >= upper else -1
        fill = int(rows["bid_fill_ts"][index] if side > 0 else rows["ask_fill_ts"][index])
        cancel_sent = arrival + ttl_ns
        cancel_ack = cancel_sent + BASE_LATENCY_MS * 1_000_000
        if fill == 0 or fill > cancel_ack:
            next_free = cancel_ack
            continue
        next_free = fill + hold_ns
        okay = bool(bid_valid[index] if side > 0 else ask_valid[index])
        if not okay:
            continue
        entry = int(rows["bid_price_px"][index] if side > 0 else rows["ask_price_px"][index])
        exit_price = int(rows["bid_markout_bid_px"][index, H_HOLD] if side > 0 else rows["ask_markout_ask_px"][index, H_HOLD])
        gross = float(exit_price - entry if side > 0 else entry - exit_price) / PRICE_SCALE * GC_MULTIPLIER
        mfe, mae = grid_excursion(rows, index, side, entry)
        records.append({
            "split": split, "ttl_s": ttl_s, "sample_index": int(index), "signal_ts": int(rows["signal_ts"][index]),
            "arrival_ts": arrival, "fill_ts": fill, "exit_ts": fill + hold_ns,
            "day": days[index], "session": sessions[index], "side": "long" if side > 0 else "short",
            "spread_ticks": int(round((rows["entry_ask_px"][index] - rows["entry_bid_px"][index]) / TICK_RAW)),
            "score": float(score[index]), "entry_price": entry / PRICE_SCALE, "exit_price": exit_price / PRICE_SCALE,
            "gross_usd": gross, "net_usd": gross - BASE_COST, "signal_age_at_fill_ms": (fill - arrival) / 1e6,
            "queue_ahead_qty": int(rows["bid_ahead_qty"][index] if side > 0 else rows["ask_ahead_qty"][index]),
            "queue_ahead_orders": int(rows["bid_ahead_orders"][index] if side > 0 else rows["ask_ahead_orders"][index]),
            "grid_mfe_usd": mfe, "grid_mae_usd": mae,
        })
    return pd.DataFrame(records)


def frozen_audit() -> dict[str, object]:
    fitted, lower, upper, schema = fit_frozen_score()
    blotters = []
    summary_rows = []
    daily_rows = []
    for month, split in [(202606, "june"), (202607, "july")]:
        x, columns = feature_matrix(month)
        if not np.array_equal(schema, columns):
            raise RuntimeError("evaluation schema mismatch")
        score = fitted.predict(x)
        rows, _ = base_labels(FEATURES / f"fifo_horizon_conservative_{month}.labels.bin.zst")
        days, sessions = utc_days_sessions(rows["arrival_ts"])
        for ttl in TTLS_S:
            blotter = frozen_blotter(split, rows, score, lower, upper, ttl, days, sessions)
            blotters.append(blotter)
            metrics = pnl_metrics(blotter.net_usd.to_numpy() if len(blotter) else np.array([]), blotter.day.to_numpy() if len(blotter) else np.array([]), with_ci=True)
            summary_rows.append({"split": split, "ttl_s": ttl, "lower": lower, "upper": upper, **metrics,
                                 "gross_sum_usd": float(blotter.gross_usd.sum()) if len(blotter) else 0.0,
                                 "win_rate": float((blotter.net_usd > 0).mean()) if len(blotter) else np.nan,
                                 "mean_grid_mfe_usd": float(blotter.grid_mfe_usd.mean()) if len(blotter) else np.nan,
                                 "mean_grid_mae_usd": float(blotter.grid_mae_usd.mean()) if len(blotter) else np.nan})
            if len(blotter):
                daily = blotter.groupby("day").agg(trades=("net_usd", "size"), gross_usd=("gross_usd", "sum"), net_usd=("net_usd", "sum"), wins=("net_usd", lambda x: int((x > 0).sum()))).reset_index()
                daily.insert(0, "ttl_s", ttl)
                daily.insert(0, "split", split)
                daily_rows.append(daily)
    all_blotter = pd.concat(blotters, ignore_index=True)
    all_daily = pd.concat(daily_rows, ignore_index=True)
    summary = pd.DataFrame(summary_rows)
    all_blotter.to_csv(OUTPUT / "frozen_ml_blotter.csv", index=False)
    all_daily.to_csv(OUTPUT / "frozen_ml_daily.csv", index=False)
    summary.to_csv(OUTPUT / "frozen_ml_summary.csv", index=False)
    previous_path = Path("artifacts/reports/information_lifetime/maker_timing_matrix.csv")
    if previous_path.exists():
        previous = pd.read_csv(previous_path)
        previous = previous[(previous.signal_horizon_s == 0.1) & (previous.post_fill_horizon_s == 1800.0)
                            & previous.order_ttl_s.isin(TTLS_S)][
            ["split", "order_ttl_s", "scored_fills", "net_sum_usd", "net_ev_usd", "positive_day_rate"]
        ].rename(columns={"order_ttl_s": "ttl_s", "scored_fills": "old_scored_fills",
                          "net_sum_usd": "old_net_sum_usd", "net_ev_usd": "old_net_ev_usd",
                          "positive_day_rate": "old_positive_day_rate"})
        comparison = summary.merge(previous, on=["split", "ttl_s"], how="left")
        comparison["net_change_from_fifo_fix_usd"] = comparison.net_sum_usd - comparison.old_net_sum_usd
        comparison.to_csv(OUTPUT / "frozen_ml_old_vs_conservative.csv", index=False)
    breakdown_rows = []
    all_blotter["spread_bucket"] = pd.cut(all_blotter.spread_ticks, bins=[-np.inf, 1, 2, 4, np.inf], labels=["1", "2", "3-4", "5+"])
    for (split, ttl), block in all_blotter.groupby(["split", "ttl_s"], observed=True):
        for dimension in ["side", "session", "spread_bucket"]:
            for value, subset in block.groupby(dimension, observed=True):
                breakdown_rows.append({"split": split, "ttl_s": ttl, "dimension": dimension, "value": str(value),
                                       **pnl_metrics(subset.net_usd.to_numpy(), subset.day.to_numpy())})
    pd.DataFrame(breakdown_rows).to_csv(OUTPUT / "frozen_ml_breakdowns.csv", index=False)
    return {"summary": summary.to_dict(orient="records"), "feature_count": int(len(schema)),
            "mfe_mae_note": "MFE/MAE are conservative diagnostics on the 14 post-fill observation grid, not continuous-event extrema."}


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    train = load_trap_split(MONTHS[:8])
    june = load_trap_split([202606])
    july = load_trap_split([202607])
    splits = [("train", train), ("june", june), ("july", july)]
    trap_lifetime_and_policy(splits)
    trap_maker_matrix(splits)
    trap_candidate_blotter(splits)
    trap_monthly()
    frozen = frozen_audit()
    metrics = {"trap_events": {name: int(len(data["rows"])) for name, data in splits}, "frozen_ml": frozen,
               "untouched_shadow": "BLOCKED: local data ends 2026-07-30; August/September MBO not present."}
    (OUTPUT / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")
    print(json.dumps(metrics, indent=2, default=float))


if __name__ == "__main__":
    main()
