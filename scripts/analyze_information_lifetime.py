from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from analyze_fifo_horizon import (
    BASE_COST,
    BASE_LATENCY_MS,
    GC_MULTIPLIER,
    HORIZON_COUNT,
    MONTHS,
    PRICE_SCALE,
    TEST_MONTH,
    TRAIN_MONTHS,
    VALID_MONTH,
    load_month,
    target,
    valid_mask,
)


REFERENCE_HORIZON = 4  # 1 second, fixed before inspecting the curve.
GLOBAL_COOLDOWN_NS = 1_800_000_000_000
QUANTILES = (0.01, 0.05, 0.10)


def args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, default=Path("artifacts/features"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/reports/information_lifetime"))
    return parser.parse_args()


def model() -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        objective="huber", n_estimators=140, learning_rate=0.04, num_leaves=31,
        max_depth=7, min_child_samples=500, subsample=0.8, colsample_bytree=0.8,
        reg_lambda=2.0, random_state=173, n_jobs=-1, verbosity=-1,
        deterministic=True, force_col_wise=True,
    )


def fit_score(x: np.ndarray, rows: np.ndarray, horizon: int) -> lgb.LGBMRegressor:
    good, y, _, _ = target(rows, horizon)
    result = model()
    result.fit(x[good], y[good])
    return result


def independent(ts: np.ndarray, eligible: np.ndarray, cooldown: int = GLOBAL_COOLDOWN_NS) -> np.ndarray:
    chosen: list[int] = []
    next_ts = 0
    for index in np.flatnonzero(eligible):
        now = int(ts[index])
        if now >= next_ts:
            chosen.append(int(index))
            next_ts = now + cooldown
    return np.asarray(chosen, dtype=np.int64)


def bootstrap_blocks(
    score: np.ndarray, y: np.ndarray, values: np.ndarray, days: np.ndarray, seed: int = 991
) -> tuple[float, float, float, float]:
    unique = np.unique(days)
    if len(unique) < 2 or len(score) < 5:
        return np.nan, np.nan, np.nan, np.nan
    by_day = [np.flatnonzero(days == day) for day in unique]
    rng = np.random.default_rng(seed)
    ics = np.empty(500)
    means = np.empty(500)
    for iteration in range(500):
        blocks = rng.integers(0, len(by_day), len(by_day))
        idx = np.concatenate([by_day[block] for block in blocks])
        ics[iteration] = spearmanr(score[idx], y[idx]).statistic if len(idx) >= 5 else np.nan
        means[iteration] = np.mean(values[idx])
    return (*np.nanquantile(ics, [0.025, 0.975]), *np.nanquantile(means, [0.025, 0.975]))


def bootstrap_mean_days(values: np.ndarray, days: np.ndarray, seed: int = 992) -> tuple[float, float]:
    unique, inverse = np.unique(days, return_inverse=True)
    if len(unique) < 2 or len(values) < 2:
        return np.nan, np.nan
    sums = np.bincount(inverse, weights=values)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(seed)
    selected = rng.integers(0, len(unique), size=(1000, len(unique)))
    means = sums[selected].sum(axis=1) / counts[selected].sum(axis=1)
    return tuple(float(value) for value in np.quantile(means, [0.025, 0.975]))


def fixed_groups(score: np.ndarray, ts: np.ndarray, lower_upper: dict[float, tuple[float, float]]) -> dict[str, np.ndarray]:
    groups = {"all": independent(ts, np.isfinite(score))}
    for quantile, (lower, upper) in lower_upper.items():
        label = int(quantile * 100)
        groups[f"top_{label}pct"] = independent(ts, np.isfinite(score) & (score >= upper))
        groups[f"bottom_{label}pct"] = independent(ts, np.isfinite(score) & (score <= lower))
    return groups


def lifetime_rows(
    split: str,
    rows: np.ndarray,
    ts: np.ndarray,
    days: np.ndarray,
    score: np.ndarray,
    horizons: np.ndarray,
    thresholds: dict[float, tuple[float, float]],
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    groups = fixed_groups(score, ts, thresholds)
    for horizon in range(HORIZON_COUNT):
        good, mid_move, long_pnl, short_pnl = target(rows, horizon)
        direction = np.where(score >= 0, 1.0, -1.0)
        signed_mid = direction * mid_move
        executable = np.where(direction > 0, long_pnl, short_pnl)
        all_idx = groups["all"]
        all_idx = all_idx[good[all_idx]]
        ic = spearmanr(score[all_idx], mid_move[all_idx]).statistic if len(all_idx) >= 5 else np.nan
        ic_lo, ic_hi, _, _ = bootstrap_blocks(
            score[all_idx], mid_move[all_idx], executable[all_idx], days[all_idx]
        ) if len(all_idx) else (np.nan,) * 4
        for group, group_idx in groups.items():
            idx = group_idx[good[group_idx]]
            if group.startswith("top"):
                group_mid = mid_move[idx]
                group_exec = long_pnl[idx]
            elif group.startswith("bottom"):
                group_mid = -mid_move[idx]
                group_exec = short_pnl[idx]
            else:
                group_mid = signed_mid[idx]
                group_exec = executable[idx]
            if len(idx):
                daily = pd.Series(group_exec - BASE_COST).groupby(days[idx]).sum()
                ev_lo, ev_hi = bootstrap_mean_days(group_exec - BASE_COST, days[idx])
            else:
                daily = pd.Series(dtype=float)
                ev_lo = ev_hi = np.nan
            output.append({
                "split": split, "reference_score_horizon_s": 1.0,
                "horizon_s": float(horizons[horizon]) / 1e9, "group": group,
                "fixed_event_set_count": int(len(group_idx)), "scored_independent_events": int(len(idx)),
                "ic": float(ic), "ic_ci_low": float(ic_lo), "ic_ci_high": float(ic_hi),
                "signed_mid_markout_mean_usd": float(np.mean(group_mid)) if len(idx) else np.nan,
                "signed_executable_bbo_mean_usd": float(np.mean(group_exec)) if len(idx) else np.nan,
                "gross_ev_usd": float(np.mean(group_exec)) if len(idx) else np.nan,
                "net_ev_usd": float(np.mean(group_exec - BASE_COST)) if len(idx) else np.nan,
                "net_ev_ci_low": float(ev_lo), "net_ev_ci_high": float(ev_hi),
                "net_sum_usd": float(np.sum(group_exec - BASE_COST)) if len(idx) else 0.0,
                "positive_day_rate": float(np.mean(daily.to_numpy() > 0)) if len(daily) else np.nan,
            })
    return output


def simulate_maker_cell(
    rows: np.ndarray,
    days: np.ndarray,
    score: np.ndarray,
    lower: float,
    upper: float,
    ttl_ns: int,
    post_horizon: int,
    post_ns: int,
) -> dict[str, object]:
    next_free = 0
    attempts = fills = races = unscored = 0
    pnl: list[float] = []
    pnl_days: list[int] = []
    ages: list[float] = []
    eligible = np.isfinite(score) & ((score <= lower) | (score >= upper)) & (rows["entry_valid"] == 1)
    bid_valid = valid_mask(rows, post_horizon, "bid_markout_valid_mask")
    ask_valid = valid_mask(rows, post_horizon, "ask_markout_valid_mask")
    cancel_latency = BASE_LATENCY_MS * 1_000_000
    for index in np.flatnonzero(eligible):
        arrival = int(rows["arrival_ts"][index])
        if arrival < next_free:
            continue
        attempts += 1
        side = 1 if score[index] >= upper else -1
        fill = int(rows["bid_fill_ts"][index] if side == 1 else rows["ask_fill_ts"][index])
        cancel_sent = arrival + ttl_ns
        cancel_ack = cancel_sent + cancel_latency
        if fill == 0 or fill > cancel_ack:
            next_free = cancel_ack
            continue
        fills += 1
        races += int(fill > cancel_sent)
        ages.append((fill - arrival) / 1e9)
        next_free = fill + post_ns
        mark_valid = bool(bid_valid[index] if side == 1 else ask_valid[index])
        if not mark_valid:
            unscored += 1
            continue
        if side == 1:
            gross = float(rows["bid_markout_bid_px"][index, post_horizon] - rows["bid_price_px"][index]) / PRICE_SCALE * GC_MULTIPLIER
        else:
            gross = float(rows["ask_price_px"][index] - rows["ask_markout_ask_px"][index, post_horizon]) / PRICE_SCALE * GC_MULTIPLIER
        pnl.append(gross - BASE_COST)
        pnl_days.append(int(days[index]))
    daily = pd.Series(pnl).groupby(pnl_days).sum() if pnl else pd.Series(dtype=float)
    return {
        "attempts": attempts, "fills": fills, "scored_fills": len(pnl), "cancel_race_fills": races,
        "unscored_fills": unscored, "fill_rate": fills / attempts if attempts else np.nan,
        "signal_age_at_fill_mean_s": float(np.mean(ages)) if ages else np.nan,
        "signal_age_at_fill_median_s": float(np.median(ages)) if ages else np.nan,
        "signal_age_at_fill_p90_s": float(np.quantile(ages, 0.9)) if ages else np.nan,
        "net_ev_usd": float(np.mean(pnl)) if pnl else np.nan,
        "net_sum_usd": float(np.sum(pnl)) if pnl else 0.0,
        "positive_day_rate": float(np.mean(daily.to_numpy() > 0)) if len(daily) else np.nan,
    }


def main() -> None:
    cfg = args()
    cfg.output.mkdir(parents=True, exist_ok=True)
    data = [load_month(cfg.features, month) for month in MONTHS]
    train = [item for item in data if item["month"] in TRAIN_MONTHS]
    valid = next(item for item in data if item["month"] == VALID_MONTH)
    test = next(item for item in data if item["month"] == TEST_MONTH)
    horizons = valid["horizons"]

    # Causal expanding-month OOF score for the train curve.
    train_score_parts: list[np.ndarray] = []
    train_rows_parts: list[np.ndarray] = []
    train_ts_parts: list[np.ndarray] = []
    train_day_parts: list[np.ndarray] = []
    for index in range(1, len(train)):
        history_x = np.concatenate([item["x"] for item in train[:index]])
        history_rows = np.concatenate([item["base"] for item in train[:index]])
        current = train[index]
        fitted = fit_score(history_x, history_rows, REFERENCE_HORIZON)
        train_score_parts.append(fitted.predict(current["x"]).astype(np.float64))
        train_rows_parts.append(current["base"])
        train_ts_parts.append(current["ts"])
        train_day_parts.append(current["day"])
        print(f"fixed OOF {current['month']} done", flush=True)
    train_score = np.concatenate(train_score_parts)
    train_rows = np.concatenate(train_rows_parts)
    train_ts = np.concatenate(train_ts_parts)
    train_days = np.concatenate(train_day_parts)
    thresholds = {
        quantile: (float(np.quantile(train_score, quantile)), float(np.quantile(train_score, 1 - quantile)))
        for quantile in QUANTILES
    }

    all_train_x = np.concatenate([item["x"] for item in train])
    all_train_rows = np.concatenate([item["base"] for item in train])
    final_fixed = fit_score(all_train_x, all_train_rows, REFERENCE_HORIZON)
    valid_score = final_fixed.predict(valid["x"]).astype(np.float64)
    test_score = final_fixed.predict(test["x"]).astype(np.float64)
    lifetime = []
    lifetime.extend(lifetime_rows("train_oof", train_rows, train_ts, train_days, train_score, horizons, thresholds))
    lifetime.extend(lifetime_rows("june", valid["base"], valid["ts"], valid["day"], valid_score, horizons, thresholds))
    lifetime.extend(lifetime_rows("july", test["base"], test["ts"], test["day"], test_score, horizons, thresholds))
    lifetime_frame = pd.DataFrame(lifetime)
    lifetime_frame.to_csv(cfg.output / "fixed_score_lifetime.csv", index=False)

    # Separate horizon-specific model search and full maker timing matrix.
    matrix: list[dict[str, object]] = []
    model_summary: list[dict[str, object]] = []
    for signal_horizon in range(HORIZON_COUNT):
        fitted = fit_score(all_train_x, all_train_rows, signal_horizon)
        train_prediction = fitted.predict(all_train_x).astype(np.float64)
        lower = float(np.quantile(train_prediction, 0.01))
        upper = float(np.quantile(train_prediction, 0.99))
        for split, item in [("june", valid), ("july", test)]:
            prediction = fitted.predict(item["x"]).astype(np.float64)
            good, y, _, _ = target(item["base"], signal_horizon)
            score_ic = spearmanr(prediction[good], y[good]).statistic
            model_summary.append({
                "split": split, "signal_horizon_s": float(horizons[signal_horizon]) / 1e9,
                "ic_at_own_horizon": float(score_ic), "lower_1pct": lower, "upper_1pct": upper,
            })
            for ttl_ns in horizons:
                for post_horizon, post_ns in enumerate(horizons):
                    cell = simulate_maker_cell(
                        item["base"], item["day"], prediction, lower, upper,
                        int(ttl_ns), post_horizon, int(post_ns),
                    )
                    matrix.append({
                        "split": split,
                        "signal_horizon_s": float(horizons[signal_horizon]) / 1e9,
                        "order_ttl_s": float(ttl_ns) / 1e9,
                        "post_fill_horizon_s": float(post_ns) / 1e9,
                        **cell,
                    })
        print(f"maker signal horizon {signal_horizon + 1}/{HORIZON_COUNT} done", flush=True)
    matrix_frame = pd.DataFrame(matrix)
    matrix_frame.to_csv(cfg.output / "maker_timing_matrix.csv", index=False)
    pd.DataFrame(model_summary).to_csv(cfg.output / "horizon_specific_models.csv", index=False)

    all_group = lifetime_frame[lifetime_frame.group == "all"]
    july_all = all_group[all_group.split == "july"]
    max_abs_ic = float(july_all.ic.abs().max())
    june_matrix = matrix_frame[(matrix_frame.split == "june") & (matrix_frame.scored_fills >= 20)]
    best = june_matrix.sort_values("net_sum_usd", ascending=False).iloc[0]
    matching_test = matrix_frame[
        (matrix_frame.split == "july")
        & (matrix_frame.signal_horizon_s == best.signal_horizon_s)
        & (matrix_frame.order_ttl_s == best.order_ttl_s)
        & (matrix_frame.post_fill_horizon_s == best.post_fill_horizon_s)
    ].iloc[0]
    metrics = {
        "fixed_score_reference_horizon_s": 1.0,
        "fixed_score_max_abs_july_ic": max_abs_ic,
        "maker_selected_on_june": best.to_dict(),
        "maker_same_cell_july": matching_test.to_dict(),
        "thresholds_from_train_oof": {str(key): list(value) for key, value in thresholds.items()},
    }
    (cfg.output / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")
    report = f"""# Clean information-lifetime experiment

## Design

- Main decay curve uses one LightGBM score trained only for the predeclared 1s mid-price target.
- The same score, fixed train-derived 1/5/10% tails, and fixed 30-minute-independent event sets are evaluated at all 14 horizons.
- Train is causal expanding-month OOF (November–May); June and July use one model fitted on October–May.
- `fixed_score_lifetime.csv` contains IC + daily-block 95% CI, signed mid markout, executable-BBO markout, gross/net EV, separate top/bottom 1/5/10%, event counts and positive-day rate.
- Horizon-specific models are isolated in `horizon_specific_models.csv`; they are not used to claim lifetime.
- Maker timing is separated into `signal_horizon × order_TTL × post_fill_horizon`; actual signal age at fill is reported in every cell.

## Result before event-driven trap

Maximum absolute July IC of the fixed score over the curve: **{max_abs_ic:.4f}**. The best maker cell selected only on June was signal={best.signal_horizon_s:g}s, TTL={best.order_ttl_s:g}s, post-fill={best.post_fill_horizon_s:g}s: June net ${best.net_sum_usd:,.2f}; the identical July cell net ${matching_test.net_sum_usd:,.2f}. This is still development research, not an untouched holdout.

The separate event-driven absorption/trap result is appended after its raw-MBO replay.
"""
    (cfg.output / "information_lifetime.md").write_text(report, encoding="utf-8")
    print(json.dumps(metrics, indent=2, default=float))


if __name__ == "__main__":
    main()
