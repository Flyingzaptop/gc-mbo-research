from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl


NS_SECOND = 1_000_000_000
PRICE_SCALE = 1_000_000_000.0
TICK_USD = 0.10


def rolling_sum(values: np.ndarray, window: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    cumulative = np.empty(len(values) + 1, dtype=np.float64)
    cumulative[0] = 0.0
    np.cumsum(values, out=cumulative[1:])
    index = np.arange(len(values), dtype=np.int64)
    start = np.maximum(index + 1 - window, 0)
    return cumulative[index + 1] - cumulative[start]


def rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    count = np.minimum(np.arange(1, len(values) + 1), window)
    return rolling_sum(values, window) / count


def rolling_std(values: np.ndarray, window: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    mean = rolling_mean(values, window)
    mean_square = rolling_mean(values * values, window)
    return np.sqrt(np.maximum(mean_square - mean * mean, 0.0))


def rolling_ratio(positive: np.ndarray, negative: np.ndarray, window: int) -> np.ndarray:
    pos = rolling_sum(positive, window)
    neg = rolling_sum(negative, window)
    return (pos - neg) / np.maximum(pos + neg, 1.0)


def rolling_max(values: np.ndarray, window: int) -> np.ndarray:
    return pl.Series(values).rolling_max(window_size=window, min_samples=1).to_numpy()


def rolling_min(values: np.ndarray, window: int) -> np.ndarray:
    return pl.Series(values).rolling_min(window_size=window, min_samples=1).to_numpy()


def lag(values: np.ndarray, periods: int) -> np.ndarray:
    output = np.empty_like(values)
    output[:periods] = values[0]
    output[periods:] = values[:-periods]
    return output


def _block_geometry(rows: np.ndarray, warmup: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    continuity = (
        (np.diff(rows["ts"].astype(np.int64)) == NS_SECOND)
        & (rows["symbol"][1:] == rows["symbol"][:-1])
    )
    starts = np.flatnonzero(np.r_[True, ~continuity])
    ends = np.r_[starts[1:] - 1, len(rows) - 1]
    block_end = np.empty(len(rows), dtype=np.int64)
    age = np.empty(len(rows), dtype=np.int32)
    for start, end in zip(starts, ends):
        block_end[start : end + 1] = end
        age[start : end + 1] = np.arange(end - start + 1, dtype=np.int32)
    valid = (
        (rows["book_valid"] == 1)
        & (rows["ask_px"] > rows["bid_px"])
        & (age >= warmup)
    )
    return valid, block_end, age


@dataclass(frozen=True)
class MboRuleState:
    ts: np.ndarray
    symbol: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    mid: np.ndarray
    spread_ticks: np.ndarray
    valid: np.ndarray
    block_end: np.ndarray
    block_age: np.ndarray
    qimb1: np.ndarray
    qimb5: np.ndarray
    qimb10: np.ndarray
    micro_signal: np.ndarray
    trade_imb: dict[int, np.ndarray]
    trade_volume: dict[int, np.ndarray]
    volume_shock: dict[int, np.ndarray]
    book_flow: dict[int, np.ndarray]
    cancel_flow: dict[int, np.ndarray]
    momentum: dict[int, np.ndarray]
    past_high: dict[int, np.ndarray]
    past_low: dict[int, np.ndarray]
    rolling_range_ticks: dict[int, np.ndarray]
    ema: dict[int, np.ndarray]
    recent_high5: np.ndarray
    recent_low5: np.ndarray
    mean30: np.ndarray
    vol60: np.ndarray
    bid5_ratio: np.ndarray
    ask5_ratio: np.ndarray


def build_rule_state(rows: np.ndarray, warmup: int = 300) -> MboRuleState:
    bid = rows["bid_px"].astype(np.float64) / PRICE_SCALE
    ask = rows["ask_px"].astype(np.float64) / PRICE_SCALE
    mid = (bid + ask) * 0.5
    spread_ticks = (ask - bid) / TICK_USD
    valid, block_end, block_age = _block_geometry(rows, warmup)

    def imbalance(bid_name: str, ask_name: str) -> np.ndarray:
        bid_value = rows[bid_name].astype(np.float64)
        ask_value = rows[ask_name].astype(np.float64)
        return (bid_value - ask_value) / np.maximum(bid_value + ask_value, 1.0)

    qimb1 = imbalance("bid_size_1", "ask_size_1")
    qimb5 = imbalance("bid_size_5", "ask_size_5")
    qimb10 = imbalance("bid_size_10", "ask_size_10")
    bid1 = rows["bid_size_1"].astype(np.float64)
    ask1 = rows["ask_size_1"].astype(np.float64)
    micro = (bid1 * ask + ask1 * bid) / np.maximum(bid1 + ask1, 1.0)
    micro_signal = np.clip((micro - mid) / np.maximum((ask - bid) * 0.5, 1e-9), -1.0, 1.0)

    buy = rows["trade_buy"].astype(np.float64)
    sell = rows["trade_sell"].astype(np.float64)
    add_bid = rows["add_bid"].astype(np.float64)
    add_ask = rows["add_ask"].astype(np.float64)
    cancel_bid = rows["cancel_bid"].astype(np.float64)
    cancel_ask = rows["cancel_ask"].astype(np.float64)
    modify_bid = rows["modify_bid_delta"].astype(np.float64)
    modify_ask = rows["modify_ask_delta"].astype(np.float64)
    bullish_book = add_bid + cancel_ask + np.maximum(modify_bid, 0) + np.maximum(-modify_ask, 0)
    bearish_book = add_ask + cancel_bid + np.maximum(modify_ask, 0) + np.maximum(-modify_bid, 0)

    trade_imb: dict[int, np.ndarray] = {}
    trade_volume: dict[int, np.ndarray] = {}
    volume_shock: dict[int, np.ndarray] = {}
    book_flow: dict[int, np.ndarray] = {}
    cancel_flow: dict[int, np.ndarray] = {}
    baseline_trade = rolling_mean(buy + sell, 300)
    for window in (5, 10, 15, 30, 60):
        trade_imb[window] = rolling_ratio(buy, sell, window)
        trade_volume[window] = rolling_sum(buy + sell, window)
        volume_shock[window] = trade_volume[window] / np.maximum(baseline_trade * window, 1.0)
        book_flow[window] = rolling_ratio(bullish_book, bearish_book, window)
        cancel_flow[window] = rolling_ratio(cancel_ask, cancel_bid, window)

    returns = np.diff(mid, prepend=mid[0]) / TICK_USD
    momentum = {
        window: (mid - lag(mid, window)) / TICK_USD
        for window in (5, 15, 30, 60, 300, 900, 1_800)
    }
    past_high: dict[int, np.ndarray] = {}
    past_low: dict[int, np.ndarray] = {}
    rolling_range_ticks: dict[int, np.ndarray] = {}
    for window in (30, 60, 120, 300, 900, 1_800, 3_600):
        high = rolling_max(mid, window)
        low = rolling_min(mid, window)
        past_high[window] = lag(high, 1)
        past_low[window] = lag(low, 1)
        rolling_range_ticks[window] = (high - low) / TICK_USD

    ema = {
        span: pl.Series(mid).ewm_mean(span=span, adjust=False).to_numpy()
        for span in (60, 300, 900, 1_800)
    }

    bid5 = rows["bid_size_5"].astype(np.float64)
    ask5 = rows["ask_size_5"].astype(np.float64)
    bid5_ratio = bid5 / np.maximum(rolling_mean(lag(bid5, 1), 60), 1.0)
    ask5_ratio = ask5 / np.maximum(rolling_mean(lag(ask5, 1), 60), 1.0)

    return MboRuleState(
        ts=rows["ts"].astype(np.uint64),
        symbol=rows["symbol"].astype(np.uint64),
        bid=bid,
        ask=ask,
        mid=mid,
        spread_ticks=spread_ticks,
        valid=valid,
        block_end=block_end,
        block_age=block_age,
        qimb1=qimb1,
        qimb5=qimb5,
        qimb10=qimb10,
        micro_signal=micro_signal,
        trade_imb=trade_imb,
        trade_volume=trade_volume,
        volume_shock=volume_shock,
        book_flow=book_flow,
        cancel_flow=cancel_flow,
        momentum=momentum,
        past_high=past_high,
        past_low=past_low,
        rolling_range_ticks=rolling_range_ticks,
        ema=ema,
        recent_high5=rolling_max(mid, 5),
        recent_low5=rolling_min(mid, 5),
        mean30=rolling_mean(mid, 30),
        vol60=rolling_std(returns, 60),
        bid5_ratio=bid5_ratio,
        ask5_ratio=ask5_ratio,
    )


def persistent_direction(direction: np.ndarray, seconds: int = 2) -> np.ndarray:
    output = direction.astype(np.int8, copy=True)
    for shift in range(1, seconds):
        previous = np.roll(direction, shift)
        output[(direction == 0) | (previous != direction)] = 0
    output[:seconds] = 0
    return output


def onset_direction(direction: np.ndarray) -> np.ndarray:
    output = direction.astype(np.int8, copy=True)
    previous = np.roll(direction, 1)
    output[(direction == 0) | (previous == direction)] = 0
    output[0] = 0
    return output


def entry_direction(state: MboRuleState, rule: dict[str, Any]) -> np.ndarray:
    family = rule["family"]
    p = rule["entry"]
    direction = np.zeros(len(state.mid), dtype=np.int8)
    spread_ok = state.spread_ticks <= p.get("max_spread_ticks", 10.0)

    if family == "flow_breakout":
        window = int(p["window"])
        breakout_window = int(p["breakout_window"])
        aggressor = np.sign(state.trade_imb[window]).astype(np.int8)
        breakout = np.where(
            aggressor > 0,
            state.mid >= state.past_high[breakout_window],
            state.mid <= state.past_low[breakout_window],
        )
        mask = (
            state.valid
            & spread_ok
            & (aggressor != 0)
            & (np.abs(state.trade_imb[window]) >= p["trade_imbalance"])
            & (state.volume_shock[window] >= p["volume_shock"])
            & (aggressor * state.qimb5 >= p["queue_imbalance"])
            & (aggressor * state.micro_signal >= p["micro_signal"])
            & (aggressor * state.book_flow[window] >= p["book_flow"])
            & breakout
        )
        direction[mask] = aggressor[mask]

    elif family == "absorption_reversal":
        window = int(p["window"])
        extreme_window = int(p["extreme_window"])
        aggressor = np.sign(state.trade_imb[window]).astype(np.int8)
        swept = np.where(
            aggressor > 0,
            state.recent_high5 >= state.past_high[extreme_window],
            state.recent_low5 <= state.past_low[extreme_window],
        )
        retrace = np.where(
            aggressor > 0,
            (state.recent_high5 - state.mid) / TICK_USD,
            (state.mid - state.recent_low5) / TICK_USD,
        )
        fade = -aggressor
        mask = (
            state.valid
            & spread_ok
            & (aggressor != 0)
            & (np.abs(state.trade_imb[window]) >= p["trade_imbalance"])
            & (state.volume_shock[window] >= p["volume_shock"])
            & swept
            & (retrace >= p["retrace_ticks"])
            & (fade * state.qimb5 >= p["queue_imbalance"])
            & (fade * state.micro_signal >= p["micro_signal"])
            & (fade * state.book_flow[5] >= p["book_flow"])
        )
        direction[mask] = fade[mask]

    elif family == "failed_breakout":
        extreme_window = int(p["extreme_window"])
        failed_high = (
            (state.recent_high5 >= state.past_high[extreme_window])
            & ((state.recent_high5 - state.mid) / TICK_USD >= p["retrace_ticks"])
        )
        failed_low = (
            (state.recent_low5 <= state.past_low[extreme_window])
            & ((state.mid - state.recent_low5) / TICK_USD >= p["retrace_ticks"])
        )
        raw = np.where(failed_low & ~failed_high, 1, np.where(failed_high & ~failed_low, -1, 0)).astype(np.int8)
        mask = (
            state.valid
            & spread_ok
            & (raw != 0)
            & (raw * state.trade_imb[5] >= p["trade_imbalance"])
            & (raw * state.qimb5 >= p["queue_imbalance"])
            & (raw * state.micro_signal >= p["micro_signal"])
        )
        direction[mask] = raw[mask]

    elif family == "liquidity_vacuum":
        long_raw = (
            (state.ask5_ratio <= p["vacuum_ratio"])
            & (state.bid5_ratio >= p["support_ratio"])
        )
        short_raw = (
            (state.bid5_ratio <= p["vacuum_ratio"])
            & (state.ask5_ratio >= p["support_ratio"])
        )
        raw = np.where(long_raw & ~short_raw, 1, np.where(short_raw & ~long_raw, -1, 0)).astype(np.int8)
        breakout_window = int(p["breakout_window"])
        breakout = np.where(
            raw > 0,
            state.mid >= state.past_high[breakout_window],
            state.mid <= state.past_low[breakout_window],
        )
        mask = (
            state.valid
            & spread_ok
            & (raw != 0)
            & (raw * state.qimb5 >= p["queue_imbalance"])
            & (raw * state.micro_signal >= p["micro_signal"])
            & (raw * state.trade_imb[5] >= p["trade_imbalance"])
            & (raw * state.cancel_flow[10] >= p["cancel_flow"])
            & (raw * state.momentum[5] >= p["momentum_ticks"])
            & breakout
        )
        direction[mask] = raw[mask]

    elif family == "donchian_flow":
        breakout_window = int(p["breakout_window"])
        long_raw = state.mid >= state.past_high[breakout_window] + p["breakout_ticks"] * TICK_USD
        short_raw = state.mid <= state.past_low[breakout_window] - p["breakout_ticks"] * TICK_USD
        raw = np.where(long_raw & ~short_raw, 1, np.where(short_raw & ~long_raw, -1, 0)).astype(np.int8)
        slow_trend = state.ema[300] - state.ema[900]
        range_ticks = np.maximum(state.rolling_range_ticks[breakout_window], 1.0)
        efficiency = raw * state.momentum[breakout_window] / range_ticks
        mask = (
            state.valid
            & (state.block_age >= breakout_window)
            & spread_ok
            & (raw != 0)
            & (raw * slow_trend >= p["slow_trend_ticks"] * TICK_USD)
            & (raw * state.trade_imb[60] >= p["trade_imbalance"])
            & (raw * state.book_flow[60] >= p["book_flow"])
            & (state.volume_shock[60] >= p["volume_shock"])
            & (efficiency >= p["range_efficiency"])
        )
        direction[mask] = raw[mask]

    elif family == "ema_pullback":
        fast = int(p["fast_span"])
        slow = int(p["slow_span"])
        trend = np.sign(state.ema[fast] - state.ema[slow]).astype(np.int8)
        previous_mid = lag(state.mid, 1)
        previous_fast = lag(state.ema[fast], 1)
        recross = np.where(
            trend > 0,
            (previous_mid <= previous_fast) & (state.mid > state.ema[fast]),
            (previous_mid >= previous_fast) & (state.mid < state.ema[fast]),
        )
        separation = trend * (state.ema[fast] - state.ema[slow]) / TICK_USD
        mask = (
            state.valid
            & (state.block_age >= slow)
            & spread_ok
            & (trend != 0)
            & recross
            & (separation >= p["minimum_separation_ticks"])
            & (trend * state.momentum[300] >= p["momentum_300_ticks"])
            & (trend * state.trade_imb[60] >= p["trade_imbalance"])
            & (trend * state.micro_signal >= p["micro_signal"])
        )
        direction[mask] = trend[mask]

    elif family == "compression_breakout":
        compression_window = int(p["compression_window"])
        regime_window = int(p["regime_window"])
        long_raw = state.mid >= state.past_high[compression_window] + p["breakout_ticks"] * TICK_USD
        short_raw = state.mid <= state.past_low[compression_window] - p["breakout_ticks"] * TICK_USD
        raw = np.where(long_raw & ~short_raw, 1, np.where(short_raw & ~long_raw, -1, 0)).astype(np.int8)
        compression = lag(state.rolling_range_ticks[compression_window], 1) / np.maximum(
            lag(state.rolling_range_ticks[regime_window], 1), 1.0
        )
        mask = (
            state.valid
            & (state.block_age >= regime_window)
            & spread_ok
            & (raw != 0)
            & (compression <= p["maximum_range_ratio"])
            & (raw * state.trade_imb[60] >= p["trade_imbalance"])
            & (raw * state.book_flow[60] >= p["book_flow"])
            & (state.volume_shock[60] >= p["volume_shock"])
        )
        direction[mask] = raw[mask]
    else:
        raise ValueError(f"Unknown rule family: {family}")

    persistent = persistent_direction(direction, int(p.get("persistence_seconds", 2)))
    return onset_direction(persistent)


def _first_true(mask: np.ndarray) -> int | None:
    hits = np.flatnonzero(mask)
    return int(hits[0]) if len(hits) else None


def simulate_rule(
    state: MboRuleState,
    rule: dict[str, Any],
    *,
    commission_per_side_usd: float = 0.25,
    position_oz: float = 1.0,
) -> pl.DataFrame:
    signals = entry_direction(state, rule)
    candidates = np.flatnonzero(signals != 0)
    exit_rule = rule["exit"]
    records: list[dict[str, Any]] = []
    available_from = 0
    for signal_index in candidates:
        signal_index = int(signal_index)
        if signal_index < available_from:
            continue
        entry = signal_index + 1
        if entry >= len(state.mid) or entry > state.block_end[signal_index] or not state.valid[entry]:
            continue
        direction = int(signals[signal_index])
        entry_price = float(state.ask[entry] if direction > 0 else state.bid[entry])
        volatility_risk = (
            state.rolling_range_ticks[300][entry]
            if exit_rule.get("risk_source") == "range300"
            else state.vol60[entry] * np.sqrt(60.0)
        )
        stop_ticks = float(
            np.clip(
                max(
                    exit_rule["stop_floor_ticks"],
                    exit_rule["stop_volatility_multiple"] * volatility_risk,
                ),
                exit_rule["stop_floor_ticks"],
                exit_rule["stop_cap_ticks"],
            )
        )
        maximum = min(
            int(state.block_end[entry]),
            entry + int(exit_rule.get("maximum_hold_seconds", 3_600)),
        )
        start = min(entry + int(exit_rule.get("minimum_hold_seconds", 3)), maximum)
        index = np.arange(start, maximum + 1, dtype=np.int64)
        if not len(index):
            continue
        liquidation = state.bid[index] if direction > 0 else state.ask[index]
        stop = direction * (liquidation - entry_price) / TICK_USD <= -stop_ticks
        exit_flow_window = int(exit_rule.get("flow_window", 5))
        pressure_reversal = (
            (direction * state.trade_imb[exit_flow_window][index] <= -exit_rule["flow_reversal"])
            & (direction * state.micro_signal[index] <= exit_rule.get("micro_reversal", 0.0))
        )
        if len(pressure_reversal) > 1:
            pressure_reversal = pressure_reversal & np.r_[False, pressure_reversal[:-1]]

        target = np.zeros(len(index), dtype=bool)
        anchor = float(state.mean30[signal_index])
        if rule["family"] in {"absorption_reversal", "failed_breakout"}:
            anchor_is_ahead = direction * (anchor - state.mid[entry]) > 0
            if anchor_is_ahead:
                target = direction * (state.mid[index] - anchor) >= 0

        trailing = np.zeros(len(index), dtype=bool)
        if "trailing_range_multiple" in exit_rule:
            signed_liquidation = direction * liquidation
            best = np.maximum.accumulate(signed_liquidation)
            trail_ticks = max(
                exit_rule.get("trailing_floor_ticks", 10.0),
                exit_rule["trailing_range_multiple"] * state.rolling_range_ticks[300][entry],
            )
            armed = (best - direction * entry_price) / TICK_USD >= exit_rule.get(
                "trailing_arm_ticks", trail_ticks
            )
            trailing = armed & ((best - signed_liquidation) / TICK_USD >= trail_ticks)

        ema_reversal = np.zeros(len(index), dtype=bool)
        if "ema_exit_fast" in exit_rule:
            ema_reversal = direction * (
                state.ema[int(exit_rule["ema_exit_fast"])][index]
                - state.ema[int(exit_rule["ema_exit_slow"])][index]
            ) <= 0

        exit_mask = stop | pressure_reversal | target | trailing | ema_reversal
        local_exit = _first_true(exit_mask)
        decision_exit = maximum if local_exit is None else int(index[local_exit])
        exit_reason = (
            "block_or_max_hold"
            if local_exit is None
            else "stop"
            if stop[local_exit]
            else "anchor"
            if target[local_exit]
            else "trailing"
            if trailing[local_exit]
            else "ema_reversal"
            if ema_reversal[local_exit]
            else "flow_reversal"
        )
        execute_exit = decision_exit
        if decision_exit < state.block_end[decision_exit]:
            execute_exit = decision_exit + 1
        exit_price = float(state.bid[execute_exit] if direction > 0 else state.ask[execute_exit])
        path_index = np.arange(entry, execute_exit + 1, dtype=np.int64)
        path_liquidation = state.bid[path_index] if direction > 0 else state.ask[path_index]
        path_pnl = (
            direction * (path_liquidation - entry_price) * position_oz
            - 2.0 * commission_per_side_usd
        )
        records.append(
            {
                "rule_id": rule["id"],
                "family": rule["family"],
                "direction": direction,
                "signal_index": signal_index,
                "entry_index": entry,
                "exit_index": execute_exit,
                "entry_ts": int(state.ts[entry]),
                "exit_ts": int(state.ts[execute_exit]),
                "duration_seconds": int(execute_exit - entry),
                "entry_price": entry_price,
                "exit_price": exit_price,
                "entry_spread_ticks": float(state.spread_ticks[entry]),
                "stop_ticks": stop_ticks,
                "exit_reason": exit_reason,
                "net_pnl_usd": float(path_pnl[-1]),
                "mae_usd": float(np.min(path_pnl)),
                "mfe_usd": float(np.max(path_pnl)),
                "utc_day": int(state.ts[entry] // np.uint64(86_400 * NS_SECOND)),
            }
        )
        available_from = execute_exit + int(exit_rule.get("cooldown_seconds", 5)) + 1
    return pl.DataFrame(records)


def summarize_trades(frame: pl.DataFrame) -> dict[str, Any]:
    if frame.is_empty():
        return {"trades": 0}
    pnl = frame["net_pnl_usd"].to_numpy()
    positive = pnl[pnl > 0].sum()
    negative = -pnl[pnl < 0].sum()
    days = frame.group_by("utc_day").agg(pl.col("net_pnl_usd").sum()).sort("utc_day")
    daily = days["net_pnl_usd"].to_numpy()
    equity = np.cumsum(pnl)
    drawdown = equity - np.maximum.accumulate(np.r_[0.0, equity])[-len(equity) :]
    return {
        "trades": int(frame.height),
        "days_traded": int(days.height),
        "total_pnl_usd": float(pnl.sum()),
        "mean_pnl_usd": float(pnl.mean()),
        "median_pnl_usd": float(np.median(pnl)),
        "win_rate_pct": float(100 * np.mean(pnl > 0)),
        "profit_factor": float(positive / negative) if negative > 0 else None,
        "maximum_drawdown_usd": float(drawdown.min()),
        "worst_trade_usd": float(pnl.min()),
        "median_mae_usd": float(frame["mae_usd"].median()),
        "p05_mae_usd": float(frame["mae_usd"].quantile(0.05)),
        "median_duration_seconds": float(frame["duration_seconds"].median()),
        "p90_duration_seconds": float(frame["duration_seconds"].quantile(0.90)),
        "positive_days_pct": float(100 * np.mean(daily > 0)),
        "worst_day_usd": float(daily.min()),
    }
