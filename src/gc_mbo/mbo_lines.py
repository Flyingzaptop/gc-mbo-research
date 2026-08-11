from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dataset import NS_SECOND, PRICE_SCALE, TICK_NANO
from .vwap_entry import ALL_TRADE_VWAP, _lag_change, _rolling_sum, _segments, _vwap_trade_totals


TICK_SIZE = TICK_NANO / PRICE_SCALE


@dataclass(frozen=True)
class MboLines:
    mid: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    vwap_5m: np.ndarray
    mechanical_vwap_120: np.ndarray
    mechanical_catch_fraction: np.ndarray
    microprice: np.ndarray
    flow_fair_value: np.ndarray
    persistent_microprice: np.ndarray
    liquidity_center: np.ndarray
    residual_flow_fair_value: np.ndarray
    pressure_score: np.ndarray
    absorption_replenishment_score: np.ndarray
    persistent_score: np.ndarray
    sweep_score: np.ndarray
    valid: np.ndarray


def _rolling_mean(values: np.ndarray, window: int, segment_start: np.ndarray) -> np.ndarray:
    count = np.minimum(np.arange(len(values)) - segment_start + 1, window)
    return _rolling_sum(values, window, segment_start) / np.maximum(count, 1)


def build_mbo_lines(rows: np.ndarray, *, horizon_seconds: int = 120) -> MboLines:
    """Build causal, deterministic price-equivalent MBO/VWAP diagnostics.

    Persistent depth and sweep lines are cadence-level proxies because the current
    binary cadence schema stores cumulative depth at 1/5/10 levels, not every
    individual level price and order lifetime.
    """
    ts = rows["ts"].astype(np.int64)
    segment_start, _ = _segments(ts, rows["symbol"])
    age = np.arange(len(rows)) - segment_start
    bid = rows["bid_px"].astype(np.float64) / PRICE_SCALE
    ask = rows["ask_px"].astype(np.float64) / PRICE_SCALE
    mid = (bid + ask) * 0.5

    volume, notional = _vwap_trade_totals(rows, segment_start, ALL_TRADE_VWAP)
    volume_300 = _rolling_sum(volume, 300, segment_start)
    notional_300 = _rolling_sum(notional, 300, segment_start)
    vwap = np.divide(
        notional_300,
        volume_300,
        out=np.full(len(rows), np.nan),
        where=volume_300 > 0,
    ) / PRICE_SCALE

    retained = 300 - horizon_seconds
    if retained <= 0:
        raise ValueError("horizon_seconds must be below 300 for rolling VWAP")
    outgoing_volume = volume_300 - _rolling_sum(volume, retained, segment_start)
    outgoing_notional = notional_300 - _rolling_sum(notional, retained, segment_start)
    expected_volume = _rolling_mean(volume, 60, segment_start) * horizon_seconds
    future_volume = np.maximum(volume_300 - outgoing_volume, 0) + expected_volume
    future_notional = (
        np.maximum(notional_300 - outgoing_notional, 0)
        + expected_volume * mid * PRICE_SCALE
    )
    mechanical = np.divide(
        future_notional,
        future_volume,
        out=vwap.copy(),
        where=future_volume > 0,
    ) / PRICE_SCALE
    gap = mid - vwap
    catch_fraction = np.divide(
        mechanical - vwap,
        gap,
        out=np.ones(len(rows), dtype=np.float64),
        where=np.abs(gap) > 1e-9,
    )

    bid_1 = rows["bid_size_1"].astype(np.float64)
    ask_1 = rows["ask_size_1"].astype(np.float64)
    microprice = (
        bid_1 * ask + ask_1 * bid
    ) / np.maximum(bid_1 + ask_1, 1)

    bid_10 = rows["bid_size_10"].astype(np.float64)
    ask_10 = rows["ask_size_10"].astype(np.float64)
    depth_10 = np.maximum(bid_10 + ask_10, 1)
    persistent_bid = np.minimum(bid_10, _rolling_mean(bid_10, 15, segment_start))
    persistent_ask = np.minimum(ask_10, _rolling_mean(ask_10, 15, segment_start))
    persistent_micro = (
        persistent_bid * ask + persistent_ask * bid
    ) / np.maximum(persistent_bid + persistent_ask, 1)

    add_bid = rows["add_bid"].astype(np.float64)
    add_ask = rows["add_ask"].astype(np.float64)
    cancel_bid = rows["cancel_bid"].astype(np.float64)
    cancel_ask = rows["cancel_ask"].astype(np.float64)
    modify_bid = rows["modify_bid_delta"].astype(np.float64)
    modify_ask = rows["modify_ask_delta"].astype(np.float64)
    trade_buy = rows["trade_buy"].astype(np.float64)
    trade_sell = rows["trade_sell"].astype(np.float64)
    ofi = (
        add_bid - add_ask - cancel_bid + cancel_ask
        + modify_bid - modify_ask + trade_buy - trade_sell
    )
    ofi_5 = _rolling_sum(ofi, 5, segment_start)
    ofi_15 = _rolling_sum(ofi, 15, segment_start)
    ofi_60 = _rolling_sum(ofi, 60, segment_start)
    pressure_score = np.tanh(ofi_15 / depth_10)
    micro_ticks = (microprice - mid) / TICK_SIZE
    flow_ticks = np.clip(micro_ticks + 2 * pressure_score, -3, 3)
    flow_fair = mid + flow_ticks * TICK_SIZE
    residual_pressure = np.tanh(
        (ofi_5 + 0.5 * (ofi_15 - ofi_5) + 0.25 * (ofi_60 - ofi_15))
        / depth_10
    )
    residual_flow_fair = mid + np.clip(2 * residual_pressure, -2, 2) * TICK_SIZE

    persistent_score = np.clip((persistent_micro - mid) / TICK_SIZE, -1, 1)
    sweep_score = (bid_10 - ask_10) / depth_10
    liquidity_center = mid + 2 * sweep_score * TICK_SIZE

    buy_15 = _rolling_sum(trade_buy, 15, segment_start)
    sell_15 = _rolling_sum(trade_sell, 15, segment_start)
    move_15 = _lag_change(mid, 15, segment_start) / TICK_SIZE
    sell_absorption = sell_15 / (np.maximum(-move_15, 0) + 1)
    buy_absorption = buy_15 / (np.maximum(move_15, 0) + 1)
    bid_replenishment = (
        _rolling_sum(add_bid, 15, segment_start)
        / (_rolling_sum(cancel_bid + trade_sell, 15, segment_start) + 1)
    )
    ask_replenishment = (
        _rolling_sum(add_ask, 15, segment_start)
        / (_rolling_sum(cancel_ask + trade_buy, 15, segment_start) + 1)
    )
    absorption_replenishment = np.tanh(
        (
            np.log1p(sell_absorption)
            - np.log1p(buy_absorption)
            + np.log1p(bid_replenishment)
            - np.log1p(ask_replenishment)
        )
        / 4
    )

    valid = (
        (age >= 300)
        & (rows["book_valid"] == 1)
        & (bid > 0)
        & (ask > bid)
        & np.isfinite(vwap)
    )
    arrays = [
        mechanical,
        catch_fraction,
        microprice,
        flow_fair,
        persistent_micro,
        liquidity_center,
        residual_flow_fair,
        pressure_score,
        absorption_replenishment,
        persistent_score,
        sweep_score,
    ]
    for values in arrays:
        np.nan_to_num(values, copy=False)
    return MboLines(
        mid=mid,
        bid=bid,
        ask=ask,
        vwap_5m=vwap,
        mechanical_vwap_120=mechanical,
        mechanical_catch_fraction=catch_fraction,
        microprice=microprice,
        flow_fair_value=flow_fair,
        persistent_microprice=persistent_micro,
        liquidity_center=liquidity_center,
        residual_flow_fair_value=residual_flow_fair,
        pressure_score=pressure_score,
        absorption_replenishment_score=absorption_replenishment,
        persistent_score=persistent_score,
        sweep_score=sweep_score,
        valid=valid,
    )


def arm_events(rows: np.ndarray, lines: MboLines, *, gap_ticks: float = 2.0) -> np.ndarray:
    gap = np.abs(lines.mid - lines.vwap_5m) / TICK_SIZE
    previous = np.r_[0.0, gap[:-1]]
    same_segment = np.r_[False, (np.diff(rows["ts"].astype(np.int64)) == NS_SECOND) & (rows["symbol"][1:] == rows["symbol"][:-1])]
    enough_future = np.arange(len(rows)) + 120 < len(rows)
    return np.flatnonzero(
        lines.valid
        & same_segment
        & enough_future
        & (gap >= gap_ticks)
        & (previous < gap_ticks)
    )
