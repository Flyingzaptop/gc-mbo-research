from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dataset import NS_SECOND, PRICE_SCALE
from .mbo_lines import MboLines, TICK_SIZE, build_mbo_lines
from .vwap_entry import ALL_TRADE_VWAP, _lag_change, _rolling_sum, _segments, _vwap_trade_totals


@dataclass(frozen=True)
class StateSeries:
    lines: MboLines
    segment_start: np.ndarray
    mid: np.ndarray
    gap_ticks: np.ndarray
    session_vwap: np.ndarray
    trade_volume: np.ndarray
    trade_notional: np.ndarray
    volatility_30_ticks: np.ndarray
    trade_delta_5: np.ndarray
    add_bid_5: np.ndarray
    add_ask_5: np.ndarray
    cancel_bid_5: np.ndarray
    cancel_ask_5: np.ndarray
    trade_buy_5: np.ndarray
    trade_sell_5: np.ndarray


def build_state_series(rows: np.ndarray) -> StateSeries:
    lines = build_mbo_lines(rows)
    ts = rows["ts"].astype(np.int64)
    segment_start, _ = _segments(ts, rows["symbol"])
    volume, notional = _vwap_trade_totals(rows, segment_start, ALL_TRADE_VWAP)
    session_vwap = np.divide(
        rows["session_notional"].astype(np.float64),
        rows["session_volume"].astype(np.float64),
        out=lines.mid.copy(),
        where=rows["session_volume"] > 0,
    ) / PRICE_SCALE
    returns = _lag_change(lines.mid, 1, segment_start) / TICK_SIZE
    mean = _rolling_sum(returns, 30, segment_start) / np.minimum(
        np.arange(len(rows)) - segment_start + 1, 30
    )
    mean2 = _rolling_sum(returns * returns, 30, segment_start) / np.minimum(
        np.arange(len(rows)) - segment_start + 1, 30
    )
    volatility = np.sqrt(np.maximum(mean2 - mean * mean, 0.0))
    trade_buy = rows["trade_buy"].astype(np.float64)
    trade_sell = rows["trade_sell"].astype(np.float64)
    return StateSeries(
        lines=lines,
        segment_start=segment_start,
        mid=lines.mid,
        gap_ticks=(lines.vwap_5m - lines.mid) / TICK_SIZE,
        session_vwap=session_vwap,
        trade_volume=volume,
        trade_notional=notional,
        volatility_30_ticks=volatility,
        trade_delta_5=_rolling_sum(trade_buy - trade_sell, 5, segment_start),
        add_bid_5=_rolling_sum(rows["add_bid"].astype(np.float64), 5, segment_start),
        add_ask_5=_rolling_sum(rows["add_ask"].astype(np.float64), 5, segment_start),
        cancel_bid_5=_rolling_sum(rows["cancel_bid"].astype(np.float64), 5, segment_start),
        cancel_ask_5=_rolling_sum(rows["cancel_ask"].astype(np.float64), 5, segment_start),
        trade_buy_5=_rolling_sum(trade_buy, 5, segment_start),
        trade_sell_5=_rolling_sum(trade_sell, 5, segment_start),
    )


def _continuous_future(rows: np.ndarray, index: np.ndarray, horizon: int) -> np.ndarray:
    future = index + horizon
    inside = future < len(rows)
    safe = np.minimum(future, len(rows) - 1)
    return (
        inside
        & (rows["symbol"][safe] == rows["symbol"][index])
        & (rows["ts"][safe].astype(np.int64) - rows["ts"][index].astype(np.int64) == horizon * NS_SECOND)
    )


def purge_indices(rows: np.ndarray, indices: np.ndarray, separation_seconds: int) -> np.ndarray:
    kept: list[int] = []
    last_by_symbol: dict[int, int] = {}
    for raw in indices:
        index = int(raw)
        symbol = int(rows["symbol"][index])
        previous = last_by_symbol.get(symbol)
        if previous is None or int(rows["ts"][index]) - previous >= separation_seconds * NS_SECOND:
            kept.append(index)
            last_by_symbol[symbol] = int(rows["ts"][index])
    return np.asarray(kept, dtype=np.int64)


def gap_crossings(
    rows: np.ndarray,
    series: StateSeries,
    threshold_ticks: float,
    *,
    horizon_seconds: int = 300,
    purge_seconds: int = 600,
) -> np.ndarray:
    gap = np.abs(series.gap_ticks)
    previous = np.r_[0.0, gap[:-1]]
    same = np.r_[
        False,
        (np.diff(rows["ts"].astype(np.int64)) == NS_SECOND)
        & (rows["symbol"][1:] == rows["symbol"][:-1]),
    ]
    candidates = np.flatnonzero(
        series.lines.valid & same & (gap >= threshold_ticks) & (previous < threshold_ticks)
    )
    candidates = candidates[_continuous_future(rows, candidates, horizon_seconds)]
    return purge_indices(rows, candidates, purge_seconds)


def normalized_crossings(
    rows: np.ndarray,
    series: StateSeries,
    values: np.ndarray,
    threshold: float,
    *,
    horizon_seconds: int = 300,
    purge_seconds: int = 600,
) -> np.ndarray:
    previous = np.r_[0.0, values[:-1]]
    same = np.r_[
        False,
        (np.diff(rows["ts"].astype(np.int64)) == NS_SECOND)
        & (rows["symbol"][1:] == rows["symbol"][:-1]),
    ]
    candidates = np.flatnonzero(
        series.lines.valid & same & np.isfinite(values) & (values >= threshold) & (previous < threshold)
    )
    candidates = candidates[_continuous_future(rows, candidates, horizon_seconds)]
    return purge_indices(rows, candidates, purge_seconds)


def episode_origin(series: StateSeries, index: int, max_lookback: int = 300) -> int:
    sign = np.sign(series.gap_ticks[index])
    left = max(int(series.segment_start[index]), index - max_lookback)
    origin = index
    for pos in range(index - 1, left - 1, -1):
        if np.sign(series.gap_ticks[pos]) != sign or abs(series.gap_ticks[pos]) <= 0.25:
            break
        origin = pos
    return origin


def _range_sum(prefix: np.ndarray, left: int, right: int) -> float:
    if right < left:
        return 0.0
    return float(prefix[right + 1] - prefix[left])


def gap_source(
    series: StateSeries,
    index: int,
    volume_prefix: np.ndarray,
    notional_prefix: np.ndarray,
) -> dict[str, float | str]:
    origin = episode_origin(series, index)
    sign = float(np.sign(series.gap_ticks[index]))
    old_window_start = max(int(series.segment_start[origin]), origin - 299)
    retained_start = max(old_window_start, index - 299)
    retained_volume = _range_sum(volume_prefix, retained_start, origin)
    retained_notional = _range_sum(notional_prefix, retained_start, origin)
    expiry_vwap = (
        retained_notional / retained_volume / PRICE_SCALE
        if retained_volume > 0
        else float(series.lines.vwap_5m[origin])
    )
    price = -sign * (series.mid[index] - series.mid[origin]) / TICK_SIZE
    expiry = sign * (expiry_vwap - series.lines.vwap_5m[origin]) / TICK_SIZE
    total_vwap = sign * (
        series.lines.vwap_5m[index] - series.lines.vwap_5m[origin]
    ) / TICK_SIZE
    new_trade = total_vwap - expiry
    positive = np.maximum([price, expiry, new_trade], 0.0)
    denominator = float(np.sum(positive))
    shares = positive / denominator if denominator > 0 else np.zeros(3)
    if shares[0] >= 0.67:
        label = "price-created"
    elif shares[1] >= 0.67:
        label = "vwap-expiry-created"
    else:
        label = "mixed"
    return {
        "source": label,
        "origin": origin,
        "price_outward_ticks": float(price),
        "expiry_outward_ticks": float(expiry),
        "new_trade_outward_ticks": float(new_trade),
        "price_positive_share": float(shares[0]),
        "expiry_positive_share": float(shares[1]),
        "new_trade_positive_share": float(shares[2]),
    }


def trigger_indices(
    rows: np.ndarray,
    series: StateSeries,
    cross: int,
    *,
    max_wait_seconds: int = 120,
) -> dict[str, int | None]:
    sign = float(np.sign(series.gap_ticks[cross]))
    end = min(cross + max_wait_seconds, len(rows) - 1)
    result: dict[str, int | None] = {
        "cross": cross,
        "stall": None,
        "pressure_flip": None,
        "absorption": None,
        "replenishment": None,
    }
    running_high = abs(float(series.gap_ticks[cross]))
    last_high = cross
    previous_absorption = False
    previous_replenishment = False
    previous_pressure = sign * float(series.lines.pressure_score[cross])
    for index in range(cross + 1, end + 1):
        if (
            rows["symbol"][index] != rows["symbol"][cross]
            or int(rows["ts"][index]) - int(rows["ts"][index - 1]) != NS_SECOND
            or sign * series.gap_ticks[index] <= 0
        ):
            break
        distance = abs(float(series.gap_ticks[index]))
        if distance >= running_high + 0.25:
            running_high = distance
            last_high = index
        if result["stall"] is None and index - last_high >= 3 and running_high - distance >= 1.0:
            result["stall"] = index

        pressure = sign * float(series.lines.pressure_score[index])
        if result["pressure_flip"] is None and previous_pressure <= 0 < pressure:
            result["pressure_flip"] = index
        previous_pressure = pressure

        lookback = max(cross, index - 5)
        price_outward = -sign * (series.mid[index] - series.mid[lookback]) / TICK_SIZE
        depth = max(
            float(rows["bid_size_10"][index]) + float(rows["ask_size_10"][index]), 1.0
        )
        outward_flow = max(-sign * float(series.trade_delta_5[index]), 0.0)
        absorption = outward_flow / depth >= 0.05 and price_outward <= 0.25
        if result["absorption"] is None and absorption and not previous_absorption:
            result["absorption"] = index
        previous_absorption = absorption

        prior = max(cross, index - 5)
        if sign > 0:
            depth_growth = float(rows["bid_size_5"][index]) >= 1.10 * max(float(rows["bid_size_5"][prior]), 1.0)
            refill = series.add_bid_5[index] / (
                series.cancel_bid_5[index] + series.trade_sell_5[index] + 1.0
            )
        else:
            depth_growth = float(rows["ask_size_5"][index]) >= 1.10 * max(float(rows["ask_size_5"][prior]), 1.0)
            refill = series.add_ask_5[index] / (
                series.cancel_ask_5[index] + series.trade_buy_5[index] + 1.0
            )
        replenishment = depth_growth and refill >= 1.20
        if result["replenishment"] is None and replenishment and not previous_replenishment:
            result["replenishment"] = index
        previous_replenishment = replenishment
    return result


def meeting_outcome(
    rows: np.ndarray,
    series: StateSeries,
    entry: int,
    *,
    horizon_seconds: int = 300,
    outer_barrier_ticks: float = 2.0,
) -> dict[str, float | int | str | bool]:
    sign = float(np.sign(series.gap_ticks[entry]))
    end = min(entry + horizon_seconds, len(rows) - 1)
    limit = end + 1
    future = sign * series.gap_ticks[entry + 1 : limit]
    met = np.flatnonzero(future <= 0)
    meet_index = entry + 1 + int(met[0]) if len(met) else None
    outer = np.flatnonzero(
        np.abs(series.gap_ticks[entry + 1 : limit])
        >= abs(series.gap_ticks[entry]) + outer_barrier_ticks
    )
    outer_index = entry + 1 + int(outer[0]) if len(outer) else None
    barrier = (
        "meet-first"
        if meet_index is not None and (outer_index is None or meet_index < outer_index)
        else "outer-first"
        if outer_index is not None
        else "neither"
    )
    evaluation = meet_index if meet_index is not None else end
    price_convergence = sign * (series.mid[evaluation] - series.mid[entry]) / TICK_SIZE
    vwap_convergence = -sign * (
        series.lines.vwap_5m[evaluation] - series.lines.vwap_5m[entry]
    ) / TICK_SIZE
    total = price_convergence + vwap_convergence
    if meet_index is not None and total > 0:
        rho = price_convergence / total
        label = "price-led" if rho > 0.67 else "vwap-led" if rho < 0.33 else "mutual"
    else:
        rho = np.nan
        label = "partial-convergence" if total > 0 else "divergence"
    return {
        "class": label,
        "met": meet_index is not None,
        "tte_seconds": int(meet_index - entry) if meet_index is not None else -1,
        "outer_tte_seconds": int(outer_index - entry) if outer_index is not None else -1,
        "barrier": barrier,
        "price_convergence_ticks": float(price_convergence),
        "vwap_convergence_ticks": float(vwap_convergence),
        "total_convergence_ticks": float(total),
        "rho": float(rho),
    }


def session_geometry(series: StateSeries, index: int) -> str:
    below_local = series.mid[index] < series.lines.vwap_5m[index]
    below_session = series.mid[index] < series.session_vwap[index]
    if below_local and below_session:
        return "below-both"
    if below_local and not below_session:
        return "below-local-above-session"
    if not below_local and below_session:
        return "above-local-below-session"
    return "above-both"


def mechanical_vwap_projection(
    series: StateSeries,
    horizon_seconds: int,
    *,
    future_volume_scale: float = 1.0,
) -> np.ndarray:
    if not 0 < horizon_seconds < 300:
        raise ValueError("horizon_seconds must be between 1 and 299")
    volume_300 = _rolling_sum(series.trade_volume, 300, series.segment_start)
    notional_300 = _rolling_sum(series.trade_notional, 300, series.segment_start)
    retained = 300 - horizon_seconds
    outgoing_volume = volume_300 - _rolling_sum(
        series.trade_volume, retained, series.segment_start
    )
    outgoing_notional = notional_300 - _rolling_sum(
        series.trade_notional, retained, series.segment_start
    )
    mean_volume_60 = _rolling_sum(series.trade_volume, 60, series.segment_start) / np.minimum(
        np.arange(len(series.mid)) - series.segment_start + 1, 60
    )
    expected_volume = mean_volume_60 * horizon_seconds * future_volume_scale
    future_volume = np.maximum(volume_300 - outgoing_volume, 0.0) + expected_volume
    future_notional = (
        np.maximum(notional_300 - outgoing_notional, 0.0)
        + expected_volume * series.mid * PRICE_SCALE
    )
    return np.divide(
        future_notional,
        future_volume,
        out=series.lines.vwap_5m.copy() * PRICE_SCALE,
        where=future_volume > 0,
    ) / PRICE_SCALE
