from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dataset import NS_SECOND, PRICE_SCALE
from .mbo_lines import TICK_SIZE
from .vwap_entry import ALL_TRADE_VWAP, _rolling_sum, _segments, _vwap_trade_totals


@dataclass(frozen=True)
class ScaleSeries:
    window_seconds: int
    mechanical_horizon_seconds: int
    segment_start: np.ndarray
    mid: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    vwap: np.ndarray
    session_vwap: np.ndarray
    mechanical_vwap: np.ndarray
    valid: np.ndarray


@dataclass(frozen=True)
class ScaleEpisodes:
    raw_start: np.ndarray
    confirm: np.ndarray
    end: np.ndarray
    peak: np.ndarray
    orientation: np.ndarray
    symbol: np.ndarray
    amplitude_ticks: np.ndarray

    def __len__(self) -> int:
        return len(self.raw_start)

    @property
    def duration_seconds(self) -> np.ndarray:
        return self.end - self.raw_start

    @property
    def live_seconds(self) -> np.ndarray:
        return self.end - self.confirm


def build_scale_series(
    rows: np.ndarray,
    window_seconds: int,
    *,
    mechanical_fraction: float = 0.25,
) -> ScaleSeries:
    if window_seconds < 2:
        raise ValueError("window_seconds must be >= 2")
    horizon = int(round(window_seconds * mechanical_fraction))
    if not 0 < horizon < window_seconds:
        raise ValueError("mechanical horizon must lie inside rolling window")
    ts = rows["ts"].astype(np.int64)
    segment_start, _ = _segments(ts, rows["symbol"])
    age = np.arange(len(rows)) - segment_start
    bid = rows["bid_px"].astype(np.float64) / PRICE_SCALE
    ask = rows["ask_px"].astype(np.float64) / PRICE_SCALE
    mid = (bid + ask) * 0.5
    volume, notional = _vwap_trade_totals(rows, segment_start, ALL_TRADE_VWAP)
    rolling_volume = _rolling_sum(volume, window_seconds, segment_start)
    rolling_notional = _rolling_sum(notional, window_seconds, segment_start)
    vwap = np.divide(
        rolling_notional,
        rolling_volume,
        out=np.full(len(rows), np.nan),
        where=rolling_volume > 0,
    ) / PRICE_SCALE
    session_volume = rows["session_volume"].astype(np.float64)
    session_vwap = np.divide(
        rows["session_notional"].astype(np.float64),
        session_volume,
        out=np.full(len(rows), np.nan),
        where=session_volume > 0,
    ) / PRICE_SCALE

    retained = window_seconds - horizon
    retained_volume = _rolling_sum(volume, retained, segment_start)
    retained_notional = _rolling_sum(notional, retained, segment_start)
    recent_count = np.minimum(age + 1, 60)
    mean_volume = _rolling_sum(volume, 60, segment_start) / np.maximum(recent_count, 1)
    expected_volume = np.maximum(mean_volume, 0.0) * horizon
    projected_volume = retained_volume + expected_volume
    projected_notional = retained_notional + expected_volume * mid * PRICE_SCALE
    mechanical = np.divide(
        projected_notional,
        projected_volume,
        out=vwap.copy() * PRICE_SCALE,
        where=projected_volume > 0,
    ) / PRICE_SCALE
    valid = (
        (age >= window_seconds - 1)
        & (rows["book_valid"] == 1)
        & (bid > 0)
        & (ask > bid)
        & np.isfinite(vwap)
        & np.isfinite(session_vwap)
        & np.isfinite(mechanical)
    )
    return ScaleSeries(
        window_seconds=window_seconds,
        mechanical_horizon_seconds=horizon,
        segment_start=segment_start,
        mid=mid,
        bid=bid,
        ask=ask,
        vwap=vwap,
        session_vwap=session_vwap,
        mechanical_vwap=mechanical,
        valid=valid,
    )


def detect_scale_episodes(
    rows: np.ndarray,
    series: ScaleSeries,
    *,
    confirmation_ticks: float = 1.0,
    confirmation_seconds: int = 2,
) -> ScaleEpisodes:
    if confirmation_seconds != 2:
        raise ValueError("this protocol implements two consecutive confirmation rows")
    gap_ticks = (series.mid - series.vwap) / TICK_SIZE
    sign = np.zeros(len(rows), dtype=np.int8)
    sign[series.valid] = np.sign(gap_ticks[series.valid]).astype(np.int8)
    ts = rows["ts"].astype(np.int64)
    broken = np.r_[
        True,
        (np.diff(ts) != NS_SECOND)
        | (rows["symbol"][1:] != rows["symbol"][:-1])
        | (~series.valid[1:])
        | (~series.valid[:-1]),
    ]
    valid_segment = np.cumsum(broken, dtype=np.int64) - 1
    nonzero = np.flatnonzero(series.valid & (sign != 0))
    transitions = nonzero[1:][
        (valid_segment[nonzero[1:]] == valid_segment[nonzero[:-1]])
        & (sign[nonzero[1:]] != sign[nonzero[:-1]])
    ]
    fields: dict[str, list[int | float]] = {
        "raw_start": [],
        "confirm": [],
        "end": [],
        "peak": [],
        "orientation": [],
        "symbol": [],
        "amplitude_ticks": [],
    }
    for raw_start, end in zip(transitions[:-1], transitions[1:]):
        raw_start, end = int(raw_start), int(end)
        if valid_segment[raw_start] != valid_segment[end] or end <= raw_start + 1:
            continue
        orientation = int(sign[raw_start])
        gap = orientation * gap_ticks[raw_start:end]
        confirmation = gap >= confirmation_ticks - 1e-9
        confirmed = np.flatnonzero(confirmation[:-1] & confirmation[1:])
        if not len(confirmed):
            continue
        confirm = raw_start + int(confirmed[0]) + 1
        if confirm >= end:
            continue
        amplitude = float(np.max(gap))
        peak = raw_start + int(np.flatnonzero(gap == amplitude)[-1])
        fields["raw_start"].append(raw_start)
        fields["confirm"].append(confirm)
        fields["end"].append(end)
        fields["peak"].append(peak)
        fields["orientation"].append(orientation)
        fields["symbol"].append(int(rows["symbol"][raw_start]))
        fields["amplitude_ticks"].append(amplitude)
    return ScaleEpisodes(
        raw_start=np.asarray(fields["raw_start"], dtype=np.int64),
        confirm=np.asarray(fields["confirm"], dtype=np.int64),
        end=np.asarray(fields["end"], dtype=np.int64),
        peak=np.asarray(fields["peak"], dtype=np.int64),
        orientation=np.asarray(fields["orientation"], dtype=np.int8),
        symbol=np.asarray(fields["symbol"], dtype=np.uint64),
        amplitude_ticks=np.asarray(fields["amplitude_ticks"], dtype=np.float32),
    )


def hindsight_peak_pnl(
    series: ScaleSeries,
    episodes: ScaleEpisodes,
    *,
    commission_per_side_usd: float = 0.25,
    position_oz: float = 1.0,
) -> np.ndarray:
    """Unattainable teacher/oracle diagnostic, not a live-strategy estimate."""
    entry = np.maximum(episodes.peak, episodes.confirm)
    direction = -episodes.orientation.astype(np.float64)
    entry_price = np.where(direction > 0, series.ask[entry], series.bid[entry])
    exit_price = np.where(
        direction > 0,
        series.bid[episodes.end],
        series.ask[episodes.end],
    )
    gross = direction * (exit_price - entry_price) * position_oz
    return gross - 2 * commission_per_side_usd
