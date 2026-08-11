from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .multiscale_vwap import ScaleSeries


@dataclass(frozen=True)
class ReversionOutcome:
    entry_index: int
    exit_index: int
    crossed: bool
    direction: int
    duration_seconds: int
    entry_price: float
    exit_price: float
    net_pnl_usd: float
    mae_usd: float
    mfe_usd: float


def price_is_beyond_rolling_away_from_session(series: ScaleSeries) -> np.ndarray:
    """True when the axis ordering is session -> rolling -> Mid (or reversed)."""
    return (series.mid - series.vwap) * (series.vwap - series.session_vwap) > 0


def first_crossing(
    mid: np.ndarray,
    line: np.ndarray,
    *,
    entry_index: int,
    orientation: int,
    maximum_index: int,
) -> tuple[int, bool]:
    if orientation not in (-1, 1):
        raise ValueError("orientation must be -1 or +1")
    if not entry_index < maximum_index:
        return maximum_index, False
    relative = orientation * (
        mid[entry_index + 1 : maximum_index + 1]
        - line[entry_index + 1 : maximum_index + 1]
    )
    hits = np.flatnonzero(relative <= 0)
    if not len(hits):
        return maximum_index, False
    return entry_index + 1 + int(hits[0]), True


def evaluate_reversion(
    series: ScaleSeries,
    line: np.ndarray,
    *,
    signal_index: int,
    maximum_index: int,
    entry_delay_seconds: int = 0,
    commission_per_side_usd: float = 0.25,
    position_oz: float = 1.0,
) -> ReversionOutcome | None:
    orientation = int(np.sign(series.mid[signal_index] - series.vwap[signal_index]))
    if orientation == 0:
        return None
    direction = -orientation
    entry = signal_index + entry_delay_seconds
    if entry >= maximum_index or not series.valid[entry]:
        return None
    exit_index, crossed = first_crossing(
        series.mid,
        line,
        entry_index=entry,
        orientation=orientation,
        maximum_index=maximum_index,
    )
    entry_price = float(series.ask[entry] if direction > 0 else series.bid[entry])
    exit_price = float(series.bid[exit_index] if direction > 0 else series.ask[exit_index])
    liquidation = (
        series.bid[entry : exit_index + 1]
        if direction > 0
        else series.ask[entry : exit_index + 1]
    )
    path_pnl = (
        direction * (liquidation - entry_price) * position_oz
        - 2.0 * commission_per_side_usd
    )
    return ReversionOutcome(
        entry_index=entry,
        exit_index=exit_index,
        crossed=crossed,
        direction=direction,
        duration_seconds=exit_index - entry,
        entry_price=entry_price,
        exit_price=exit_price,
        net_pnl_usd=float(path_pnl[-1]),
        mae_usd=float(np.min(path_pnl)),
        mfe_usd=float(np.max(path_pnl)),
    )
