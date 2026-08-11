from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dataset import NS_SECOND
from .mbo_lines import TICK_SIZE
from .multiscale_vwap import ScaleSeries


@dataclass(frozen=True)
class MechanicalDivergenceEpisodes:
    raw_start: np.ndarray
    confirm: np.ndarray
    peak: np.ndarray
    end: np.ndarray
    orientation: np.ndarray
    symbol: np.ndarray
    peak_divergence_ticks: np.ndarray

    def __len__(self) -> int:
        return len(self.raw_start)

    @property
    def duration_seconds(self) -> np.ndarray:
        return self.end - self.raw_start

    @property
    def expansion_seconds(self) -> np.ndarray:
        return self.peak - self.raw_start

    @property
    def contraction_seconds(self) -> np.ndarray:
        return self.end - self.peak


def mechanical_divergence_ticks(series: ScaleSeries) -> np.ndarray:
    """Projected-minus-current rolling VWAP, expressed in GC ticks."""
    return (series.mechanical_vwap - series.vwap) / TICK_SIZE


def _first_true_run(values: np.ndarray, length: int) -> int | None:
    if length < 1:
        raise ValueError("length must be positive")
    if len(values) < length:
        return None
    if length == 1:
        hits = np.flatnonzero(values)
    else:
        windows = np.lib.stride_tricks.sliding_window_view(values, length)
        hits = np.flatnonzero(np.all(windows, axis=1))
    return int(hits[0]) if len(hits) else None


def detect_mechanical_divergence_episodes(
    rows: np.ndarray,
    series: ScaleSeries,
    *,
    activation_ticks: float = 1.0,
    confirmation_seconds: int = 5,
) -> MechanicalDivergenceEpisodes:
    """Find signed projected-vs-rolling VWAP lobes.

    An episode begins at a zero crossing of projected-minus-rolling VWAP, becomes
    observable after the gap remains at least ``activation_ticks`` for the
    requested number of consecutive one-second rows, peaks at the last global
    maximum absolute divergence, and ends at the next zero crossing.  The line
    and confirmation are causal; peak/end are factual offline diagnostics.
    """
    if activation_ticks <= 0:
        raise ValueError("activation_ticks must be positive")
    if confirmation_seconds < 1:
        raise ValueError("confirmation_seconds must be positive")

    divergence = mechanical_divergence_ticks(series)
    sign = np.zeros(len(rows), dtype=np.int8)
    sign[series.valid] = np.sign(divergence[series.valid]).astype(np.int8)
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
        "peak": [],
        "end": [],
        "orientation": [],
        "symbol": [],
        "peak_divergence_ticks": [],
    }
    for raw_start, end in zip(transitions[:-1], transitions[1:]):
        raw_start, end = int(raw_start), int(end)
        if valid_segment[raw_start] != valid_segment[end] or end <= raw_start + 1:
            continue
        orientation = int(sign[raw_start])
        oriented = orientation * divergence[raw_start:end]
        run_start = _first_true_run(
            oriented >= activation_ticks - 1e-9,
            confirmation_seconds,
        )
        if run_start is None:
            continue
        confirm = raw_start + run_start + confirmation_seconds - 1
        if confirm >= end:
            continue
        peak_value = float(np.max(oriented))
        peak = raw_start + int(np.flatnonzero(oriented == peak_value)[-1])
        fields["raw_start"].append(raw_start)
        fields["confirm"].append(confirm)
        fields["peak"].append(peak)
        fields["end"].append(end)
        fields["orientation"].append(orientation)
        fields["symbol"].append(int(rows["symbol"][raw_start]))
        fields["peak_divergence_ticks"].append(peak_value)

    return MechanicalDivergenceEpisodes(
        raw_start=np.asarray(fields["raw_start"], dtype=np.int64),
        confirm=np.asarray(fields["confirm"], dtype=np.int64),
        peak=np.asarray(fields["peak"], dtype=np.int64),
        end=np.asarray(fields["end"], dtype=np.int64),
        orientation=np.asarray(fields["orientation"], dtype=np.int8),
        symbol=np.asarray(fields["symbol"], dtype=np.uint64),
        peak_divergence_ticks=np.asarray(
            fields["peak_divergence_ticks"], dtype=np.float32
        ),
    )


def session_topology(
    mid: np.ndarray,
    rolling_vwap: np.ndarray,
    session_vwap: np.ndarray,
) -> np.ndarray:
    """Classify where session VWAP lies on the Mid/rolling-VWAP axis."""
    mid = np.asarray(mid)
    rolling_vwap = np.asarray(rolling_vwap)
    session_vwap = np.asarray(session_vwap)
    lower = np.minimum(mid, rolling_vwap)
    upper = np.maximum(mid, rolling_vwap)
    between = (session_vwap >= lower) & (session_vwap <= upper)
    price_side = np.sign(mid - rolling_vwap)
    beyond_price = price_side * (session_vwap - mid) > 0
    return np.where(
        between,
        "between_price_and_rolling",
        np.where(beyond_price, "beyond_price", "beyond_rolling"),
    )


def projection_error_terms(
    rows: np.ndarray,
    series: ScaleSeries,
) -> dict[str, float | int]:
    """Sufficient statistics for validating the projected future rolling VWAP."""
    horizon = series.mechanical_horizon_seconds
    if len(rows) <= horizon:
        return {
            "count": 0,
            "sum_abs_baseline": 0.0,
            "sum_abs_projection": 0.0,
            "sum_actual": 0.0,
            "sum_prediction": 0.0,
            "sum_actual_sq": 0.0,
            "sum_prediction_sq": 0.0,
            "sum_cross": 0.0,
            "sign_count": 0,
            "sign_correct": 0,
        }
    left = np.arange(len(rows) - horizon, dtype=np.int64)
    right = left + horizon
    valid = (
        series.valid[left]
        & series.valid[right]
        & (series.segment_start[left] == series.segment_start[right])
    )
    left = left[valid]
    right = right[valid]
    actual = (series.vwap[right] - series.vwap[left]) / TICK_SIZE
    prediction = (series.mechanical_vwap[left] - series.vwap[left]) / TICK_SIZE
    sign_mask = np.abs(actual) >= 1.0
    return {
        "count": int(len(actual)),
        "sum_abs_baseline": float(np.sum(np.abs(actual))),
        "sum_abs_projection": float(np.sum(np.abs(actual - prediction))),
        "sum_actual": float(np.sum(actual)),
        "sum_prediction": float(np.sum(prediction)),
        "sum_actual_sq": float(np.dot(actual, actual)),
        "sum_prediction_sq": float(np.dot(prediction, prediction)),
        "sum_cross": float(np.dot(actual, prediction)),
        "sign_count": int(np.sum(sign_mask)),
        "sign_correct": int(
            np.sum(np.sign(actual[sign_mask]) == np.sign(prediction[sign_mask]))
        ),
    }


def finalize_projection_error(terms: dict[str, float | int]) -> dict[str, float | int | None]:
    count = int(terms["count"])
    if count == 0:
        return {
            "rows": 0,
            "baseline_mae_ticks": None,
            "projection_mae_ticks": None,
            "mae_improvement_pct": None,
            "correlation": None,
            "sign_accuracy_pct_when_actual_ge_1_tick": None,
        }
    baseline_mae = float(terms["sum_abs_baseline"]) / count
    projection_mae = float(terms["sum_abs_projection"]) / count
    sum_x = float(terms["sum_prediction"])
    sum_y = float(terms["sum_actual"])
    var_x = float(terms["sum_prediction_sq"]) - sum_x * sum_x / count
    var_y = float(terms["sum_actual_sq"]) - sum_y * sum_y / count
    covariance = float(terms["sum_cross"]) - sum_x * sum_y / count
    correlation = covariance / np.sqrt(max(var_x * var_y, 1e-24))
    sign_count = int(terms["sign_count"])
    return {
        "rows": count,
        "baseline_mae_ticks": baseline_mae,
        "projection_mae_ticks": projection_mae,
        "mae_improvement_pct": 100.0 * (1.0 - projection_mae / baseline_mae)
        if baseline_mae > 0
        else None,
        "correlation": float(correlation),
        "sign_accuracy_pct_when_actual_ge_1_tick": 100.0
        * int(terms["sign_correct"])
        / max(sign_count, 1),
        "sign_rows": sign_count,
    }
