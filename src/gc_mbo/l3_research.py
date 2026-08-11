from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import polars as pl

from .l3_rules import oriented_l3_summary
from .rule_strategy import NS_SECOND, PRICE_SCALE, TICK_USD


DEFAULT_HORIZONS = (15, 30, 60, 120, 300, 600, 900, 1_800, 3_600)
DEFAULT_BARRIERS = (
    (10, 10),
    (20, 10),
    (20, 20),
    (30, 15),
    (30, 30),
    (50, 20),
    (50, 30),
    (100, 30),
    (100, 50),
)


def match_metadata_indices(metadata_ts: np.ndarray, alignment_ts: np.ndarray) -> np.ndarray:
    """Map replayed candidates back to the sorted metadata without a many-to-many join.

    The Rust replay preserves candidate order but intentionally omits candidates for
    which no complete event appears inside the latency window.  Repeated timestamps
    are common, hence an ordinary timestamp join would duplicate rows.
    """

    metadata_ts = np.asarray(metadata_ts, dtype=np.uint64)
    alignment_ts = np.asarray(alignment_ts, dtype=np.uint64)
    if len(metadata_ts) > 1 and np.any(metadata_ts[1:] < metadata_ts[:-1]):
        raise ValueError("metadata timestamps are not sorted")
    if len(alignment_ts) > 1 and np.any(alignment_ts[1:] < alignment_ts[:-1]):
        raise ValueError("alignment timestamps are not sorted")

    output = np.empty(len(alignment_ts), dtype=np.int64)
    cursor = 0
    for number, timestamp in enumerate(alignment_ts):
        while cursor < len(metadata_ts) and metadata_ts[cursor] < timestamp:
            cursor += 1
        if cursor >= len(metadata_ts) or metadata_ts[cursor] != timestamp:
            raise ValueError(f"alignment timestamp {int(timestamp)} has no metadata row")
        output[number] = cursor
        cursor += 1
    return output


def segment_ends(rows: np.ndarray) -> np.ndarray:
    if not len(rows):
        return np.empty(0, dtype=np.int64)
    continuous = (
        (np.diff(rows["ts"].astype(np.int64)) == NS_SECOND)
        & (rows["symbol"][1:] == rows["symbol"][:-1])
    )
    starts = np.flatnonzero(np.r_[True, ~continuous])
    ends = np.r_[starts[1:] - 1, len(rows) - 1]
    output = np.empty(len(rows), dtype=np.int64)
    for start, end in zip(starts, ends):
        output[start : end + 1] = end
    return output


def _liquidation_pnl(
    rows: np.ndarray,
    indices: np.ndarray,
    direction: int,
    entry_price: float,
    commission_round_trip_usd: float,
) -> np.ndarray:
    bid = rows["bid_px"][indices].astype(np.float64) / PRICE_SCALE
    ask = rows["ask_px"][indices].astype(np.float64) / PRICE_SCALE
    liquidation = bid if direction > 0 else ask
    return direction * (liquidation - entry_price) - commission_round_trip_usd


def path_diagnostics(
    rows: np.ndarray,
    metadata: pl.DataFrame,
    alignment: np.ndarray,
    *,
    horizons: Iterable[int] = DEFAULT_HORIZONS,
    barriers: Iterable[tuple[int, int]] = DEFAULT_BARRIERS,
    commission_per_side_usd: float = 0.25,
) -> dict[str, np.ndarray]:
    """Calculate diagnostic future paths from the actual event-level entry BBO.

    These columns are research outcomes only.  They are never input features.
    """

    horizons = tuple(sorted(set(int(value) for value in horizons)))
    barriers = tuple(dict.fromkeys((int(target), int(stop)) for target, stop in barriers))
    if not horizons or horizons[0] <= 0:
        raise ValueError("horizons must contain positive seconds")
    if any(target <= 0 or stop <= 0 for target, stop in barriers):
        raise ValueError("barrier ticks must be positive")
    if len(metadata) != len(alignment):
        raise ValueError("matched metadata/alignment length mismatch")

    count = len(metadata)
    ts = rows["ts"].astype(np.uint64)
    ends = segment_ends(rows)
    direction = metadata["direction"].to_numpy().astype(np.int8)
    event_ts = alignment["event_ts"].astype(np.uint64)
    bid = alignment["bid_px"].astype(np.float64) / PRICE_SCALE
    ask = alignment["ask_px"].astype(np.float64) / PRICE_SCALE
    entry_price = np.where(direction > 0, ask, bid)
    start = np.searchsorted(ts, event_ts, side="right").astype(np.int64)
    fee = 2.0 * commission_per_side_usd

    output: dict[str, np.ndarray] = {
        "event_ts": event_ts,
        "entry_bid": bid,
        "entry_ask": ask,
        "entry_spread_ticks": (ask - bid) / TICK_USD,
        "alignment_delay_ms": (
            event_ts.astype(np.int64) - alignment["candidate_ts"].astype(np.int64)
        )
        / 1_000_000.0,
        "path_seconds": np.zeros(count, dtype=np.int32),
    }
    for horizon in horizons:
        output[f"available_{horizon}s"] = np.zeros(count, dtype=np.uint8)
        output[f"net_{horizon}s"] = np.full(count, np.nan, dtype=np.float32)
        output[f"mfe_{horizon}s"] = np.full(count, np.nan, dtype=np.float32)
        output[f"mae_{horizon}s"] = np.full(count, np.nan, dtype=np.float32)
    for target, stop in barriers:
        label = f"t{target}_s{stop}"
        output[f"barrier_net_{label}"] = np.full(count, np.nan, dtype=np.float32)
        output[f"barrier_duration_{label}"] = np.full(count, -1, dtype=np.int32)
        # 1=target, 2=stop, 3=one-hour/block liquidation.
        output[f"barrier_reason_{label}"] = np.zeros(count, dtype=np.uint8)

    maximum_horizon = horizons[-1]
    for number in range(count):
        first = int(start[number])
        if first >= len(rows):
            continue
        signal_index = int(metadata["signal_index"][number])
        if signal_index >= len(rows) or rows["symbol"][first] != rows["symbol"][signal_index]:
            continue
        # Retain one extra cadence row so a decision made at the final allowed
        # second can still be executed causally on the following snapshot.
        maximum_ts = int(event_ts[number]) + (maximum_horizon + 1) * NS_SECOND
        last = min(int(ends[first]), int(np.searchsorted(ts, maximum_ts, side="right") - 1))
        if last < first:
            continue
        indices = np.arange(first, last + 1, dtype=np.int64)
        valid = (rows["book_valid"][indices] == 1) & (
            rows["ask_px"][indices] > rows["bid_px"][indices]
        )
        if not np.all(valid):
            invalid = np.flatnonzero(~valid)
            if len(invalid):
                indices = indices[: int(invalid[0])]
        if not len(indices):
            continue
        pnl = _liquidation_pnl(
            rows,
            indices,
            int(direction[number]),
            float(entry_price[number]),
            fee,
        )
        elapsed_ns = ts[indices].astype(np.int64) - int(event_ts[number])
        output["path_seconds"][number] = int(max(elapsed_ns[-1] // NS_SECOND, 0))
        running_mfe = np.maximum.accumulate(pnl)
        running_mae = np.minimum.accumulate(pnl)
        for horizon in horizons:
            target_ns = horizon * NS_SECOND
            # Cadence snapshots are stamped on whole-second boundaries.  The
            # last snapshot at or before the wall-clock horizon is valid when
            # it is less than one cadence interval old.
            if elapsed_ns[-1] < target_ns - NS_SECOND:
                continue
            local = int(np.searchsorted(elapsed_ns, target_ns, side="right") - 1)
            if local < 0:
                continue
            output[f"available_{horizon}s"][number] = 1
            output[f"net_{horizon}s"][number] = float(pnl[local])
            output[f"mfe_{horizon}s"][number] = float(running_mfe[local])
            output[f"mae_{horizon}s"][number] = float(running_mae[local])
        for target, stop in barriers:
            label = f"t{target}_s{stop}"
            target_hit = pnl >= target * TICK_USD
            stop_hit = pnl <= -stop * TICK_USD
            hits = np.flatnonzero(target_hit | stop_hit)
            if len(hits):
                decision = int(hits[0])
                execution = min(decision + 1, len(indices) - 1)
                reason = 1 if target_hit[decision] else 2
            else:
                execution = len(indices) - 1
                reason = 3
            output[f"barrier_net_{label}"][number] = float(pnl[execution])
            output[f"barrier_duration_{label}"][number] = int(
                max(elapsed_ns[execution] // NS_SECOND, 0)
            )
            output[f"barrier_reason_{label}"][number] = reason
    return output


def build_snapshot_frame(
    rows: np.ndarray,
    metadata: pl.DataFrame,
    alignment: np.ndarray,
    l3_features: np.ndarray,
    *,
    horizons: Iterable[int] = DEFAULT_HORIZONS,
    barriers: Iterable[tuple[int, int]] = DEFAULT_BARRIERS,
    commission_per_side_usd: float = 0.25,
) -> pl.DataFrame:
    if len(metadata) != len(alignment) or len(metadata) != len(l3_features):
        raise ValueError("metadata, alignment and L3 lengths differ")
    direction = metadata["direction"].to_numpy()
    summary, names = oriented_l3_summary(l3_features, direction)
    diagnostics = path_diagnostics(
        rows,
        metadata,
        alignment,
        horizons=horizons,
        barriers=barriers,
        commission_per_side_usd=commission_per_side_usd,
    )
    base = metadata.with_columns(
        pl.Series("event_ts", diagnostics.pop("event_ts")),
        (pl.col("candidate_ts") // (86_400 * NS_SECOND)).cast(pl.Int32).alias("utc_day"),
    )
    feature_frame = pl.DataFrame({name: summary[:, number] for number, name in enumerate(names)})
    diagnostic_frame = pl.DataFrame(diagnostics)
    return pl.concat([base, feature_frame, diagnostic_frame], how="horizontal")


def dual_side_markouts(
    rows: np.ndarray,
    metadata: pl.DataFrame,
    alignment: np.ndarray,
    *,
    horizons: Iterable[int] = (15, 30, 60, 120, 300, 600, 900, 1_800, 3_600),
    commission_per_side_usd: float = 0.25,
) -> dict[str, np.ndarray]:
    """Forward long/short net markouts for an unbiased clock sample.

    Entry uses the first complete event after the 50ms decision timestamp.
    Scheduled liquidation uses the first complete one-second BBO snapshot at or
    after the requested wall-clock horizon.
    """

    horizons = tuple(sorted(set(int(value) for value in horizons)))
    if len(metadata) != len(alignment):
        raise ValueError("matched metadata/alignment length mismatch")
    count = len(metadata)
    ts = rows["ts"].astype(np.uint64)
    ends = segment_ends(rows)
    start = np.searchsorted(ts, alignment["event_ts"], side="right").astype(np.int64)
    entry_bid = alignment["bid_px"].astype(np.float64) / PRICE_SCALE
    entry_ask = alignment["ask_px"].astype(np.float64) / PRICE_SCALE
    output: dict[str, np.ndarray] = {
        "event_ts": alignment["event_ts"].astype(np.uint64),
        "entry_bid": entry_bid,
        "entry_ask": entry_ask,
        "entry_spread_ticks": (entry_ask - entry_bid) / TICK_USD,
        "alignment_delay_ms": (
            alignment["event_ts"].astype(np.int64)
            - alignment["candidate_ts"].astype(np.int64)
        )
        / 1_000_000.0,
    }
    fee = 2.0 * commission_per_side_usd
    signal_index = metadata["signal_index"].to_numpy().astype(np.int64)
    for horizon in horizons:
        target = alignment["event_ts"].astype(np.uint64) + np.uint64(horizon * NS_SECOND)
        exit_index = np.searchsorted(ts, target, side="left").astype(np.int64)
        available = (
            (start < len(rows))
            & (exit_index < len(rows))
            & (signal_index < len(rows))
        )
        safe_start = np.minimum(start, max(len(rows) - 1, 0))
        safe_exit = np.minimum(exit_index, max(len(rows) - 1, 0))
        if len(rows):
            available &= safe_exit <= ends[safe_start]
            available &= rows["symbol"][safe_exit] == rows["symbol"][signal_index]
            available &= rows["book_valid"][safe_exit] == 1
            available &= rows["ask_px"][safe_exit] > rows["bid_px"][safe_exit]
        exit_bid = rows["bid_px"][safe_exit].astype(np.float64) / PRICE_SCALE
        exit_ask = rows["ask_px"][safe_exit].astype(np.float64) / PRICE_SCALE
        long_net = exit_bid - entry_ask - fee
        short_net = entry_bid - exit_ask - fee
        long_net[~available] = np.nan
        short_net[~available] = np.nan
        output[f"available_{horizon}s"] = available.astype(np.uint8)
        output[f"long_net_{horizon}s"] = long_net.astype(np.float32)
        output[f"short_net_{horizon}s"] = short_net.astype(np.float32)
    return output
