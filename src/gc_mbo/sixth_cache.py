from __future__ import annotations

from pathlib import Path

import numpy as np
import zstandard as zstd

from .binary import load_cadence
from .competing_risks import causal_ewma
from .dataset import NS_SECOND, PRICE_SCALE
from .mbo_lines import TICK_SIZE
from .state_transition import build_state_series


CANDIDATE_MAGIC = b"GCSIXC1\0"
EPISODE_MAGIC = b"GCSIXE1\0"
CANDIDATE_DTYPE = np.dtype(
    [
        ("decision_ts", "<u8"), ("entry_ts", "<u8"), ("exit_ts", "<u8"),
        ("episode", "<u4"), ("day", "<i4"), ("direction", "i1"),
        ("executed", "u1"), ("outcome", "u1"), ("_pad", "u1"),
        ("pnl", "<f4"), ("bid", "<i8"), ("ask", "<i8"),
        ("bid_size", "<u4"), ("ask_size", "<u4"), ("vwap", "<f8"),
        ("elapsed", "<f4"),
    ]
)
EPISODE_DTYPE = np.dtype(
    [
        ("episode", "<u4"), ("day", "<i4"), ("start", "<u8"), ("end", "<u8"),
        ("direction", "i1"), ("reason", "u1"), ("candidates", "<u4"), ("_pad", "u1", 2),
    ]
)
assert CANDIDATE_DTYPE.itemsize == 76
assert EPISODE_DTYPE.itemsize == 32


def load_zstd_rows(path: Path, dtype: np.dtype, magic: bytes) -> np.ndarray:
    with path.open("rb") as compressed:
        with zstd.ZstdDecompressor().stream_reader(compressed) as reader:
            payload = reader.read()
    if len(payload) < 16 or payload[:8] != magic:
        raise ValueError(f"bad cache header: {path}")
    row_size = int.from_bytes(payload[8:12], "little")
    version = int.from_bytes(payload[12:16], "little")
    if row_size != dtype.itemsize or version != 1 or (len(payload) - 16) % row_size:
        raise ValueError(f"bad cache layout: {path}")
    return np.frombuffer(payload, dtype=dtype, offset=16).copy()


def _segment_start(episode: np.ndarray) -> np.ndarray:
    boundaries = np.r_[0, np.flatnonzero(episode[1:] != episode[:-1]) + 1]
    return np.repeat(boundaries, np.diff(np.r_[boundaries, len(episode)]))


def _time_lag(ts: np.ndarray, episode: np.ndarray, seconds: int) -> np.ndarray:
    start = _segment_start(episode)
    lag = np.searchsorted(ts, ts - np.uint64(seconds * NS_SECOND), side="right") - 1
    return np.maximum(lag, start)


def _rolling_std_30(mid: np.ndarray, ts: np.ndarray, episode: np.ndarray) -> np.ndarray:
    start = _segment_start(episode)
    left = np.searchsorted(ts, ts - np.uint64(30 * NS_SECOND), side="left")
    left = np.maximum(left, start)
    index = np.arange(len(mid))
    total = np.r_[0.0, np.cumsum(mid)]
    total2 = np.r_[0.0, np.cumsum(mid * mid)]
    count = index - left + 1
    mean = (total[index + 1] - total[left]) / count
    variance = (total2[index + 1] - total2[left]) / count - mean * mean
    return np.sqrt(np.maximum(variance, 0.0)) / TICK_SIZE


def build_features(candidates: np.ndarray, cadence_path: Path) -> tuple[np.ndarray, np.ndarray]:
    rows = load_cadence(cadence_path)
    series = build_state_series(rows)
    ts = candidates["decision_ts"]
    episode = candidates["episode"].astype(np.int64)
    direction = candidates["direction"].astype(np.float64)
    ci = np.maximum(np.searchsorted(rows["ts"], ts, side="right") - 1, 0)
    lag_ci = np.maximum(ci - 1, series.segment_start[ci])
    lag1 = _time_lag(ts, episode, 1)
    lag2 = _time_lag(ts, episode, 2)
    lag5 = _time_lag(ts, episode, 5)
    bid = candidates["bid"].astype(np.float64) / PRICE_SCALE
    ask = candidates["ask"].astype(np.float64) / PRICE_SCALE
    mid = (bid + ask) * 0.5
    vwap = candidates["vwap"].astype(np.float64) / PRICE_SCALE
    gap = direction * (vwap - mid) / TICK_SIZE
    bs = candidates["bid_size"].astype(np.float64)
    az = candidates["ask_size"].astype(np.float64)
    micro = (bs * ask + az * bid) / np.maximum(bs + az, 1)
    micro_in = direction * (micro - mid) / TICK_SIZE
    seconds = (ts.astype(np.int64) // NS_SECOND) % 86_400
    event_rate = rows["count_all"][ci].astype(np.float64)
    b0 = np.column_stack(
        [
            gap,
            direction * (series.session_vwap[ci] - mid) / TICK_SIZE,
            gap - gap[lag1],
            gap - 2 * gap[lag1] + gap[lag2],
            direction * (mid - mid[lag1]) / TICK_SIZE,
            direction * (mid - mid[lag5]) / TICK_SIZE,
            direction * (vwap - vwap[lag1]) / TICK_SIZE,
            direction * (vwap - vwap[lag5]) / TICK_SIZE,
            _rolling_std_30(mid, ts, episode),
            (ask - bid) / TICK_SIZE,
            candidates["elapsed"],
            np.sin(2 * np.pi * seconds / 86_400),
            np.cos(2 * np.pi * seconds / 86_400),
            np.log1p(event_rate),
            np.log1p(event_rate) - np.log1p(rows["count_all"][lag_ci].astype(np.float64)),
        ]
    )
    b1 = np.column_stack(
        [
            micro_in,
            direction * (bs - az) / np.maximum(bs + az, 1),
            causal_ewma(micro_in, ts, episode, 100_000_000),
            causal_ewma(micro_in, ts, episode, 250_000_000),
            causal_ewma(micro_in, ts, episode, 500_000_000),
            causal_ewma(micro_in, ts, episode, 2_000_000_000),
        ]
    )
    rb = rows
    imbalance = lambda b, a: direction * (b.astype(np.float64) - a.astype(np.float64)) / np.maximum(b.astype(np.float64) + a.astype(np.float64), 1)
    flow = imbalance
    depth1 = rb["bid_size_1"][ci].astype(np.float64) + rb["ask_size_1"][ci]
    depth10 = rb["bid_size_10"][ci].astype(np.float64) + rb["ask_size_10"][ci]
    b2 = np.column_stack(
        [
            imbalance(rb["bid_size_5"][ci], rb["ask_size_5"][ci]),
            imbalance(rb["bid_size_10"][ci], rb["ask_size_10"][ci]),
            imbalance(rb["bid_count_1"][ci], rb["ask_count_1"][ci]),
            imbalance(rb["bid_count_10"][ci], rb["ask_count_10"][ci]),
            np.log1p(depth1), np.log1p(depth10),
            direction * series.lines.pressure_score[ci],
            direction * series.lines.absorption_replenishment_score[ci],
            direction * series.lines.persistent_score[ci],
            direction * series.lines.sweep_score[ci],
            flow(rb["add_bid"][ci], rb["add_ask"][ci]),
            flow(rb["cancel_ask"][ci], rb["cancel_bid"][ci]),
            flow(rb["trade_buy"][ci], rb["trade_sell"][ci]),
            np.log1p(rb["count_cancel"][ci]),
            np.log1p(rb["count_trade"][ci]),
            np.log1p(rb["count_add"][ci]),
        ]
    )
    features = np.nan_to_num(np.column_stack([b0, b1, b2]).astype(np.float32), nan=0, posinf=20, neginf=-20)
    return features, ci


def episode_day_weights(episode: np.ndarray, day: np.ndarray, executed: np.ndarray) -> np.ndarray:
    episode_count = np.bincount(episode.astype(np.int64), minlength=int(episode.max()) + 1)
    weights = 1.0 / np.maximum(episode_count[episode.astype(np.int64)], 1)
    weights = np.where(executed, weights, 0.0)
    for value in np.unique(day):
        mask = (day == value) & executed
        total = weights[mask].sum()
        if total > 0:
            weights[mask] /= total
    positive = weights > 0
    if np.any(positive):
        weights[positive] /= weights[positive].mean()
    return weights.astype(np.float32)
