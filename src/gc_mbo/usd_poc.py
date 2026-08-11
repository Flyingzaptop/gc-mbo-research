from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

from .binary import load_cadence
from .dataset import NS_SECOND, PRICE_SCALE
from .mbo_lines import TICK_SIZE
from .state_transition import build_state_series
from .vwap_entry import _lag_change, _rolling_sum, _segments


PHASE_U = np.uint8(0)
PHASE_S = np.uint8(1)
PHASE_D = np.uint8(2)
PHASE_INVALID = np.uint8(255)
CONTEXT_SECONDS = 300
VWAP_SECONDS = 300
MECHANICAL_HORIZONS = (5, 15, 30, 60, 75, 120, 150)
VOLUME_SCALES = (0.5, 1.0, 2.0)
CACHE_VERSION = "usd-poc-v1.2"


@dataclass(frozen=True)
class EpisodeTable:
    episode_id: np.ndarray
    raw_start: np.ndarray
    confirm: np.ndarray
    end: np.ndarray
    peak: np.ndarray
    d_start: np.ndarray
    orientation: np.ndarray
    symbol: np.ndarray

    def __len__(self) -> int:
        return len(self.episode_id)

    def take(self, indices: np.ndarray) -> "EpisodeTable":
        return EpisodeTable(
            **{name: getattr(self, name)[indices] for name in self.__dataclass_fields__}
        )


@dataclass
class MonthCache:
    month: int
    root: Path
    features: np.ndarray
    episode_features: np.ndarray
    labels: np.ndarray
    episodes: EpisodeTable
    feature_names: tuple[str, ...]
    episode_feature_names: tuple[str, ...]
    directional_indices: np.ndarray
    episode_directional_indices: np.ndarray

    @property
    def state_dim(self) -> int:
        return self.features.shape[1] + self.episode_features.shape[1]


def month_from_path(path: Path | str) -> int:
    match = re.search(r"-(20\d{6})-", Path(path).name)
    if not match:
        raise ValueError(f"cannot parse month from {path}")
    return int(match.group(1)[:6])


def _safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=np.float64),
        where=np.abs(denominator) > 1e-12,
    )


def _signed_log1p(values: np.ndarray) -> np.ndarray:
    return np.sign(values) * np.log1p(np.abs(values))


def _rolling_std(
    values: np.ndarray,
    window: int,
    segment_start: np.ndarray,
) -> np.ndarray:
    total = _rolling_sum(values, window, segment_start)
    total2 = _rolling_sum(values * values, window, segment_start)
    count = np.minimum(np.arange(len(values)) - segment_start + 1, window)
    return np.sqrt(np.maximum(total2 / count - (total / count) ** 2, 0.0))


def mechanical_vwap_projections(
    mid: np.ndarray,
    current_vwap: np.ndarray,
    trade_volume: np.ndarray,
    trade_notional: np.ndarray,
    segment_start: np.ndarray,
    horizons: Sequence[int] = MECHANICAL_HORIZONS,
    volume_scales: Sequence[float] = VOLUME_SCALES,
) -> dict[str, np.ndarray]:
    """Causal rolling-VWAP projections under mechanical expiry/flat-price worlds."""
    mean_volume_60 = _rolling_sum(trade_volume, 60, segment_start) / np.minimum(
        np.arange(len(mid)) - segment_start + 1, 60
    )
    output: dict[str, np.ndarray] = {}
    for horizon in horizons:
        if not 0 < horizon < VWAP_SECONDS:
            raise ValueError(f"invalid mechanical horizon {horizon}")
        retained = VWAP_SECONDS - horizon
        retained_volume = _rolling_sum(trade_volume, retained, segment_start)
        retained_notional = _rolling_sum(trade_notional, retained, segment_start)
        expiry = np.divide(
            retained_notional,
            retained_volume,
            out=current_vwap.copy() * PRICE_SCALE,
            where=retained_volume > 0,
        ) / PRICE_SCALE
        output[f"expiry_{horizon}"] = expiry
        for scale in volume_scales:
            expected_volume = np.maximum(mean_volume_60, 0.0) * horizon * scale
            projected_volume = retained_volume + expected_volume
            projected_notional = (
                retained_notional + expected_volume * mid * PRICE_SCALE
            )
            projected = np.divide(
                projected_notional,
                projected_volume,
                out=expiry.copy() * PRICE_SCALE,
                where=projected_volume > 0,
            ) / PRICE_SCALE
            output[f"flat_{scale:g}_{horizon}"] = projected
    return output


def build_base_features(rows: np.ndarray) -> tuple[np.ndarray, tuple[str, ...], np.ndarray]:
    series = build_state_series(rows)
    lines = series.lines
    segment_start = series.segment_start
    bid, ask, mid, vwap = lines.bid, lines.ask, lines.mid, lines.vwap_5m
    gap = (mid - vwap) / TICK_SIZE
    trade_volume = series.trade_volume
    trade_notional = series.trade_notional
    trade_buy = rows["trade_buy"].astype(np.float64)
    trade_sell = rows["trade_sell"].astype(np.float64)
    trade_delta = trade_buy - trade_sell
    add_bid = rows["add_bid"].astype(np.float64)
    add_ask = rows["add_ask"].astype(np.float64)
    cancel_bid = rows["cancel_bid"].astype(np.float64)
    cancel_ask = rows["cancel_ask"].astype(np.float64)
    modify_bid = rows["modify_bid_delta"].astype(np.float64)
    modify_ask = rows["modify_ask_delta"].astype(np.float64)
    ofi = (
        add_bid
        - add_ask
        - cancel_bid
        + cancel_ask
        + modify_bid
        - modify_ask
        + trade_buy
        - trade_sell
    )
    event_count = rows["count_all"].astype(np.float64)
    one_second_return = _lag_change(mid, 1, segment_start) / TICK_SIZE

    columns: list[np.ndarray] = []
    names: list[str] = []
    directional: list[int] = []

    def add(name: str, values: np.ndarray, *, oriented: bool = False) -> None:
        names.append(name)
        columns.append(np.asarray(values, dtype=np.float64))
        if oriented:
            directional.append(len(names) - 1)

    add("book_valid", lines.valid.astype(np.float64))
    add("log_mid_price", np.log(np.maximum(mid, 1e-6)))
    add("log_vwap_5m_price", np.log(np.maximum(vwap, 1e-6)))
    add("bid_from_vwap_ticks", (bid - vwap) / TICK_SIZE, oriented=True)
    add("ask_from_vwap_ticks", (ask - vwap) / TICK_SIZE, oriented=True)
    add("mid_from_vwap_ticks", gap, oriented=True)
    add("spread_ticks", (ask - bid) / TICK_SIZE)
    gap_velocity = _lag_change(gap, 1, segment_start)
    add("gap_velocity_1s", gap_velocity, oriented=True)
    add(
        "gap_acceleration_1s",
        _lag_change(gap_velocity, 1, segment_start),
        oriented=True,
    )
    add("gap_velocity_5s", _lag_change(gap, 5, segment_start), oriented=True)
    add("gap_velocity_15s", _lag_change(gap, 15, segment_start), oriented=True)
    add("absolute_gap_ticks", np.abs(gap))
    for window in (1, 5, 15, 60):
        add(
            f"vwap_5m_slope_{window}s_ticks",
            _lag_change(vwap, window, segment_start) / TICK_SIZE,
            oriented=True,
        )
        add(
            f"mid_momentum_{window}s_ticks",
            _lag_change(mid, window, segment_start) / TICK_SIZE,
            oriented=True,
        )
    add(
        "microprice_from_mid_ticks",
        (lines.microprice - mid) / TICK_SIZE,
        oriented=True,
    )
    add(
        "session_vwap_from_mid_ticks",
        (series.session_vwap - mid) / TICK_SIZE,
        oriented=True,
    )
    for level in ("1", "5", "10"):
        bid_size = rows[f"bid_size_{level}"].astype(np.float64)
        ask_size = rows[f"ask_size_{level}"].astype(np.float64)
        bid_count = rows[f"bid_count_{level}"].astype(np.float64)
        ask_count = rows[f"ask_count_{level}"].astype(np.float64)
        add(f"log_bid_size_{level}", np.log1p(bid_size))
        add(f"log_ask_size_{level}", np.log1p(ask_size))
        add(f"log_bid_count_{level}", np.log1p(bid_count))
        add(f"log_ask_count_{level}", np.log1p(ask_count))
        add(
            f"depth_imbalance_{level}",
            _safe_divide(bid_size - ask_size, bid_size + ask_size),
            oriented=True,
        )
    add("ofi_current", _signed_log1p(ofi), oriented=True)
    add(
        "trade_imbalance_current",
        _safe_divide(trade_delta, trade_volume),
        oriented=True,
    )
    add("log_trade_volume_current", np.log1p(trade_volume))
    add("log_event_count_current", np.log1p(event_count))
    for window in (5, 15, 60):
        rolling_volume = _rolling_sum(trade_volume, window, segment_start)
        add(
            f"ofi_{window}s",
            _signed_log1p(_rolling_sum(ofi, window, segment_start)),
            oriented=True,
        )
        add(
            f"trade_imbalance_{window}s",
            _safe_divide(
                _rolling_sum(trade_delta, window, segment_start), rolling_volume
            ),
            oriented=True,
        )
        add(f"log_trade_volume_{window}s", np.log1p(rolling_volume))
        add(
            f"log_event_count_{window}s",
            np.log1p(_rolling_sum(event_count, window, segment_start)),
        )
        add(
            f"volatility_{window}s_ticks",
            _rolling_std(one_second_return, window, segment_start),
        )
    second_of_day = (rows["ts"].astype(np.int64) // NS_SECOND) % 86_400
    angle = 2 * np.pi * second_of_day / 86_400
    add("time_sin", np.sin(angle))
    add("time_cos", np.cos(angle))

    projections = mechanical_vwap_projections(
        mid,
        vwap,
        trade_volume,
        trade_notional,
        segment_start,
    )
    for horizon in MECHANICAL_HORIZONS:
        expiry = projections[f"expiry_{horizon}"]
        add(
            f"mechanical_expiry_vwap_{horizon}s_from_vwap_ticks",
            (expiry - vwap) / TICK_SIZE,
            oriented=True,
        )
        for scale in VOLUME_SCALES:
            projected = projections[f"flat_{scale:g}_{horizon}"]
            scale_name = str(scale).replace(".", "p")
            add(
                f"mechanical_flat_mid_vwap_{horizon}s_volume_{scale_name}x_from_vwap_ticks",
                (projected - vwap) / TICK_SIZE,
                oriented=True,
            )

    matrix = np.column_stack(columns).astype(np.float32)
    np.nan_to_num(matrix, copy=False, nan=0.0, posinf=100.0, neginf=-100.0)
    np.clip(matrix, -100.0, 100.0, out=matrix)
    return matrix, tuple(names), np.asarray(directional, dtype=np.int64)


def _episode_segments(
    rows: np.ndarray,
    valid: np.ndarray,
) -> np.ndarray:
    ts = rows["ts"].astype(np.int64)
    broken = np.r_[
        True,
        (np.diff(ts) != NS_SECOND)
        | (rows["symbol"][1:] != rows["symbol"][:-1])
        | (~valid[1:])
        | (~valid[:-1]),
    ]
    return np.cumsum(broken, dtype=np.int64) - 1


def label_episodes(
    rows: np.ndarray,
    mid: np.ndarray,
    vwap: np.ndarray,
    trade_volume: np.ndarray,
    trade_notional: np.ndarray,
    valid: np.ndarray,
    *,
    month: int = 0,
    confirm_ticks: float = 1.0,
    confirm_seconds: int = 2,
    d_fraction: float = 0.20,
    pre_context_seconds: int = CONTEXT_SECONDS,
) -> tuple[EpisodeTable, np.ndarray, np.ndarray, tuple[str, ...], np.ndarray]:
    if confirm_seconds != 2:
        raise ValueError("PoC protocol fixes confirmation to two consecutive seconds")
    gap_ticks = (mid - vwap) / TICK_SIZE
    sign = np.zeros(len(gap_ticks), dtype=np.int8)
    sign[valid] = np.sign(gap_ticks[valid]).astype(np.int8)
    episode_segment = _episode_segments(rows, valid)
    nonzero = np.flatnonzero(valid & (sign != 0))
    transitions = nonzero[1:][
        (episode_segment[nonzero[1:]] == episode_segment[nonzero[:-1]])
        & (sign[nonzero[1:]] != sign[nonzero[:-1]])
    ]
    _, base_segment_id = _segments(rows["ts"].astype(np.int64), rows["symbol"])
    segment_start, _ = _segments(rows["ts"].astype(np.int64), rows["symbol"])

    labels = np.full(len(rows), PHASE_INVALID, dtype=np.uint8)
    extra_names = (
        "episode_active",
        "log_episode_age",
        "running_peak_gap_ticks",
        "retrace_from_running_peak_ticks",
        "gap_to_running_peak_ratio",
        "log_running_peak_age",
        "mid_move_from_cross_ticks",
        "vwap_move_from_cross_ticks",
        "log_cumulative_trade_volume",
        "cumulative_trade_imbalance",
        "cumulative_ofi",
    )
    extras = np.zeros((len(rows), len(extra_names)), dtype=np.float32)
    extra_directional = np.asarray([6, 7, 9, 10], dtype=np.int64)

    fields: dict[str, list[int]] = {
        "episode_id": [],
        "raw_start": [],
        "confirm": [],
        "end": [],
        "peak": [],
        "d_start": [],
        "orientation": [],
        "symbol": [],
    }
    add_bid = rows["add_bid"].astype(np.float64)
    add_ask = rows["add_ask"].astype(np.float64)
    cancel_bid = rows["cancel_bid"].astype(np.float64)
    cancel_ask = rows["cancel_ask"].astype(np.float64)
    modify_bid = rows["modify_bid_delta"].astype(np.float64)
    modify_ask = rows["modify_ask_delta"].astype(np.float64)
    known_delta = rows["trade_buy"].astype(np.float64) - rows["trade_sell"].astype(
        np.float64
    )
    ofi = (
        add_bid
        - add_ask
        - cancel_bid
        + cancel_ask
        + modify_bid
        - modify_ask
        + known_delta
    )
    local_id = 0
    for raw_start, end in zip(transitions[:-1], transitions[1:]):
        raw_start = int(raw_start)
        end = int(end)
        if (
            end <= raw_start + 1
            or base_segment_id[raw_start] != base_segment_id[end]
            or episode_segment[raw_start] != episode_segment[end]
        ):
            continue
        if raw_start - int(segment_start[raw_start]) < pre_context_seconds:
            continue
        orientation = int(sign[raw_start])
        oriented_gap = orientation * gap_ticks[raw_start:end]
        confirmation_mask = oriented_gap >= confirm_ticks - 1e-9
        confirmed = np.flatnonzero(confirmation_mask[:-1] & confirmation_mask[1:])
        if not len(confirmed):
            continue
        confirm = raw_start + int(confirmed[0]) + 1
        if confirm >= end:
            continue

        peak_gap = float(np.max(oriented_gap))
        peak_rel = int(np.flatnonzero(oriented_gap == peak_gap)[-1])
        peak = raw_start + peak_rel
        d_start = -1
        running_volume = 0.0
        running_notional = 0.0
        running_mid = 0.0
        inward_threshold = d_fraction * peak_gap
        for index in range(peak, end):
            running_volume += float(trade_volume[index])
            running_notional += float(trade_notional[index])
            running_mid += float(mid[index])
            if running_volume > 0:
                local_center = running_notional / running_volume / PRICE_SCALE
            else:
                local_center = running_mid / (index - peak + 1)
            inward = -orientation * (mid[index] - local_center) / TICK_SIZE
            if inward >= inward_threshold:
                d_start = index
                break

        labels[raw_start:peak] = PHASE_U
        if d_start >= 0:
            labels[peak:d_start] = PHASE_S
            labels[d_start:end] = PHASE_D
        else:
            labels[peak:end] = PHASE_S

        length = end - raw_start
        episode_slice = slice(raw_start, end)
        episode_gap = oriented_gap.astype(np.float64)
        running_peak = np.maximum.accumulate(episode_gap)
        running_peak_index = np.empty(length, dtype=np.int64)
        last_peak = 0
        for offset in range(length):
            if episode_gap[offset] >= running_peak[last_peak]:
                last_peak = offset
            running_peak_index[offset] = last_peak
        cumulative_volume = np.cumsum(trade_volume[episode_slice], dtype=np.float64)
        cumulative_known = np.cumsum(known_delta[episode_slice], dtype=np.float64)
        cumulative_ofi = np.cumsum(ofi[episode_slice], dtype=np.float64)
        extras[episode_slice, 0] = 1.0
        extras[episode_slice, 1] = np.log1p(np.arange(length))
        extras[episode_slice, 2] = running_peak
        extras[episode_slice, 3] = running_peak - episode_gap
        extras[episode_slice, 4] = _safe_divide(episode_gap, running_peak)
        extras[episode_slice, 5] = np.log1p(
            np.arange(length) - running_peak_index
        )
        extras[episode_slice, 6] = (
            mid[episode_slice] - mid[raw_start]
        ) / TICK_SIZE
        extras[episode_slice, 7] = (
            vwap[episode_slice] - vwap[raw_start]
        ) / TICK_SIZE
        extras[episode_slice, 8] = np.log1p(cumulative_volume)
        extras[episode_slice, 9] = _safe_divide(cumulative_known, cumulative_volume)
        extras[episode_slice, 10] = _signed_log1p(cumulative_ofi)

        fields["episode_id"].append(month * 1_000_000 + local_id)
        fields["raw_start"].append(raw_start)
        fields["confirm"].append(confirm)
        fields["end"].append(end)
        fields["peak"].append(peak)
        fields["d_start"].append(d_start)
        fields["orientation"].append(orientation)
        fields["symbol"].append(int(rows["symbol"][raw_start]))
        local_id += 1

    table = EpisodeTable(
        episode_id=np.asarray(fields["episode_id"], dtype=np.int64),
        raw_start=np.asarray(fields["raw_start"], dtype=np.int64),
        confirm=np.asarray(fields["confirm"], dtype=np.int64),
        end=np.asarray(fields["end"], dtype=np.int64),
        peak=np.asarray(fields["peak"], dtype=np.int64),
        d_start=np.asarray(fields["d_start"], dtype=np.int64),
        orientation=np.asarray(fields["orientation"], dtype=np.int8),
        symbol=np.asarray(fields["symbol"], dtype=np.uint64),
    )
    np.nan_to_num(extras, copy=False, nan=0.0, posinf=100.0, neginf=-100.0)
    np.clip(extras, -100.0, 100.0, out=extras)
    return table, labels, extras, extra_names, extra_directional


def _atomic_save_npy(path: Path, values: np.ndarray) -> None:
    partial = path.with_suffix(path.suffix + ".partial")
    with partial.open("wb") as writer:
        np.save(writer, values, allow_pickle=False)
    partial.replace(path)


def _source_fingerprint(path: Path) -> dict[str, int | str]:
    stat = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as reader:
        digest.update(reader.read(1_048_576))
    return {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "head_sha256": digest.hexdigest(),
    }


def build_month_cache(
    cadence_path: Path | str,
    cache_root: Path | str,
    *,
    force: bool = False,
) -> Path:
    cadence_path = Path(cadence_path)
    month = month_from_path(cadence_path)
    root = Path(cache_root) / str(month)
    manifest_path = root / "manifest.json"
    fingerprint = _source_fingerprint(cadence_path)
    if not force and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        required = (
            root / "features.npy",
            root / "episode_features.npy",
            root / "labels.npy",
            root / "episodes.npz",
        )
        if (
            manifest.get("cache_version") == CACHE_VERSION
            and manifest.get("source") == fingerprint
            and all(path.exists() for path in required)
        ):
            return root

    root.mkdir(parents=True, exist_ok=True)
    rows = load_cadence(cadence_path)
    series = build_state_series(rows)
    features, feature_names, directional = build_base_features(rows)
    episodes, labels, extras, extra_names, extra_directional = label_episodes(
        rows,
        series.mid,
        series.lines.vwap_5m,
        series.trade_volume,
        series.trade_notional,
        series.lines.valid,
        month=month,
    )
    _atomic_save_npy(root / "features.npy", features.astype(np.float16))
    _atomic_save_npy(root / "episode_features.npy", extras.astype(np.float16))
    _atomic_save_npy(root / "labels.npy", labels)
    np.savez(
        root / "episodes.npz",
        **{name: getattr(episodes, name) for name in episodes.__dataclass_fields__},
    )
    counts = np.bincount(labels[labels != PHASE_INVALID], minlength=3)
    manifest = {
        "cache_version": CACHE_VERSION,
        "month": month,
        "source": fingerprint,
        "rows": len(rows),
        "episodes": len(episodes),
        "live_seconds": int(np.sum(episodes.end - episodes.confirm)),
        "phase_counts_all_episode_seconds": {
            "U": int(counts[0]),
            "S": int(counts[1]),
            "D": int(counts[2]),
        },
        "feature_names": list(feature_names),
        "directional_indices": directional.tolist(),
        "episode_feature_names": list(extra_names),
        "episode_directional_indices": extra_directional.tolist(),
        "protocol": {
            "rolling_vwap_seconds": VWAP_SECONDS,
            "context_seconds": CONTEXT_SECONDS,
            "confirmation_ticks": 1.0,
            "confirmation_seconds": 2,
            "u_end": "last occurrence of completed-episode global maximum gap",
            "d_trigger_fraction": 0.20,
            "vwap_s": "cumulative all-trade VWAP from peak; cumulative Mid-TWAP until first trade",
            "mechanical_horizons_seconds": list(MECHANICAL_HORIZONS),
            "mechanical_volume_scales": list(VOLUME_SCALES),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return root


def load_month_cache(path: Path | str) -> MonthCache:
    root = Path(path)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    packed = np.load(root / "episodes.npz", allow_pickle=False)
    episodes = EpisodeTable(
        **{name: packed[name] for name in EpisodeTable.__dataclass_fields__}
    )
    return MonthCache(
        month=int(manifest["month"]),
        root=root,
        features=np.load(root / "features.npy", mmap_mode="r"),
        episode_features=np.load(root / "episode_features.npy", mmap_mode="r"),
        labels=np.load(root / "labels.npy", mmap_mode="r"),
        episodes=episodes,
        feature_names=tuple(manifest["feature_names"]),
        episode_feature_names=tuple(manifest["episode_feature_names"]),
        directional_indices=np.asarray(manifest["directional_indices"], dtype=np.int64),
        episode_directional_indices=np.asarray(
            manifest["episode_directional_indices"], dtype=np.int64
        ),
    )


def assemble_batch(
    caches: Sequence[MonthCache],
    month_index: np.ndarray,
    episode_index: np.ndarray,
    decision_index: np.ndarray,
    *,
    context_seconds: int = CONTEXT_SECONDS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    batch = len(month_index)
    if not (len(episode_index) == batch == len(decision_index)):
        raise ValueError("batch index arrays differ in length")
    state_dim = caches[0].state_dim
    pre = np.zeros((batch, context_seconds, state_dim), dtype=np.float32)
    live = np.zeros_like(pre)
    targets = np.empty(batch, dtype=np.int64)
    pre_offsets = np.arange(context_seconds, 0, -1, dtype=np.int64)
    live_offsets = np.arange(context_seconds - 1, -1, -1, dtype=np.int64)
    base_dim = caches[0].features.shape[1]
    for cache_id in np.unique(month_index):
        selected = np.flatnonzero(month_index == cache_id)
        cache = caches[int(cache_id)]
        ep_idx = episode_index[selected]
        starts = cache.episodes.raw_start[ep_idx]
        decisions = decision_index[selected]
        orientation = cache.episodes.orientation[ep_idx].astype(np.float32)

        pre_rows = starts[:, None] - pre_offsets[None, :]
        pre_base = np.asarray(cache.features[pre_rows], dtype=np.float32)
        pre_base[:, :, cache.directional_indices] *= orientation[:, None, None]
        pre[selected, :, :base_dim] = pre_base

        live_rows = decisions[:, None] - live_offsets[None, :]
        live_mask = live_rows >= starts[:, None]
        safe_rows = np.maximum(live_rows, starts[:, None])
        live_base = np.asarray(cache.features[safe_rows], dtype=np.float32)
        live_extra = np.asarray(cache.episode_features[safe_rows], dtype=np.float32)
        live_base[:, :, cache.directional_indices] *= orientation[:, None, None]
        live_extra[:, :, cache.episode_directional_indices] *= orientation[:, None, None]
        live_base *= live_mask[:, :, None]
        live_extra *= live_mask[:, :, None]
        live[selected, :, :base_dim] = live_base
        live[selected, :, base_dim:] = live_extra
        targets[selected] = np.asarray(cache.labels[decisions], dtype=np.int64)
    return pre, live, targets


def training_epoch_samples(
    caches: Sequence[MonthCache],
    *,
    seed: int,
    epoch: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One distribution-faithful prefix plus a low-weight end-U sample per episode."""
    rng = np.random.default_rng(seed + epoch * 1_000_003)
    months: list[np.ndarray] = []
    episodes: list[np.ndarray] = []
    decisions: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    for cache_id, cache in enumerate(caches):
        count = len(cache.episodes)
        ep = np.arange(count, dtype=np.int64)
        span = cache.episodes.end - cache.episodes.confirm
        uniform = cache.episodes.confirm + (
            rng.random(count) * span
        ).astype(np.int64)
        boundary = np.clip(
            cache.episodes.peak,
            cache.episodes.confirm,
            cache.episodes.end - 1,
        )
        months.append(np.full(count * 2, cache_id, dtype=np.int16))
        episodes.append(np.concatenate([ep, ep]))
        decisions.append(np.concatenate([uniform, boundary]))
        weights.append(
            np.concatenate(
                [np.ones(count, dtype=np.float32), np.full(count, 0.25, dtype=np.float32)]
            )
        )
    month_values = np.concatenate(months)
    episode_values = np.concatenate(episodes)
    decision_values = np.concatenate(decisions)
    weight_values = np.concatenate(weights)
    order = rng.permutation(len(month_values))
    return (
        month_values[order],
        episode_values[order],
        decision_values[order],
        weight_values[order],
    )


def all_live_samples(
    caches: Sequence[MonthCache],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    months: list[np.ndarray] = []
    episodes: list[np.ndarray] = []
    decisions: list[np.ndarray] = []
    for cache_id, cache in enumerate(caches):
        for episode_index, (left, right) in enumerate(
            zip(cache.episodes.confirm, cache.episodes.end)
        ):
            size = int(right - left)
            months.append(np.full(size, cache_id, dtype=np.int16))
            episodes.append(np.full(size, episode_index, dtype=np.int32))
            decisions.append(np.arange(left, right, dtype=np.int64))
    if not months:
        return (
            np.empty(0, dtype=np.int16),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int64),
        )
    return np.concatenate(months), np.concatenate(episodes), np.concatenate(decisions)


def batch_slices(length: int, batch_size: int) -> Iterator[slice]:
    for start in range(0, length, batch_size):
        yield slice(start, min(start + batch_size, length))
