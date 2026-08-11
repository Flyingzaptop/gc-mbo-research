from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .binary import load_cadence


NS_SECOND = 1_000_000_000
PRICE_SCALE = 1_000_000_000.0
TICK_SIZE = 0.10
FIXED_LOTS = 0.01
OUNCES_PER_LOT = 100.0
POSITION_OZ = FIXED_LOTS * OUNCES_PER_LOT
CTRADER_SPREAD_USD = 0.03
ROUND_TRIP_COMMISSION_USD = 0.27
ROUND_TRIP_ALL_IN_USD = CTRADER_SPREAD_USD + ROUND_TRIP_COMMISSION_USD
TIMING_TOLERANCE_TICKS = 1.0
MIN_RETRACE_TICKS = 1.0
SIDE_RESOLVED_VWAP = "side_resolved_v1_excludes_T_side_N_from_rolling_vwap"
ALL_TRADE_VWAP = "all_trade_v2_uses_session_counter_deltas_for_T_side_N"


@dataclass
class CandidateSet:
    features: np.ndarray
    feature_names: tuple[str, ...]
    ts: np.ndarray
    raw_index: np.ndarray
    crossing_index: np.ndarray
    episode: np.ndarray
    entry_mid: np.ndarray
    exit_mid: np.ndarray
    entry_bid: np.ndarray
    entry_ask: np.ndarray
    exit_bid: np.ndarray
    exit_ask: np.ndarray
    entry_px: np.ndarray
    exit_px: np.ndarray
    direction: np.ndarray
    gross_ticks: np.ndarray
    net_ticks: np.ndarray
    timing_label: np.ndarray
    regret_ticks: np.ndarray
    retrace_ticks: np.ndarray
    armed_wait_seconds: np.ndarray
    sample_weight: np.ndarray

    def __len__(self) -> int:
        return len(self.ts)


def _segments(ts: np.ndarray, symbol: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    broken = np.r_[True, (np.diff(ts.astype(np.int64)) != NS_SECOND) | (symbol[1:] != symbol[:-1])]
    starts = np.maximum.accumulate(np.where(broken, np.arange(len(ts)), 0))
    ids = np.cumsum(broken, dtype=np.int64) - 1
    return starts, ids


def _vwap_trade_totals(
    rows: np.ndarray,
    segment_start: np.ndarray,
    feature_semantics: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return causal per-cadence trade volume/notional for a VWAP version."""
    known_volume = (
        rows["trade_buy"].astype(np.float64)
        + rows["trade_sell"].astype(np.float64)
    )
    known_notional = rows["trade_notional"].astype(np.float64)
    if feature_semantics == SIDE_RESOLVED_VWAP:
        return known_volume, known_notional
    if feature_semantics != ALL_TRADE_VWAP:
        raise ValueError(f"unknown feature_semantics: {feature_semantics}")

    total_volume = known_volume.copy()
    total_notional = known_notional.copy()
    index = np.arange(len(rows))
    inside = index > segment_start
    current = np.flatnonzero(inside)
    previous = current - 1
    session_volume = rows["session_volume"].astype(np.float64)
    session_notional = rows["session_notional"].astype(np.float64)
    reset = session_volume[current] < session_volume[previous]
    normal = current[~reset]
    restarted = current[reset]
    total_volume[normal] = session_volume[normal] - session_volume[normal - 1]
    total_notional[normal] = (
        session_notional[normal] - session_notional[normal - 1]
    )
    total_volume[restarted] = session_volume[restarted]
    total_notional[restarted] = session_notional[restarted]
    if (total_volume < -1e-6).any() or (total_notional < -1e-3).any():
        raise ValueError("negative all-trade counter delta")
    return np.maximum(total_volume, 0.0), np.maximum(total_notional, 0.0)


def _rolling_sum(values: np.ndarray, window: int, segment_start: np.ndarray) -> np.ndarray:
    values = values.astype(np.float64, copy=False)
    cumulative = np.r_[0.0, np.cumsum(values, dtype=np.float64)]
    index = np.arange(len(values))
    start = np.maximum(segment_start, index + 1 - window)
    return cumulative[index + 1] - cumulative[start]


def _rolling_std(values: np.ndarray, window: int, segment_start: np.ndarray) -> np.ndarray:
    total = _rolling_sum(values, window, segment_start)
    total2 = _rolling_sum(values * values, window, segment_start)
    count = np.minimum(np.arange(len(values)) - segment_start + 1, window)
    return np.sqrt(np.maximum(total2 / count - (total / count) ** 2, 0.0))


def _lag_change(values: np.ndarray, lag: int, segment_start: np.ndarray) -> np.ndarray:
    index = np.arange(len(values))
    previous = index - lag
    valid = previous >= segment_start
    out = np.zeros(len(values), dtype=np.float64)
    out[valid] = values[valid] - values[previous[valid]]
    return out


def _signed_log1p(values: np.ndarray) -> np.ndarray:
    return np.sign(values) * np.log1p(np.abs(values))


def _execution_prices(
    direction: np.ndarray,
    entry_mid: np.ndarray,
    exit_mid: np.ndarray,
    spread_usd: float = CTRADER_SPREAD_USD,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    half_spread = spread_usd * 0.5
    entry_bid = entry_mid - half_spread
    entry_ask = entry_mid + half_spread
    exit_bid = exit_mid - half_spread
    exit_ask = exit_mid + half_spread
    entry = np.where(direction > 0, entry_ask, entry_bid)
    exit_ = np.where(direction > 0, exit_bid, exit_ask)
    return entry_bid, entry_ask, exit_bid, exit_ask, entry, exit_


def _timing_target(
    episode: np.ndarray,
    net_ticks: np.ndarray,
    tolerance_ticks: float = TIMING_TOLERANCE_TICKS,
) -> tuple[np.ndarray, np.ndarray]:
    boundaries = np.r_[0, np.flatnonzero(episode[1:] != episode[:-1]) + 1, len(episode)]
    regret = np.empty(len(episode), dtype=np.float32)
    labels = np.zeros(len(episode), dtype=bool)
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        best = float(np.max(net_ticks[left:right]))
        regret[left:right] = best - net_ticks[left:right]
        labels[left:right] = (regret[left:right] <= tolerance_ticks) & (net_ticks[left:right] > 0)
    return labels, regret


def build_candidates(
    cadence_path,
    month: int,
    arm_ticks: float = 2.0,
    round_trip_commission_usd: float = ROUND_TRIP_COMMISSION_USD,
    position_oz: float = POSITION_OZ,
    timing_tolerance_ticks: float = TIMING_TOLERANCE_TICKS,
    feature_semantics: str = SIDE_RESOLVED_VWAP,
) -> CandidateSet:
    rows = load_cadence(cadence_path)
    n = len(rows)
    index = np.arange(n)
    ts = rows["ts"].astype(np.int64)
    segment_start, segment_id = _segments(ts, rows["symbol"])
    segment_age = index - segment_start

    bid = rows["bid_px"].astype(np.float64) / PRICE_SCALE
    ask = rows["ask_px"].astype(np.float64) / PRICE_SCALE
    mid = (bid + ask) * 0.5
    trade_buy = rows["trade_buy"].astype(np.float64)
    trade_sell = rows["trade_sell"].astype(np.float64)
    trade_volume, trade_notional = _vwap_trade_totals(
        rows, segment_start, feature_semantics
    )
    vwap_volume = _rolling_sum(trade_volume, 300, segment_start)
    vwap_notional = _rolling_sum(trade_notional, 300, segment_start)
    vwap = np.divide(
        vwap_notional,
        vwap_volume,
        out=np.full(n, np.nan),
        where=vwap_volume > 0,
    ) / PRICE_SCALE
    delta_ticks = (vwap - mid) / TICK_SIZE
    valid = (
        (segment_age >= 299)
        & (rows["book_valid"] == 1)
        & (bid > 0)
        & (ask > bid)
        & np.isfinite(delta_ticks)
    )

    sign = np.zeros(n, dtype=np.int8)
    sign[valid] = np.sign(delta_ticks[valid]).astype(np.int8)
    nonzero = np.flatnonzero(valid & (sign != 0))
    transitions = nonzero[1:][
        (segment_id[nonzero[1:]] == segment_id[nonzero[:-1]])
        & (sign[nonzero[1:]] != sign[nonzero[:-1]])
    ]

    candidate_indices: list[np.ndarray] = []
    crossing_indices: list[np.ndarray] = []
    episode_ids: list[np.ndarray] = []
    directions: list[np.ndarray] = []
    exit_mids: list[np.ndarray] = []
    exit_bids: list[np.ndarray] = []
    exit_asks: list[np.ndarray] = []
    ages: list[np.ndarray] = []
    armed_ages: list[np.ndarray] = []
    maxima: list[np.ndarray] = []
    episode_lengths: list[np.ndarray] = []
    local_episode = 0
    for start, end in zip(transitions[:-1], transitions[1:]):
        if segment_id[start] != segment_id[end] or end <= start + 1:
            continue
        direction = int(sign[start])
        excursion = np.abs(delta_ticks[start:end])
        armed = np.flatnonzero(excursion >= arm_ticks)
        if not len(armed):
            continue
        armed_start = start + int(armed[0])
        candidates = np.arange(armed_start, end, dtype=np.int64)
        running_max = np.maximum.accumulate(excursion)[candidates - start]
        episode_id = month * 1_000_000 + local_episode
        local_episode += 1
        candidate_indices.append(candidates)
        crossing_indices.append(np.full(len(candidates), end, dtype=np.int64))
        episode_ids.append(np.full(len(candidates), episode_id, dtype=np.int64))
        directions.append(np.full(len(candidates), direction, dtype=np.int8))
        exit_mids.append(np.full(len(candidates), mid[end], dtype=np.float64))
        exit_bids.append(np.full(len(candidates), bid[end], dtype=np.float64))
        exit_asks.append(np.full(len(candidates), ask[end], dtype=np.float64))
        ages.append(candidates - start)
        armed_ages.append(candidates - armed_start)
        maxima.append(running_max)
        episode_lengths.append(np.full(len(candidates), len(candidates), dtype=np.int32))
    if not candidate_indices:
        raise ValueError(f"No armed VWAP episodes in {cadence_path}")

    ci = np.concatenate(candidate_indices)
    crossing_index = np.concatenate(crossing_indices)
    episode = np.concatenate(episode_ids)
    direction = np.concatenate(directions).astype(np.float64)
    exit_mid = np.concatenate(exit_mids)
    exit_bid = np.concatenate(exit_bids)
    exit_ask = np.concatenate(exit_asks)
    age = np.concatenate(ages).astype(np.float64)
    armed_age = np.concatenate(armed_ages).astype(np.float64)
    max_excursion = np.concatenate(maxima)
    lengths = np.concatenate(episode_lengths).astype(np.float64)
    distance = np.abs(delta_ticks[ci])
    retrace_ticks = max_excursion - distance

    bid_size_1 = rows["bid_size_1"].astype(np.float64)
    ask_size_1 = rows["ask_size_1"].astype(np.float64)
    microprice = (
        bid_size_1 * ask + ask_size_1 * bid
    ) / np.maximum(bid_size_1 + ask_size_1, 1.0)
    add_bid = rows["add_bid"].astype(np.float64)
    add_ask = rows["add_ask"].astype(np.float64)
    cancel_bid = rows["cancel_bid"].astype(np.float64)
    cancel_ask = rows["cancel_ask"].astype(np.float64)
    modify_bid = rows["modify_bid_delta"].astype(np.float64)
    modify_ask = rows["modify_ask_delta"].astype(np.float64)
    ofi = add_bid - add_ask - cancel_bid + cancel_ask + modify_bid - modify_ask + trade_buy - trade_sell
    trade_delta = trade_buy - trade_sell
    event_count = rows["count_all"].astype(np.float64)
    one_second_return = _lag_change(mid, 1, segment_start) / TICK_SIZE

    columns: list[np.ndarray] = [
        distance,
        max_excursion,
        retrace_ticks,
        np.log1p(age),
        np.log1p(armed_age),
        direction,
        (ask[ci] - bid[ci]) / TICK_SIZE,
    ]
    names = [
        "distance_ticks",
        "max_excursion_ticks",
        "retrace_ticks",
        "log_episode_age",
        "log_armed_age",
        "direction",
        "spread_ticks",
    ]
    for level in ("1", "5", "10"):
        bs = rows[f"bid_size_{level}"].astype(np.float64)
        ass = rows[f"ask_size_{level}"].astype(np.float64)
        bc = rows[f"bid_count_{level}"].astype(np.float64)
        ac = rows[f"ask_count_{level}"].astype(np.float64)
        columns.extend(
            [
                np.log1p(bs[ci]),
                np.log1p(ass[ci]),
                (bs[ci] - ass[ci]) / np.maximum(bs[ci] + ass[ci], 1.0) * direction,
                np.log1p(bc[ci]),
                np.log1p(ac[ci]),
            ]
        )
        names.extend(
            [
                f"log_bid_size_{level}",
                f"log_ask_size_{level}",
                f"directional_depth_imbalance_{level}",
                f"log_bid_count_{level}",
                f"log_ask_count_{level}",
            ]
        )
    columns.extend(
        [
            (microprice[ci] - mid[ci]) / TICK_SIZE * direction,
            _signed_log1p(ofi[ci]) * direction,
            trade_delta[ci] / np.maximum(trade_volume[ci], 1.0) * direction,
            np.log1p(trade_volume[ci]),
            np.log1p(event_count[ci]),
        ]
    )
    names.extend(
        [
            "directional_microprice_ticks",
            "directional_ofi_current",
            "directional_trade_imbalance_current",
            "log_trade_volume_current",
            "log_event_count_current",
        ]
    )
    for window in (5, 15, 60):
        rolling_ofi = _rolling_sum(ofi, window, segment_start)
        rolling_trade_delta = _rolling_sum(trade_delta, window, segment_start)
        rolling_trade_volume = _rolling_sum(trade_volume, window, segment_start)
        rolling_events = _rolling_sum(event_count, window, segment_start)
        columns.extend(
            [
                _lag_change(mid, window, segment_start)[ci] / TICK_SIZE * direction,
                _lag_change(vwap, window, segment_start)[ci] / TICK_SIZE * direction,
                _rolling_std(one_second_return, window, segment_start)[ci],
                _signed_log1p(rolling_ofi[ci]) * direction,
                rolling_trade_delta[ci] / np.maximum(rolling_trade_volume[ci], 1.0) * direction,
                np.log1p(rolling_trade_volume[ci]),
                np.log1p(rolling_events[ci]),
            ]
        )
        names.extend(
            [
                f"directional_mid_momentum_{window}s",
                f"directional_vwap_slope_{window}s",
                f"volatility_{window}s",
                f"directional_ofi_{window}s",
                f"directional_trade_imbalance_{window}s",
                f"log_trade_volume_{window}s",
                f"log_event_count_{window}s",
            ]
        )
    second_of_day = (ts[ci] // NS_SECOND) % 86_400
    angle = 2 * np.pi * second_of_day / 86_400
    columns.extend([np.sin(angle), np.cos(angle)])
    names.extend(["time_sin", "time_cos"])

    features = np.nan_to_num(
        np.column_stack(columns).astype(np.float32), nan=0.0, posinf=100.0, neginf=-100.0
    )
    entry_mid = mid[ci]
    entry_bid, entry_ask, exit_bid, exit_ask, entry_px, exit_px = _execution_prices(
        direction, entry_mid, exit_mid
    )
    gross_ticks = direction * (exit_px - entry_px) / TICK_SIZE
    net_ticks = gross_ticks - round_trip_commission_usd / (position_oz * TICK_SIZE)
    timing_label, regret_ticks = _timing_target(
        episode, net_ticks, tolerance_ticks=timing_tolerance_ticks
    )
    timing_label &= retrace_ticks >= MIN_RETRACE_TICKS
    weight = (1.0 / np.sqrt(lengths)).astype(np.float32)
    weight /= weight.mean()
    return CandidateSet(
        features=features,
        feature_names=tuple(names),
        ts=ts[ci],
        raw_index=ci,
        crossing_index=crossing_index,
        episode=episode,
        entry_mid=entry_mid,
        exit_mid=exit_mid,
        entry_bid=entry_bid,
        entry_ask=entry_ask,
        exit_bid=exit_bid,
        exit_ask=exit_ask,
        entry_px=entry_px,
        exit_px=exit_px,
        direction=direction.astype(np.int8),
        gross_ticks=gross_ticks.astype(np.float32),
        net_ticks=net_ticks.astype(np.float32),
        timing_label=timing_label,
        regret_ticks=regret_ticks,
        retrace_ticks=retrace_ticks.astype(np.float32),
        armed_wait_seconds=armed_age.astype(np.float32),
        sample_weight=weight,
    )


def select_first_entries(
    candidates: CandidateSet,
    scores: np.ndarray,
    threshold: float,
    min_retrace_ticks: float = MIN_RETRACE_TICKS,
) -> np.ndarray:
    qualifying = np.flatnonzero(
        (scores >= threshold) & (candidates.retrace_ticks >= min_retrace_ticks)
    )
    if not len(qualifying):
        return qualifying
    episodes = candidates.episode[qualifying]
    return qualifying[np.r_[True, episodes[1:] != episodes[:-1]]]


def simulate(
    candidates: CandidateSet,
    selected: np.ndarray,
    initial_bank: float = 1_000.0,
    initial_peak: float | None = None,
    position_lots: float = FIXED_LOTS,
    ounces_per_lot: float = OUNCES_PER_LOT,
    round_trip_commission_usd: float = ROUND_TRIP_COMMISSION_USD,
    dead_below: float = 10.0,
) -> tuple[dict, list[dict]]:
    bank = float(initial_bank)
    peak = float(initial_peak if initial_peak is not None else initial_bank)
    max_drawdown = 0.0
    ledger: list[dict] = []
    gross_profit = 0.0
    gross_loss = 0.0
    died = False
    quantity_oz = position_lots * ounces_per_lot
    for i in selected:
        notional = quantity_oz * float(candidates.entry_mid[i])
        pnl = (
            quantity_oz
            * float(candidates.direction[i])
            * (float(candidates.exit_px[i]) - float(candidates.entry_px[i]))
            - round_trip_commission_usd
        )
        bank += pnl
        if pnl >= 0:
            gross_profit += pnl
        else:
            gross_loss -= pnl
        peak = max(peak, bank)
        drawdown = (peak - bank) / peak if peak > 0 else 1.0
        max_drawdown = max(max_drawdown, drawdown)
        ledger.append(
            {
                "ts": int(candidates.ts[i]),
                "episode": int(candidates.episode[i]),
                "direction": int(candidates.direction[i]),
                "entry_mid": float(candidates.entry_mid[i]),
                "exit_mid": float(candidates.exit_mid[i]),
                "entry_bid": float(candidates.entry_bid[i]),
                "entry_ask": float(candidates.entry_ask[i]),
                "exit_bid": float(candidates.exit_bid[i]),
                "exit_ask": float(candidates.exit_ask[i]),
                "entry_px": float(candidates.entry_px[i]),
                "exit_px": float(candidates.exit_px[i]),
                "gross_ticks": float(candidates.gross_ticks[i]),
                "net_ticks": float(candidates.net_ticks[i]),
                "regret_ticks": float(candidates.regret_ticks[i]),
                "retrace_ticks": float(candidates.retrace_ticks[i]),
                "armed_wait_seconds": float(candidates.armed_wait_seconds[i]),
                "position_lots": float(position_lots),
                "quantity_oz": float(quantity_oz),
                "round_trip_commission_usd": float(round_trip_commission_usd),
                "notional": float(notional),
                "pnl": float(pnl),
                "bank": float(bank),
                "peak_bank": float(peak),
            }
        )
        if bank < dead_below:
            died = True
            break
    wins = sum(row["pnl"] > 0 for row in ledger)
    result = {
        "initial_bank": float(initial_bank),
        "final_bank": float(bank),
        "peak_bank": float(peak),
        "trades": len(ledger),
        "wins": wins,
        "win_rate_pct": 100.0 * wins / len(ledger) if ledger else 0.0,
        "max_drawdown_pct": 100.0 * max_drawdown,
        "profit_factor": gross_profit / gross_loss if gross_loss > 0 else None,
        "died": died,
        "dead_ts": ledger[-1]["ts"] if died and ledger else None,
        "average_net_ticks": float(np.mean([row["net_ticks"] for row in ledger])) if ledger else 0.0,
        "immediate_entry_pct": (
            100.0 * sum(row["armed_wait_seconds"] == 0 for row in ledger) / len(ledger)
            if ledger
            else 0.0
        ),
        "median_wait_seconds": (
            float(np.median([row["armed_wait_seconds"] for row in ledger])) if ledger else 0.0
        ),
        "p90_wait_seconds": (
            float(np.quantile([row["armed_wait_seconds"] for row in ledger], 0.9))
            if ledger
            else 0.0
        ),
    }
    return result, ledger
