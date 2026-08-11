from __future__ import annotations

import numpy as np


HORIZONS_NS = np.asarray(
    [500_000_000, 1_000_000_000, 2_000_000_000, 5_000_000_000, 10_000_000_000, 30_000_000_000],
    dtype=np.uint64,
)

HAZARD_EDGES_NS = np.asarray(
    [0, 100_000_000, 250_000_000, 500_000_000, 1_000_000_000,
     2_000_000_000, 5_000_000_000, 10_000_000_000, 30_000_000_000],
    dtype=np.uint64,
)


def empirical_survival_at(
    censor_times: np.ndarray,
    query: np.ndarray | int,
    floor: float = 0.05,
) -> np.ndarray:
    """Return the empirical administrative-censor survival at query times."""
    ordered = np.sort(np.asarray(censor_times, dtype=np.uint64))
    count = max(len(ordered), 1)
    values = (count - np.searchsorted(ordered, query, side="left")) / count
    return np.maximum(values, floor)


class _PrefixMin:
    def __init__(self, size: int) -> None:
        self.values = np.full(size + 1, np.iinfo(np.int64).max, dtype=np.int64)

    def update(self, position: int, value: int) -> None:
        position += 1
        while position < len(self.values):
            if value < self.values[position]:
                self.values[position] = value
            position += position & -position

    def query(self, position: int) -> int:
        if position < 0:
            return np.iinfo(np.int64).max
        position += 1
        result = np.iinfo(np.int64).max
        while position:
            result = min(result, int(self.values[position]))
            position -= position & -position
        return result


def next_fixed_barriers(oriented_half_ticks: np.ndarray, barrier_half_ticks: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Return next indices reaching fixed inward(+)/outward(-) barriers.

    Prices are discrete half-ticks and already oriented toward the target.  The
    Fenwick-tree implementation is O(n log price-levels), not O(n*horizon).
    """
    values = np.asarray(oriented_half_ticks, dtype=np.int64)
    levels = np.unique(values)
    low_tree = _PrefixMin(len(levels))
    high_tree = _PrefixMin(len(levels))
    missing = np.iinfo(np.int64).max
    inward = np.full(len(values), -1, dtype=np.int64)
    outward = np.full(len(values), -1, dtype=np.int64)
    for index in range(len(values) - 1, -1, -1):
        low_rank = int(np.searchsorted(levels, values[index] - barrier_half_ticks, side="right") - 1)
        high_rank = int(np.searchsorted(levels, values[index] + barrier_half_ticks, side="left"))
        low_hit = low_tree.query(low_rank)
        high_hit = high_tree.query(len(levels) - high_rank - 1)
        if low_hit != missing:
            outward[index] = low_hit
        if high_hit != missing:
            inward[index] = high_hit
        rank = int(np.searchsorted(levels, values[index]))
        low_tree.update(rank, index)
        high_tree.update(len(levels) - rank - 1, index)
    return inward, outward


def competing_labels(
    timestamps: np.ndarray,
    inward: np.ndarray,
    outward: np.ndarray,
    horizons_ns: np.ndarray = HORIZONS_NS,
) -> np.ndarray:
    """Encode O=0, N=1, I=2 for every row and horizon."""
    ts = np.asarray(timestamps, dtype=np.uint64)
    labels = np.ones((len(ts), len(horizons_ns)), dtype=np.int8)
    for column, horizon in enumerate(horizons_ns):
        in_ok = inward >= 0
        out_ok = outward >= 0
        in_dt = np.full(len(ts), np.iinfo(np.uint64).max, dtype=np.uint64)
        out_dt = np.full(len(ts), np.iinfo(np.uint64).max, dtype=np.uint64)
        in_dt[in_ok] = ts[inward[in_ok]] - ts[in_ok]
        out_dt[out_ok] = ts[outward[out_ok]] - ts[out_ok]
        labels[(in_dt <= horizon) & (in_dt < out_dt), column] = 2
        labels[(out_dt <= horizon) & (out_dt < in_dt), column] = 0
    return labels


def causal_ewma(values: np.ndarray, timestamps: np.ndarray, episodes: np.ndarray, half_life_ns: int) -> np.ndarray:
    output = np.empty(len(values), dtype=np.float32)
    state = 0.0
    last_ts = 0
    last_episode = -1
    decay_scale = np.log(2.0) / float(half_life_ns)
    for index, (value, raw_ts, raw_episode) in enumerate(zip(values, timestamps, episodes, strict=True)):
        timestamp = int(raw_ts)
        episode = int(raw_episode)
        if episode != last_episode:
            state = float(value)
        else:
            decay = np.exp(-decay_scale * max(timestamp - last_ts, 0))
            state = decay * state + (1.0 - decay) * float(value)
        output[index] = state
        last_ts = timestamp
        last_episode = episode
    return output


def cumulative_incidence(hazard_probability: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert conditional [none,O,I,V] hazards into cumulative incidence."""
    probability = np.asarray(hazard_probability, dtype=np.float64)
    if probability.ndim != 3 or probability.shape[2] != 4:
        raise ValueError("expected [samples,bins,4] probabilities")
    survival = np.ones(probability.shape[0], dtype=np.float64)
    incidence = np.zeros((probability.shape[0], probability.shape[1], 3), dtype=np.float64)
    cumulative = np.zeros((probability.shape[0], 3), dtype=np.float64)
    for bin_index in range(probability.shape[1]):
        increment = survival[:, None] * probability[:, bin_index, 1:]
        cumulative += increment
        incidence[:, bin_index] = cumulative
        survival *= probability[:, bin_index, 0]
    return incidence, survival
