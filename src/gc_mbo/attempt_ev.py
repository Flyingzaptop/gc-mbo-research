from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from gc_mbo.fifo_horizon import load_fifo_horizon


HORIZON_SECONDS = np.array([1, 2, 5, 10, 30, 60, 120, 300], dtype=np.int32)
LATENCIES_MS = [50, 100, 250, 500]
ACTION_SIDES = np.repeat(np.array([1, -1], dtype=np.int8), len(HORIZON_SECONDS))
ACTION_HORIZONS = np.tile(HORIZON_SECONDS, 2)
ACTION_SIDE_INDEX = np.repeat(np.arange(2, dtype=np.int8), len(HORIZON_SECONDS))
ACTION_HORIZON_INDEX = np.tile(np.arange(len(HORIZON_SECONDS), dtype=np.int8), 2)
TTL_NS = 500_000_000


@dataclass
class AttemptMonth:
    month: int
    n_samples: int
    signal_ts: dict[int, np.ndarray]
    arrival_ts: dict[int, np.ndarray]
    net: dict[int, np.ndarray]
    candidate_id: dict[int, np.ndarray]
    candidates: pd.DataFrame
    outcomes: pd.DataFrame

    def fill(self, latency_ms: int) -> np.ndarray:
        return self.candidate_id[latency_ms] >= 0

    def action_target(self, latency_ms: int) -> np.ndarray:
        return self.net[latency_ms].reshape(self.n_samples, -1)


def load_attempt_month(features: Path, out: Path, month: int) -> AttemptMonth:
    labels, _, _ = load_fifo_horizon(
        features / f"fifo_horizon_conservative_{month}.labels.bin.zst"
    )
    candidates = pd.read_csv(
        out / f"attempt_target_candidates_{month}.csv",
        dtype={
            "candidate_id": "int64",
            "month": "int32",
            "latency_ms": "int32",
            "sample_index": "int32",
            "arrival_ts": "uint64",
            "cancel_ack_ts": "uint64",
            "fill_ts": "uint64",
            "side": "int8",
            "entry_raw": "int64",
            "instrument_id": "uint32",
        },
    )
    outcomes = pd.read_csv(
        out / f"attempt_targets_{month}.csv",
        dtype={
            "candidate_id": "int64",
            "latency_ms": "int32",
            "sample_index": "int32",
            "side": "int8",
            "fill_ts": "uint64",
            "entry_raw": "int64",
            "horizon_s": "int32",
            "scheduled_ts": "uint64",
            "exit_ts": "uint64",
            "exit_raw": "int64",
            "observations": "int64",
            "completed": "int8",
        },
    )
    if len(outcomes) != len(candidates) * len(HORIZON_SECONDS):
        raise RuntimeError(f"target row mismatch for {month}")
    if not np.all(outcomes.completed.to_numpy() == 1):
        raise RuntimeError(f"incomplete target rows for {month}")
    expected_schedule = outcomes.fill_ts.to_numpy(dtype=np.uint64) + (
        outcomes.horizon_s.to_numpy(dtype=np.uint64) * np.uint64(1_000_000_000)
    )
    if not np.array_equal(outcomes.scheduled_ts.to_numpy(dtype=np.uint64), expected_schedule):
        raise RuntimeError(f"scheduled timestamp mismatch for {month}")
    if (outcomes.exit_reason == "fallback").any():
        raise RuntimeError(f"retroactive fallback found for {month}")
    first_latency = labels[labels["latency_ms"] == LATENCIES_MS[0]]
    n_samples = len(first_latency)
    signal_ts: dict[int, np.ndarray] = {}
    arrival_ts: dict[int, np.ndarray] = {}
    net: dict[int, np.ndarray] = {}
    candidate_id: dict[int, np.ndarray] = {}
    horizon_map = {int(value): index for index, value in enumerate(HORIZON_SECONDS)}
    for latency_ms in LATENCIES_MS:
        rows = labels[labels["latency_ms"] == latency_ms]
        if len(rows) != n_samples or not np.array_equal(
            rows["sample_index"], np.arange(n_samples, dtype=np.uint32)
        ):
            raise RuntimeError(f"label order mismatch {month}/L{latency_ms}")
        signal_ts[latency_ms] = rows["signal_ts"].copy()
        arrival_ts[latency_ms] = rows["arrival_ts"].copy()
        target = np.zeros((n_samples, 2, len(HORIZON_SECONDS)), dtype=np.float32)
        ids = np.full((n_samples, 2), -1, dtype=np.int64)
        month_candidates = candidates[candidates.latency_ms == latency_ms]
        for item in month_candidates.itertuples(index=False):
            side_index = 0 if int(item.side) > 0 else 1
            sample = int(item.sample_index)
            if ids[sample, side_index] >= 0:
                raise RuntimeError(f"duplicate fill scenario {month}/L{latency_ms}/{sample}/{item.side}")
            ids[sample, side_index] = int(item.candidate_id)
        month_outcomes = outcomes[outcomes.latency_ms == latency_ms]
        for item in month_outcomes.itertuples(index=False):
            side_index = 0 if int(item.side) > 0 else 1
            target[int(item.sample_index), side_index, horizon_map[int(item.horizon_s)]] = float(
                item.net_usd
            )
        if int((ids >= 0).sum()) != len(month_candidates):
            raise RuntimeError(f"candidate matrix mismatch {month}/L{latency_ms}")
        net[latency_ms] = target
        candidate_id[latency_ms] = ids
    return AttemptMonth(
        month=month,
        n_samples=n_samples,
        signal_ts=signal_ts,
        arrival_ts=arrival_ts,
        net=net,
        candidate_id=candidate_id,
        candidates=candidates,
        outcomes=outcomes,
    )


def action_design(base: np.ndarray) -> np.ndarray:
    n, width = base.shape
    output = np.empty((n, len(ACTION_SIDES), width + 2), dtype=np.float32)
    output[:, :, :width] = base[:, None, :]
    output[:, :, width] = ACTION_SIDES[None, :]
    output[:, :, width + 1] = np.log1p(ACTION_HORIZONS)[None, :] / np.log1p(300.0)
    return output.reshape(n * len(ACTION_SIDES), width + 2)


def fill_design(base: np.ndarray) -> np.ndarray:
    n, width = base.shape
    output = np.empty((n, 2, width + 1), dtype=np.float32)
    output[:, :, :width] = base[:, None, :]
    output[:, 0, width] = 1.0
    output[:, 1, width] = -1.0
    return output.reshape(n * 2, width + 1)


def select_action(prediction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    best = np.argmax(prediction, axis=1).astype(np.int16)
    score = prediction[np.arange(len(prediction)), best]
    no_trade = ~np.isfinite(score) | (score <= 0.0)
    best[no_trade] = -1
    score[no_trade] = 0.0
    return best, score
