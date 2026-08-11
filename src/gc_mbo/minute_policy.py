from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import xgboost as xgb


@dataclass(frozen=True)
class EntryDecision:
    direction: int
    execution_price: float
    score: float
    episode_id: int
    entry_ts_ns: int
    exit_due_ts_ns: int


class MinuteBoundaryPolicy:
    """Causal runtime policy matching the validated offline simulation."""

    threshold = -0.07151313793438445
    default_exit_seconds = 120
    minimum_retrace_ticks = 1.0
    last_allowed_utc_hour = 15

    def __init__(
        self,
        model_path: Path | str,
        best_iteration: int = 14,
        long_only: bool = True,
        exit_seconds: int = default_exit_seconds,
    ):
        if exit_seconds <= 0:
            raise ValueError("exit_seconds must be positive")
        self.model = xgb.Booster()
        self.model.load_model(model_path)
        self.best_iteration = best_iteration
        self.long_only = long_only
        self.exit_seconds = int(exit_seconds)
        self.consumed_episode: int | None = None

    @staticmethod
    def augment_features(base_features: np.ndarray, ts_ns: int) -> np.ndarray:
        hour = (ts_ns // 3_600_000_000_000) % 24
        day = ts_ns // 86_400_000_000_000
        weekday = (day + 3) % 7
        extra = np.array(
            [
                np.sin(2 * np.pi * hour / 24),
                np.cos(2 * np.pi * hour / 24),
                np.sin(2 * np.pi * weekday / 7),
                np.cos(2 * np.pi * weekday / 7),
            ],
            dtype=np.float32,
        )
        return np.concatenate([np.asarray(base_features, dtype=np.float32), extra])

    def try_entry(
        self,
        *,
        ts_ns: int,
        episode_id: int,
        direction: int,
        retrace_ticks: float,
        base_features: np.ndarray,
        bid: float,
        ask: float,
        position_is_open: bool,
    ) -> EntryDecision | None:
        second = (ts_ns // 1_000_000_000) % 60
        hour = (ts_ns // 3_600_000_000_000) % 24
        if (
            position_is_open
            or second != 0
            or hour > self.last_allowed_utc_hour
            or retrace_ticks < self.minimum_retrace_ticks
            or self.consumed_episode == episode_id
            or direction not in (-1, 1)
            or (self.long_only and direction < 0)
            or not (np.isfinite(bid) and np.isfinite(ask) and 0 < bid < ask)
            or not np.isfinite(np.asarray(base_features)).all()
        ):
            return None
        features = self.augment_features(base_features, ts_ns)[None, :]
        score = float(
            self.model.inplace_predict(
                features, iteration_range=(0, self.best_iteration + 1)
            )[0]
        )
        if score < self.threshold:
            return None
        self.consumed_episode = episode_id
        execution_price = ask if direction > 0 else bid
        return EntryDecision(
            direction=direction,
            execution_price=execution_price,
            score=score,
            episode_id=episode_id,
            entry_ts_ns=ts_ns,
            exit_due_ts_ns=ts_ns + self.exit_seconds * 1_000_000_000,
        )

    @staticmethod
    def exit_price(direction: int, bid: float, ask: float) -> float:
        if not (np.isfinite(bid) and np.isfinite(ask) and 0 < bid < ask):
            raise ValueError("Invalid BBO")
        if direction == 1:
            return bid
        if direction == -1:
            return ask
        raise ValueError("direction must be -1 or 1")
