from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import xgboost as xgb

from .consensus_policy import CausalLstmVoteGate
from .context_lstm import ContextLSTMEnsemble
from .minute_policy import EntryDecision, MinuteBoundaryPolicy
from .vwap_entry import ALL_TRADE_VWAP, SIDE_RESOLVED_VWAP


class StrictConsensusPolicy:
    """Causal long-only demo policy: XGBoost plus an LSTM seed vote."""

    default_xgb_threshold = -0.07151313793438445
    default_minimum_retrace_ticks = 1.0
    default_last_allowed_utc_hour = 15

    def __init__(
        self,
        *,
        xgb_model_path: Path | str,
        lstm_model_paths: Sequence[Path | str],
        lstm_thresholds: Sequence[float],
        xgb_best_iteration: int = 14,
        xgb_threshold: float = default_xgb_threshold,
        minimum_retrace_ticks: float = default_minimum_retrace_ticks,
        last_allowed_utc_hour: int = default_last_allowed_utc_hour,
        exit_seconds: int = 60,
        minimum_lstm_votes: int = 3,
        minimum_armed_wait_seconds: float = 0.0,
        feature_semantics: str = SIDE_RESOLVED_VWAP,
        device: str | torch.device | None = None,
    ) -> None:
        if exit_seconds <= 0:
            raise ValueError("exit_seconds must be positive")
        self.xgb = xgb.Booster()
        self.xgb.load_model(xgb_model_path)
        self.xgb_best_iteration = int(xgb_best_iteration)
        if not math.isfinite(xgb_threshold):
            raise ValueError("xgb_threshold must be finite")
        self.xgb_threshold = float(xgb_threshold)
        if minimum_retrace_ticks < 0:
            raise ValueError("minimum_retrace_ticks cannot be negative")
        if not 0 <= last_allowed_utc_hour <= 23:
            raise ValueError("last_allowed_utc_hour must be in [0, 23]")
        self.minimum_retrace_ticks = float(minimum_retrace_ticks)
        self.last_allowed_utc_hour = int(last_allowed_utc_hour)
        self.lstm = ContextLSTMEnsemble(lstm_model_paths, lstm_thresholds, device=device)
        self.gate = CausalLstmVoteGate(
            self.xgb_threshold,
            tuple(float(value) for value in lstm_thresholds),
            minimum_lstm_votes,
        )
        self.minimum_lstm_votes = int(minimum_lstm_votes)
        self.minimum_armed_wait_seconds = float(minimum_armed_wait_seconds)
        if feature_semantics not in {SIDE_RESOLVED_VWAP, ALL_TRADE_VWAP}:
            raise ValueError(f"unknown feature_semantics: {feature_semantics}")
        self.feature_semantics = feature_semantics
        self.exit_seconds = int(exit_seconds)

    @classmethod
    def from_config(
        cls,
        config_path: Path | str,
        *,
        device: str | torch.device | None = None,
    ) -> "StrictConsensusPolicy":
        path = Path(config_path).resolve()
        config = json.loads(path.read_text(encoding="utf-8"))
        project_root = path.parent.parent
        lstm = config["context_lstm"]
        return cls(
            xgb_model_path=project_root / config["xgboost"]["model_path"],
            lstm_model_paths=[project_root / item["model_path"] for item in lstm],
            lstm_thresholds=[item["threshold"] for item in lstm],
            xgb_best_iteration=config["xgboost"]["best_iteration"],
            xgb_threshold=config["xgboost"].get(
                "threshold", cls.default_xgb_threshold
            ),
            minimum_retrace_ticks=config.get(
                "minimum_retrace_ticks", cls.default_minimum_retrace_ticks
            ),
            last_allowed_utc_hour=config.get(
                "last_allowed_utc_hour", cls.default_last_allowed_utc_hour
            ),
            exit_seconds=config["exit_seconds"],
            minimum_lstm_votes=config.get("minimum_lstm_votes", 3),
            minimum_armed_wait_seconds=config.get("minimum_armed_wait_seconds", 0.0),
            feature_semantics=config.get("feature_semantics", SIDE_RESOLVED_VWAP),
            device=device,
        )

    def try_entry(
        self,
        *,
        ts_ns: int,
        episode_id: int,
        direction: int,
        retrace_ticks: float,
        armed_wait_seconds: float,
        base_features: np.ndarray,
        cadence_sequence: np.ndarray,
        bid: float,
        ask: float,
        position_is_open: bool,
    ) -> EntryDecision | None:
        second = (ts_ns // 1_000_000_000) % 60
        hour = (ts_ns // 3_600_000_000_000) % 24
        if (
            second != 0
            or hour > self.last_allowed_utc_hour
            or retrace_ticks < self.minimum_retrace_ticks
            or direction != 1
            or not (
                math.isfinite(bid)
                and math.isfinite(ask)
                and 0 < bid < ask
            )
            or not np.isfinite(np.asarray(base_features)).all()
            or not np.isfinite(np.asarray(cadence_sequence)).all()
        ):
            return None
        static = MinuteBoundaryPolicy.augment_features(base_features, ts_ns)
        xgb_score = float(
            self.xgb.inplace_predict(
                static[None, :],
                iteration_range=(0, self.xgb_best_iteration + 1),
            )[0]
        )
        lstm_scores = self.lstm.scores(cadence_sequence, static)
        all_scores = (xgb_score, *lstm_scores)
        if not all(math.isfinite(score) for score in all_scores):
            return None
        agreed = self.gate.observe(episode_id, all_scores)
        if (
            position_is_open
            or not agreed
            or armed_wait_seconds < self.minimum_armed_wait_seconds
        ):
            return None
        return EntryDecision(
            direction=1,
            execution_price=ask,
            score=xgb_score,
            episode_id=episode_id,
            entry_ts_ns=ts_ns,
            exit_due_ts_ns=ts_ns + self.exit_seconds * 1_000_000_000,
        )

    @staticmethod
    def exit_price(bid: float, ask: float) -> float:
        return MinuteBoundaryPolicy.exit_price(1, bid, ask)
