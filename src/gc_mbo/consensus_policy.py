from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CausalConsensusGate:
    """Intersect each model's first threshold crossing within an episode."""

    thresholds: tuple[float, ...]
    consumed_episode: list[int | None] = field(init=False)

    def __post_init__(self) -> None:
        self.consumed_episode = [None] * len(self.thresholds)

    def observe(self, episode_id: int, scores: tuple[float, ...]) -> bool:
        if len(scores) != len(self.thresholds):
            raise ValueError("score/threshold count mismatch")
        selected_now: list[bool] = []
        for index, (score, threshold) in enumerate(zip(scores, self.thresholds)):
            if self.consumed_episode[index] == episode_id:
                selected_now.append(False)
            elif score >= threshold:
                self.consumed_episode[index] = episode_id
                selected_now.append(True)
            else:
                selected_now.append(False)
        return all(selected_now)


@dataclass
class CausalLstmVoteGate:
    """Require XGBoost plus N LSTM models to first-cross on the same row."""

    xgb_threshold: float
    lstm_thresholds: tuple[float, ...]
    minimum_lstm_votes: int
    consumed_episode: list[int | None] = field(init=False)

    def __post_init__(self) -> None:
        if not 1 <= self.minimum_lstm_votes <= len(self.lstm_thresholds):
            raise ValueError("minimum_lstm_votes is outside the LSTM ensemble")
        self.consumed_episode = [None] * (1 + len(self.lstm_thresholds))

    def observe(self, episode_id: int, scores: tuple[float, ...]) -> bool:
        thresholds = (self.xgb_threshold, *self.lstm_thresholds)
        if len(scores) != len(thresholds):
            raise ValueError("score/threshold count mismatch")
        selected_now: list[bool] = []
        for index, (score, threshold) in enumerate(zip(scores, thresholds)):
            if self.consumed_episode[index] == episode_id:
                selected_now.append(False)
            elif score >= threshold:
                self.consumed_episode[index] = episode_id
                selected_now.append(True)
            else:
                selected_now.append(False)
        return selected_now[0] and sum(selected_now[1:]) >= self.minimum_lstm_votes
