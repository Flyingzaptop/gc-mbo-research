from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn


class ContextLSTM(nn.Module):
    """Regress XAUUSD 120-second PnL from causal book context and event state."""

    def __init__(self, state_dim: int = 49, static_dim: int = 54) -> None:
        super().__init__()
        self.state_norm = nn.LayerNorm(state_dim)
        self.static_norm = nn.LayerNorm(static_dim)
        self.lstm = nn.LSTM(
            state_dim, 64, 2, batch_first=True, dropout=0.1
        )
        self.head = nn.Sequential(
            nn.Linear(64 + static_dim, 128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.LayerNorm(128),
            nn.Linear(128, 1),
        )

    def forward(self, sequence: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.lstm(self.state_norm(sequence))
        fused = torch.cat([hidden[-1], self.static_norm(static)], dim=1)
        return self.head(fused).squeeze(1)


class ContextLSTMEnsemble:
    """Load and score independently initialized ContextLSTM checkpoints."""

    def __init__(
        self,
        model_paths: Sequence[Path | str],
        thresholds: Sequence[float],
        device: str | torch.device | None = None,
    ) -> None:
        if len(model_paths) == 0 or len(model_paths) != len(thresholds):
            raise ValueError("model_paths and thresholds must have equal non-zero length")
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.thresholds = tuple(float(value) for value in thresholds)
        self.models: list[ContextLSTM] = []
        for path in model_paths:
            model = ContextLSTM().to(self.device)
            state = torch.load(path, map_location=self.device, weights_only=True)
            model.load_state_dict(state)
            model.eval()
            self.models.append(model)

    def scores(
        self,
        sequence: np.ndarray | torch.Tensor,
        static: np.ndarray | torch.Tensor,
    ) -> tuple[float, ...]:
        sequence_tensor = torch.as_tensor(
            sequence, dtype=torch.float32, device=self.device
        )
        static_tensor = torch.as_tensor(
            static, dtype=torch.float32, device=self.device
        )
        if sequence_tensor.shape != (120, 49):
            raise ValueError("sequence must have shape (120, 49)")
        if static_tensor.shape != (54,):
            raise ValueError("static must have shape (54,)")
        with torch.inference_mode():
            return tuple(
                float(model(sequence_tensor[None, :], static_tensor[None, :]).item())
                for model in self.models
            )

    def qualifies(self, scores: Sequence[float]) -> tuple[bool, ...]:
        if len(scores) != len(self.thresholds):
            raise ValueError("score/threshold count mismatch")
        return tuple(
            float(score) >= threshold
            for score, threshold in zip(scores, self.thresholds)
        )
