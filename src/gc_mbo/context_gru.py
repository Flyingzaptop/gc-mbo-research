from __future__ import annotations

import torch
from torch import nn


class ContextGRU(nn.Module):
    """Architecture-diverse causal sequence regressor for the same 120s context."""

    def __init__(self, state_dim: int = 49, static_dim: int = 54) -> None:
        super().__init__()
        self.state_norm = nn.LayerNorm(state_dim)
        self.static_norm = nn.LayerNorm(static_dim)
        self.gru = nn.GRU(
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
        _, hidden = self.gru(self.state_norm(sequence))
        fused = torch.cat([hidden[-1], self.static_norm(static)], dim=1)
        return self.head(fused).squeeze(1)
