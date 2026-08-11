from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class EventStateLSTM(nn.Module):
    def __init__(
        self,
        event_dim: int,
        state_dim: int,
        horizons: int = 4,
        hidden: int = 64,
        layers: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.event_norm = nn.LayerNorm(event_dim)
        self.state_norm = nn.LayerNorm(state_dim)
        self.event_lstm = nn.LSTM(
            event_dim, hidden, layers, batch_first=True, dropout=0.0
        )
        self.state_lstm = nn.LSTM(
            state_dim, hidden, layers, batch_first=True, dropout=0.0
        )
        self.fusion = nn.Sequential(
            nn.Linear(hidden * 2, hidden * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden * 2),
        )
        self.heads = nn.ModuleList([nn.Linear(hidden * 2, 3) for _ in range(horizons)])

    def forward(self, events: torch.Tensor, lengths: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        events = self.event_norm(events)
        packed = pack_padded_sequence(events, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (event_h, _) = self.event_lstm(packed)
        _, (state_h, _) = self.state_lstm(self.state_norm(states))
        fused = self.fusion(torch.cat([event_h[-1], state_h[-1]], dim=-1))
        return torch.stack([head(fused) for head in self.heads], dim=1)
