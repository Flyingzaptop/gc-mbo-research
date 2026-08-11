from __future__ import annotations

import torch
from torch import nn


class CausalConvBlock(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.trim = 2 * dilation
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=3,
            dilation=dilation,
            padding=self.trim,
        )
        self.norm = nn.LayerNorm(channels)
        self.dropout = nn.Dropout(0.1)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        convolved = self.conv(values)[:, :, : -self.trim]
        transformed = self.norm(convolved.transpose(1, 2)).transpose(1, 2)
        return values + self.dropout(nn.functional.gelu(transformed))


class ContextTCN(nn.Module):
    """Dilated causal-convolution regressor over the 120-second context."""

    def __init__(self, state_dim: int = 49, static_dim: int = 54) -> None:
        super().__init__()
        self.state_norm = nn.LayerNorm(state_dim)
        self.static_norm = nn.LayerNorm(static_dim)
        self.input_projection = nn.Conv1d(state_dim, 64, kernel_size=1)
        self.blocks = nn.Sequential(
            *(CausalConvBlock(64, dilation) for dilation in (1, 2, 4, 8, 16, 32))
        )
        self.head = nn.Sequential(
            nn.Linear(64 + static_dim, 128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.LayerNorm(128),
            nn.Linear(128, 1),
        )

    def encode_sequence(self, sequence: torch.Tensor) -> torch.Tensor:
        values = self.state_norm(sequence).transpose(1, 2)
        return self.blocks(self.input_projection(values))

    def forward(self, sequence: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        encoded = self.encode_sequence(sequence)[:, :, -1]
        fused = torch.cat([encoded, self.static_norm(static)], dim=1)
        return self.head(fused).squeeze(1)
