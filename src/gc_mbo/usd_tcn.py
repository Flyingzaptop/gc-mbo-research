from __future__ import annotations

import torch
from torch import nn


class CausalConvBlock(nn.Module):
    """Residual causal convolution with no access to future sequence values."""

    def __init__(
        self,
        channels: int,
        *,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.trim = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=self.trim,
        )
        self.norm = nn.LayerNorm(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        convolved = self.conv(values)
        if self.trim:
            convolved = convolved[:, :, : -self.trim]
        transformed = self.norm(convolved.transpose(1, 2)).transpose(1, 2)
        return values + self.dropout(nn.functional.gelu(transformed))


class CausalTCNEncoder(nn.Module):
    def __init__(
        self,
        state_dim: int,
        *,
        channels: int = 64,
        kernel_size: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.state_norm = nn.LayerNorm(state_dim)
        self.input_projection = nn.Conv1d(state_dim, channels, kernel_size=1)
        # Receptive field = 255 seconds for kernel=3. Keeping it below the
        # 300-second tape makes a single full-episode causal pass exactly
        # equivalent to repeated 300-second sliding-window inference.
        self.blocks = nn.Sequential(
            *(
                CausalConvBlock(
                    channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout,
                )
                for dilation in (1, 2, 4, 8, 16, 32, 64)
            )
        )

    def encode_sequence(self, sequence: torch.Tensor) -> torch.Tensor:
        values = self.state_norm(sequence).transpose(1, 2)
        return self.blocks(self.input_projection(values))

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        return self.encode_sequence(sequence)[:, :, -1]


class DualContextTCN(nn.Module):
    """Classify the current U/S/D phase from pre-cross and live-episode tapes."""

    def __init__(
        self,
        state_dim: int,
        *,
        channels: int = 64,
        kernel_size: int = 3,
        dropout: float = 0.1,
        fusion_hidden: int = 128,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.pre_encoder = CausalTCNEncoder(
            state_dim,
            channels=channels,
            kernel_size=kernel_size,
            dropout=dropout,
        )
        self.episode_encoder = CausalTCNEncoder(
            state_dim,
            channels=channels,
            kernel_size=kernel_size,
            dropout=dropout,
        )
        self.head = nn.Sequential(
            nn.Linear(channels * 2, fusion_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(fusion_hidden),
            nn.Linear(fusion_hidden, 3),
        )

    def forward(
        self,
        pre_cross: torch.Tensor,
        episode: torch.Tensor,
    ) -> torch.Tensor:
        encoded = torch.cat(
            [self.pre_encoder(pre_cross), self.episode_encoder(episode)], dim=1
        )
        return self.head(encoded)
