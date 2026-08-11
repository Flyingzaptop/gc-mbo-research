from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from .ctrader_costs import usd_per_million_round_trip_commission
from .dataset import NS_SECOND, PRICE_SCALE, TICK_NANO, cadence_features
from .vwap_entry import (
    ALL_TRADE_VWAP,
    _rolling_sum,
    _segments,
    _vwap_trade_totals,
)


@dataclass(frozen=True)
class SurfaceConfig:
    horizon_seconds: int = 120
    context_seconds: int = 120
    sample_every_seconds: int = 5
    maximum_samples: int | None = None
    quantity_units: float = 1.0
    commission_rate_usd_per_million: float = 25.0


def surface_cadence_features(rows: np.ndarray) -> np.ndarray:
    """Base causal features plus versioned all-trade VWAP features."""
    base = cadence_features(rows)
    ts = rows["ts"].astype(np.int64)
    segment_start, _ = _segments(ts, rows["symbol"])
    known_volume = (
        rows["trade_buy"].astype(np.float64)
        + rows["trade_sell"].astype(np.float64)
    )
    total_volume, total_notional = _vwap_trade_totals(
        rows, segment_start, ALL_TRADE_VWAP
    )
    bid = rows["bid_px"].astype(np.float64)
    ask = rows["ask_px"].astype(np.float64)
    mid = (bid + ask) * 0.5
    packet_vwap = np.divide(
        total_notional,
        total_volume,
        out=mid.copy(),
        where=total_volume > 0,
    )
    extra: list[np.ndarray] = [
        np.log1p(total_volume),
        np.divide(
            total_volume - known_volume,
            np.maximum(total_volume, 1.0),
        ),
        np.clip((packet_vwap - mid) / TICK_NANO, -100, 100),
    ]
    for window in (60, 300):
        volume = _rolling_sum(total_volume, window, segment_start)
        notional = _rolling_sum(total_notional, window, segment_start)
        vwap = np.divide(notional, volume, out=mid.copy(), where=volume > 0)
        extra.append(np.clip((vwap - mid) / TICK_NANO, -100, 100))
    return np.nan_to_num(
        np.column_stack([base, *extra]).astype(np.float32),
        copy=False,
    )


def valid_surface_indices(rows: np.ndarray, config: SurfaceConfig) -> np.ndarray:
    context = config.context_seconds
    horizon = config.horizon_seconds
    left = max(context - 1, horizon)
    if len(rows) <= left + horizon:
        return np.empty(0, dtype=np.int64)
    index = np.arange(
        left,
        len(rows) - horizon,
        config.sample_every_seconds,
        dtype=np.int64,
    )
    context_start = index - context + 1
    past = index - horizon
    future = index + horizon
    valid = (
        (rows["ts"][index] - rows["ts"][context_start]
         == (context - 1) * NS_SECOND)
        & (rows["ts"][index] - rows["ts"][past] == horizon * NS_SECOND)
        & (rows["ts"][future] - rows["ts"][index] == horizon * NS_SECOND)
        & (rows["symbol"][index] == rows["symbol"][context_start])
        & (rows["symbol"][index] == rows["symbol"][past])
        & (rows["symbol"][index] == rows["symbol"][future])
        & (rows["book_valid"][index] == 1)
        & (rows["bid_px"][index] > 0)
        & (rows["ask_px"][index] > rows["bid_px"][index])
    )
    index = index[valid]
    if config.maximum_samples and len(index) > config.maximum_samples:
        selected = np.linspace(
            0, len(index) - 1, config.maximum_samples, dtype=np.int64
        )
        index = index[selected]
    return index


def pnl_surfaces(
    rows: np.ndarray,
    indices: np.ndarray,
    *,
    horizon_seconds: int,
    quantity_units: float = 1.0,
    commission_rate_usd_per_million: float = 25.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact unsmoothed backward and forward BBO PnL surfaces."""
    indices = np.asarray(indices, dtype=np.int64)
    offsets = np.arange(1, horizon_seconds + 1, dtype=np.int64)
    past = indices[:, None] - offsets[None, :]
    future = indices[:, None] + offsets[None, :]
    bid = rows["bid_px"].astype(np.float64) / PRICE_SCALE
    ask = rows["ask_px"].astype(np.float64) / PRICE_SCALE
    now_bid = bid[indices, None]
    now_ask = ask[indices, None]

    forward_long_commission = usd_per_million_round_trip_commission(
        now_ask,
        bid[future],
        quantity_units=quantity_units,
        rate_usd_per_million=commission_rate_usd_per_million,
    )
    forward_short_commission = usd_per_million_round_trip_commission(
        now_bid,
        ask[future],
        quantity_units=quantity_units,
        rate_usd_per_million=commission_rate_usd_per_million,
    )
    backward_long_commission = usd_per_million_round_trip_commission(
        ask[past],
        now_bid,
        quantity_units=quantity_units,
        rate_usd_per_million=commission_rate_usd_per_million,
    )
    backward_short_commission = usd_per_million_round_trip_commission(
        bid[past],
        now_ask,
        quantity_units=quantity_units,
        rate_usd_per_million=commission_rate_usd_per_million,
    )
    forward = np.stack(
        [
            (bid[future] - now_ask) * quantity_units - forward_long_commission,
            (now_bid - ask[future]) * quantity_units - forward_short_commission,
        ],
        axis=-1,
    )
    backward = np.stack(
        [
            (now_bid - ask[past]) * quantity_units - backward_long_commission,
            (bid[past] - now_ask) * quantity_units - backward_short_commission,
        ],
        axis=-1,
    )
    return backward.astype(np.float32), forward.astype(np.float32)


class SurfaceMonthDataset(Dataset):
    def __init__(
        self,
        rows: np.ndarray,
        config: SurfaceConfig,
        state_features: np.ndarray | None = None,
    ) -> None:
        self.rows = rows
        self.config = config
        self.indices = valid_surface_indices(rows, config)
        self.state_features = (
            surface_cadence_features(rows)
            if state_features is None
            else np.asarray(state_features, dtype=np.float32)
        )
        self.backward, self.forward = pnl_surfaces(
            rows,
            self.indices,
            horizon_seconds=config.horizon_seconds,
            quantity_units=config.quantity_units,
            commission_rate_usd_per_million=config.commission_rate_usd_per_million,
        )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        index = int(self.indices[item])
        context = self.config.context_seconds
        state = self.state_features[index - context + 1 : index + 1]
        return (
            torch.from_numpy(state),
            torch.from_numpy(self.backward[item]),
            torch.from_numpy(self.forward[item]),
            torch.tensor(int(self.rows["ts"][index]), dtype=torch.int64),
        )


class PnLSurfaceTransformer(nn.Module):
    """Encode causal state/history and reproduce full future PnL curve."""

    def __init__(
        self,
        *,
        state_dim: int = 54,
        context_seconds: int = 120,
        horizon_seconds: int = 120,
        model_dim: int = 96,
        heads: int = 6,
        layers: int = 3,
        feedforward_dim: int = 288,
        dropout: float = 0.1,
        pnl_scale_usd: float = 5.0,
    ) -> None:
        super().__init__()
        if model_dim % heads:
            raise ValueError("model_dim must be divisible by heads")
        self.context_seconds = context_seconds
        self.horizon_seconds = horizon_seconds
        self.pnl_scale_usd = float(pnl_scale_usd)
        self.state_norm = nn.LayerNorm(state_dim)
        self.state_projection = nn.Linear(state_dim, model_dim)
        self.backward_projection = nn.Linear(2, model_dim)
        self.state_position = nn.Parameter(
            torch.zeros(1, context_seconds, model_dim)
        )
        self.horizon_position = nn.Parameter(
            torch.zeros(1, horizon_seconds, model_dim)
        )
        self.token_type = nn.Parameter(torch.zeros(1, 2, model_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.output_norm = nn.LayerNorm(model_dim)
        self.output = nn.Linear(model_dim, 2)
        nn.init.trunc_normal_(self.state_position, std=0.02)
        nn.init.trunc_normal_(self.horizon_position, std=0.02)
        nn.init.trunc_normal_(self.token_type, std=0.02)

    def forward(
        self,
        state_sequence: torch.Tensor,
        backward_surface: torch.Tensor,
    ) -> torch.Tensor:
        if state_sequence.shape[1:] != (
            self.context_seconds,
            self.state_projection.in_features,
        ):
            raise ValueError("unexpected state_sequence shape")
        if backward_surface.shape[1:] != (self.horizon_seconds, 2):
            raise ValueError("unexpected backward_surface shape")
        state = (
            self.state_projection(self.state_norm(state_sequence))
            + self.state_position
            + self.token_type[:, 0:1]
        )
        backward = (
            self.backward_projection(backward_surface / self.pnl_scale_usd)
            + self.horizon_position
            + self.token_type[:, 1:2]
        )
        encoded = self.encoder(torch.cat([state, backward], dim=1))
        horizon_tokens = encoded[:, self.context_seconds :]
        return self.output(self.output_norm(horizon_tokens)) * self.pnl_scale_usd
