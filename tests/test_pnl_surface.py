import numpy as np
import torch

from gc_mbo.binary import CADENCE_DTYPE
from gc_mbo.pnl_surface import (
    PnLSurfaceTransformer,
    SurfaceConfig,
    pnl_surfaces,
    valid_surface_indices,
)


def rows_with_prices(bid: list[float]) -> np.ndarray:
    rows = np.zeros(len(bid), dtype=CADENCE_DTYPE)
    rows["ts"] = np.arange(len(bid), dtype=np.uint64) * 1_000_000_000
    rows["symbol"] = 1
    rows["bid_px"] = (np.asarray(bid) * 1_000_000_000).astype(np.int64)
    rows["ask_px"] = rows["bid_px"] + 1_000_000_000
    rows["book_valid"] = 1
    return rows


def test_forward_and_backward_surfaces_match_bbo_equations_without_smoothing():
    rows = rows_with_prices([99, 100, 102, 101, 103])
    backward, forward = pnl_surfaces(
        rows,
        np.array([2]),
        horizon_seconds=2,
        commission_rate_usd_per_million=0,
    )
    np.testing.assert_allclose(forward[0, :, 0], [-2, 0])
    np.testing.assert_allclose(forward[0, :, 1], [0, -2])
    np.testing.assert_allclose(backward[0, :, 0], [1, 2])
    np.testing.assert_allclose(backward[0, :, 1], [-3, -4])


def test_valid_surface_indices_reject_time_gap():
    rows = rows_with_prices([100] * 12)
    config = SurfaceConfig(
        horizon_seconds=2,
        context_seconds=3,
        sample_every_seconds=1,
    )
    np.testing.assert_array_equal(valid_surface_indices(rows, config), np.arange(2, 10))
    rows["ts"][5:] += 1_000_000_000
    assert 5 not in valid_surface_indices(rows, config)


def test_surface_transformer_output_shape_and_gradient():
    model = PnLSurfaceTransformer(
        state_dim=54,
        context_seconds=8,
        horizon_seconds=6,
        model_dim=24,
        heads=4,
        layers=1,
        feedforward_dim=48,
    )
    state = torch.randn(3, 8, 54)
    backward = torch.randn(3, 6, 2)
    output = model(state, backward)
    assert output.shape == (3, 6, 2)
    output.abs().mean().backward()
    assert model.output.weight.grad is not None
