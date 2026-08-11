from __future__ import annotations

import torch

from gc_mbo.context_tcn import ContextTCN


def test_context_tcn_output_shape_and_finite() -> None:
    model = ContextTCN()
    output = model(torch.zeros(3, 120, 49), torch.zeros(3, 54))
    assert output.shape == (3,)
    assert torch.isfinite(output).all()


def test_context_tcn_hidden_state_is_prefix_causal() -> None:
    torch.manual_seed(7)
    model = ContextTCN().eval()
    sequence = torch.randn(1, 120, 49)
    prefix = model.encode_sequence(sequence[:, :80])[:, :, -1]
    full = model.encode_sequence(sequence)[:, :, 79]
    torch.testing.assert_close(prefix, full, rtol=0.0, atol=1e-6)
