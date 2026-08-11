from __future__ import annotations

import torch

from gc_mbo.context_gru import ContextGRU


def test_context_gru_batch_output_shape() -> None:
    model = ContextGRU()
    output = model(torch.zeros(3, 120, 49), torch.zeros(3, 54))
    assert output.shape == (3,)
    assert torch.isfinite(output).all()
