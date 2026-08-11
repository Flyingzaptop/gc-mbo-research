from __future__ import annotations

import numpy as np
import pytest
import torch

from gc_mbo.context_lstm import ContextLSTM, ContextLSTMEnsemble


def test_context_lstm_output_shape() -> None:
    model = ContextLSTM(state_dim=49, static_dim=54)
    sequence = torch.zeros((3, 120, 49))
    static = torch.zeros((3, 54))
    assert model(sequence, static).shape == (3,)


def test_context_lstm_ensemble_scores_saved_models(tmp_path) -> None:
    paths = []
    for seed in (1, 2, 3):
        torch.manual_seed(seed)
        path = tmp_path / f"model-{seed}.pt"
        torch.save(ContextLSTM().state_dict(), path)
        paths.append(path)
    ensemble = ContextLSTMEnsemble(paths, thresholds=(0.0, 0.0, 0.0), device="cpu")
    scores = ensemble.scores(
        np.zeros((120, 49), dtype=np.float32), np.zeros(54, dtype=np.float32)
    )
    assert len(scores) == 3
    assert np.isfinite(scores).all()
    assert ensemble.qualifies(scores) == tuple(score >= 0.0 for score in scores)


def test_context_lstm_ensemble_rejects_wrong_shape(tmp_path) -> None:
    path = tmp_path / "model.pt"
    torch.save(ContextLSTM().state_dict(), path)
    ensemble = ContextLSTMEnsemble([path], thresholds=[0.0], device="cpu")
    with pytest.raises(ValueError, match="120, 49"):
        ensemble.scores(
            np.zeros((119, 49), dtype=np.float32), np.zeros(54, dtype=np.float32)
        )
