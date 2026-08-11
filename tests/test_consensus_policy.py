from __future__ import annotations

import pytest

from gc_mbo.consensus_policy import CausalConsensusGate, CausalLstmVoteGate


def test_consensus_requires_same_first_crossing() -> None:
    gate = CausalConsensusGate((0.5, 0.5))
    assert not gate.observe(1, (0.6, 0.4))
    assert not gate.observe(1, (0.6, 0.7))
    assert gate.observe(2, (0.6, 0.7))


def test_consensus_rejects_duplicate_episode() -> None:
    gate = CausalConsensusGate((0.0, 0.0))
    assert gate.observe(7, (1.0, 1.0))
    assert not gate.observe(7, (1.0, 1.0))


def test_lstm_vote_gate_accepts_two_of_three_with_mandatory_xgb() -> None:
    gate = CausalLstmVoteGate(-0.1, (0.1, 0.1, 0.1), minimum_lstm_votes=2)
    assert gate.observe(4, (0.0, 0.2, 0.0, 0.2))


def test_lstm_vote_gate_requires_xgb_first_crossing_on_same_row() -> None:
    gate = CausalLstmVoteGate(-0.1, (0.1, 0.1, 0.1), minimum_lstm_votes=2)
    assert not gate.observe(5, (-0.2, 0.2, 0.2, 0.0))
    assert not gate.observe(5, (0.0, 0.2, 0.2, 0.2))


def test_lstm_vote_gate_validates_vote_count() -> None:
    with pytest.raises(ValueError, match="outside"):
        CausalLstmVoteGate(-0.1, (0.1, 0.1, 0.1), minimum_lstm_votes=4)
