from __future__ import annotations

import numpy as np
import torch

from gc_mbo.binary import CADENCE_DTYPE
from gc_mbo.dataset import PRICE_SCALE
from gc_mbo.mbo_lines import TICK_SIZE
from gc_mbo.usd_poc import (
    PHASE_D,
    PHASE_S,
    PHASE_U,
    label_episodes,
    mechanical_vwap_projections,
    month_from_path,
)
from gc_mbo.usd_tcn import DualContextTCN


def controlled_rows(gap_ticks: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    count = len(gap_ticks)
    rows = np.zeros(count, dtype=CADENCE_DTYPE)
    rows["ts"] = np.arange(count, dtype=np.uint64) * 1_000_000_000
    rows["symbol"] = 1
    rows["book_valid"] = 1
    vwap = np.full(count, 100.0, dtype=np.float64)
    mid = vwap + gap_ticks * TICK_SIZE
    rows["bid_px"] = ((mid - 0.05) * PRICE_SCALE).astype(np.int64)
    rows["ask_px"] = ((mid + 0.05) * PRICE_SCALE).astype(np.int64)
    return rows, mid, vwap


def test_month_parser_returns_yyyymm() -> None:
    assert month_from_path("glbx-mdp3-20251001-20251031.mbo.dbn.zst.cadence.bin.zst") == 202510


def test_episode_labels_last_peak_confirmation_and_mid_twap_d_trigger() -> None:
    gaps = np.array(
        [
            -2.0,
            -1.0,
            -0.5,
            1.0,
            1.2,
            2.0,
            3.0,
            3.0,
            2.8,
            2.0,
            0.5,
            -1.0,
            -1.2,
            -2.0,
            -1.5,
            -0.8,
            -0.5,
            -0.2,
            -0.1,
            1.0,
            1.2,
        ]
    )
    rows, mid, vwap = controlled_rows(gaps)
    zero = np.zeros(len(rows), dtype=np.float64)
    episodes, labels, _, _, _ = label_episodes(
        rows,
        mid,
        vwap,
        zero,
        zero,
        np.ones(len(rows), dtype=bool),
        month=202601,
        pre_context_seconds=2,
    )
    assert len(episodes) >= 1
    assert episodes.raw_start[0] == 3
    assert episodes.confirm[0] == 4
    # There are two equal global maxima; the teacher uses the last one.
    assert episodes.peak[0] == 7
    assert np.all(labels[3:7] == PHASE_U)
    assert np.all(labels[7 : episodes.d_start[0]] == PHASE_S)
    assert np.all(labels[episodes.d_start[0] : 11] == PHASE_D)


def test_unconfirmed_crossing_is_discarded() -> None:
    gaps = np.array([-2.0, -1.0, 1.1, 0.2, -1.2, -1.3, 1.2, 1.3])
    rows, mid, vwap = controlled_rows(gaps)
    zero = np.zeros(len(rows), dtype=np.float64)
    episodes, *_ = label_episodes(
        rows,
        mid,
        vwap,
        zero,
        zero,
        np.ones(len(rows), dtype=bool),
        pre_context_seconds=1,
    )
    # The brief positive chatter at row 2 never persists for two seconds.
    assert not np.any(episodes.raw_start == 2)


def test_episode_never_spans_invalid_book_gap() -> None:
    gaps = np.array([-2.0, -1.0, 1.1, 1.2, 2.0, 1.0, -1.1, -1.2, 1.1, 1.2])
    rows, mid, vwap = controlled_rows(gaps)
    valid = np.ones(len(rows), dtype=bool)
    valid[5] = False
    vwap[5] = np.nan
    zero = np.zeros(len(rows), dtype=np.float64)
    episodes, *_ = label_episodes(
        rows,
        mid,
        vwap,
        zero,
        zero,
        valid,
        pre_context_seconds=1,
    )
    assert not any(start < 5 < end for start, end in zip(episodes.raw_start, episodes.end))


def test_mechanical_vwap_projections_are_prefix_causal() -> None:
    rng = np.random.default_rng(17)
    count = 500
    mid = 100.0 + np.cumsum(rng.normal(0, 0.02, count))
    volume = rng.integers(0, 10, count).astype(np.float64)
    notional = volume * mid * PRICE_SCALE
    segment_start = np.zeros(count, dtype=np.int64)
    rolling_volume = np.convolve(volume, np.ones(300), mode="full")[:count]
    rolling_notional = np.convolve(notional, np.ones(300), mode="full")[:count]
    current = np.divide(
        rolling_notional,
        rolling_volume,
        out=mid.copy() * PRICE_SCALE,
        where=rolling_volume > 0,
    ) / PRICE_SCALE
    expected = mechanical_vwap_projections(
        mid, current, volume, notional, segment_start
    )
    cutoff = 380
    changed_mid = mid.copy()
    changed_volume = volume.copy()
    changed_notional = notional.copy()
    changed_mid[cutoff + 1 :] += 1000
    changed_volume[cutoff + 1 :] = 10000
    changed_notional[cutoff + 1 :] = changed_volume[cutoff + 1 :] * changed_mid[cutoff + 1 :] * PRICE_SCALE
    actual = mechanical_vwap_projections(
        changed_mid,
        current,
        changed_volume,
        changed_notional,
        segment_start,
    )
    for name in expected:
        np.testing.assert_array_equal(expected[name][: cutoff + 1], actual[name][: cutoff + 1])


def test_dual_tcn_output_and_encoder_causality() -> None:
    torch.manual_seed(5)
    model = DualContextTCN(12).eval()
    pre = torch.randn(2, 300, 12)
    episode = torch.randn(2, 300, 12)
    output = model(pre, episode)
    assert output.shape == (2, 3)
    assert torch.isfinite(output).all()
    prefix = model.episode_encoder.encode_sequence(episode[:, :200])[:, :, -1]
    full = model.episode_encoder.encode_sequence(episode)[:, :, 199]
    torch.testing.assert_close(prefix, full, rtol=0.0, atol=1e-6)


def test_full_episode_encoder_matches_300_second_sliding_window() -> None:
    torch.manual_seed(6)
    model = DualContextTCN(12).eval()
    sequence = torch.randn(1, 700, 12)
    full = model.episode_encoder.encode_sequence(sequence)
    for index in (299, 420, 699):
        window = model.episode_encoder.encode_sequence(sequence[:, index - 299 : index + 1])
        torch.testing.assert_close(window[:, :, -1], full[:, :, index], rtol=0.0, atol=1e-5)


def test_explicit_zero_prefix_matches_early_live_sliding_window() -> None:
    torch.manual_seed(9)
    model = DualContextTCN(12).eval()
    episode = torch.randn(1, 50, 12)
    padded = torch.cat([torch.zeros(1, 299, 12), episode], dim=1)
    encoded = model.episode_encoder.encode_sequence(padded)
    for relative in (0, 1, 25, 49):
        window = padded[:, relative : relative + 300]
        expected = model.episode_encoder.encode_sequence(window)[:, :, -1]
        actual = encoded[:, :, 299 + relative]
        torch.testing.assert_close(expected, actual, rtol=0.0, atol=1e-5)
