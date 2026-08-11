import numpy as np

from gc_mbo.competing_risks import causal_ewma, competing_labels, cumulative_incidence, empirical_survival_at, next_fixed_barriers


def test_next_fixed_barriers_and_labels():
    price = np.asarray([100, 101, 102, 105, 103, 99, 104], dtype=np.int64)
    inward, outward = next_fixed_barriers(price, barrier_half_ticks=4)
    assert inward.tolist()[:3] == [3, 3, -1]
    assert outward[0] == -1
    assert outward[3] == 5
    ts = np.arange(len(price), dtype=np.uint64) * 1_000_000_000
    labels = competing_labels(ts, inward, outward, np.asarray([2_000_000_000, 4_000_000_000], dtype=np.uint64))
    assert labels[0].tolist() == [1, 2]
    assert labels[3].tolist() == [0, 0]


def test_causal_ewma_resets_per_episode():
    values = np.asarray([1.0, -1.0, 3.0], dtype=np.float32)
    ts = np.asarray([0, 1_000_000_000, 2_000_000_000], dtype=np.uint64)
    episodes = np.asarray([0, 0, 1], dtype=np.int32)
    result = causal_ewma(values, ts, episodes, 1_000_000_000)
    assert np.allclose(result, [1.0, 0.0, 3.0])


def test_cumulative_incidence_uses_conditional_survival():
    hazard = np.asarray([[[0.8, 0.1, 0.1, 0.0], [0.5, 0.0, 0.4, 0.1]]])
    incidence, survival = cumulative_incidence(hazard)
    assert np.allclose(incidence[0, -1], [0.1, 0.42, 0.08])
    assert np.allclose(survival, [0.4])


def test_empirical_survival_at_is_vectorized_and_floored():
    censor = np.asarray([1, 2, 3, 4], dtype=np.uint64)
    result = empirical_survival_at(censor, np.asarray([1, 3, 5], dtype=np.uint64))
    assert np.allclose(result, [1.0, 0.5, 0.05])
