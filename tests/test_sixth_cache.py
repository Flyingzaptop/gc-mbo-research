import numpy as np

from gc_mbo.sixth_cache import CANDIDATE_DTYPE, EPISODE_DTYPE, episode_day_weights


def test_sixth_binary_layout_is_frozen():
    assert CANDIDATE_DTYPE.itemsize == 76
    assert EPISODE_DTYPE.itemsize == 32


def test_episode_then_day_weights_equalize_days():
    episode = np.asarray([0, 0, 1, 2, 2, 2], dtype=np.uint32)
    day = np.asarray([10, 10, 10, 11, 11, 11], dtype=np.int32)
    executed = np.ones(6, dtype=bool)
    weight = episode_day_weights(episode, day, executed)
    assert np.isclose(weight[day == 10].sum(), weight[day == 11].sum())
    assert np.isclose(weight[episode == 0].sum(), weight[episode == 1].sum())
