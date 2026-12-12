import numpy as np
import pytest

from internnav.model.utils.static_risk_memory import StaticRiskMemory


def test_recent_visible_point_and_motion_compensation():
    memory = StaticRiskMemory(2.)
    k = np.array([[0., -4., 8.], [4., 0., -2.], [0., 0., 1.]])
    danger = np.zeros((16, 16))
    danger[2, 8] = .9
    memory.observe([0., 0., 0.], k, danger, 0.)
    danger[:] = 0.
    memory.observe([1., 0., np.pi/2], k, danger, 1.)
    points = np.array([[0., 0.], [0., -1.], [0., 2.]])
    value, covered = memory.recover(points, 1.5)
    np.testing.assert_allclose(value, [.9, 0, 0])
    assert covered.tolist() == [True, True, False]
    assert not memory.recover(points, 2.001)[1].any()
    memory.reset()
    assert not memory.recover(points, 1.5)[1].any()


def test_latest_matching_observation_and_no_clock_leak():
    memory = StaticRiskMemory(.8)
    grid = np.ones((16, 16))
    for t, level in ((1., .5), (1.25, .7), (1.25, .9), (1.5, .4)):
        memory.observe(np.zeros(3), np.eye(3), grid * level, t)
    np.testing.assert_array_equal(memory.recover(np.zeros((1, 2)), 1.5)[0], [.9])
    assert not memory.recover(np.zeros((1, 2)), 1.)[1].any()
    memory.observe(np.zeros(3), np.eye(3), grid, .2)
    assert len(memory.frames) == 1
    with pytest.raises(ValueError):
        memory.observe(np.zeros(3), np.eye(3), grid, np.nan)
    assert not memory.frames
