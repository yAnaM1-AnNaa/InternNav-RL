import numpy as np
import pytest

from scripts.eval.odometry_sensitivity import CASES, average_complete, pose_input


POSES = np.array([[0., 0., 0.], [1., 0., .1], [2., 0., .2], [3., 1., 2.], [3., 2., 1.]])
BREAKS = [True, False, False, True, False]
ROUTE = ('hall', 7)


@pytest.mark.parametrize('case,sign', [(k, s) for k, signs in CASES.items() for s in signs])
def test_estimates_are_causal_and_repeatable_and_do_not_alter_targets(case, sign):
    data = POSES.copy()
    estimate = pose_input(data, BREAKS, ROUTE, case, sign)
    repeat = pose_input(data, BREAKS, ROUTE, case, sign)
    assert np.array_equal(estimate, repeat)
    assert np.array_equal(POSES, data)
    for end in range(1, len(data)+1):
        assert np.array_equal(estimate[:end], pose_input(data[:end], BREAKS[:end], ROUTE, case, sign))
    assert not np.shares_memory(estimate, data)


def test_resets_block_both_drift_and_delay():
    late = pose_input(POSES, BREAKS, ROUTE, 'late', 0)
    assert np.array_equal(late, POSES[[0, 0, 1, 3, 3]])
    drift = pose_input(POSES, BREAKS, ROUTE, 'drift', 1)
    assert np.allclose(drift[:, 2]-POSES[:, 2], np.deg2rad([0, 5, 10, 0, 5]))
    assert np.allclose(drift[[0, 1, 3, 4], :2], POSES[[0, 1, 3, 4], :2])
    assert drift[2, 1] == pytest.approx(np.sin(np.deg2rad(5)))


def test_measurement_noise_is_paired_across_magnitudes_and_keyed_to_route():
    def noise(case, direction, route=ROUTE):
        return pose_input(POSES, BREAKS, route, case, direction)-POSES

    small = noise('jitter', 1)
    assert np.allclose(small, -noise('jitter', -1))
    assert np.allclose(5*small, noise('heavy', 1))
    assert not np.allclose(small, noise('jitter', 1, ('hall', 8)))


def test_all_or_none_support_and_equal_weight_per_direction():
    assert average_complete({'x': [.1], 'y': [.2, .4]}, ['y', 'x']) == pytest.approx([.3, .1])
    assert average_complete({'x': [.1], 'y': [None, .4]}, ['y', 'x']) is None
    with pytest.raises(ValueError):
        pose_input(POSES, BREAKS, ROUTE, 'late', 1)
    with pytest.raises(ValueError):
        pose_input(POSES, [False]*len(POSES), ROUTE, 'clean', 0)
