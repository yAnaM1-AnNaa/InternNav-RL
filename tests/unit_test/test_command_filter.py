import math

import numpy as np
import pytest

from internnav.model.utils.adaptive_prefix import _arc, _bearing_difference, _station_bearing
from internnav.model.utils.command_filter import CommandPreservingFilter, FilterConfig, commands
from scripts.eval.replay_command_filter import CANDIDATES, select


def line(yaw):
    s = np.linspace(0., 3.2, 33)
    return np.column_stack((s*np.cos(yaw), s*np.sin(yaw)))


def test_path_filter_preserves_endpoint_and_execution():
    f = CommandPreservingFilter(FilterConfig(.75, 0., .25))
    first = line(0.)
    pose = np.zeros(3)
    new = line(math.radians(2.))
    assert np.array_equal(f.apply(first, pose, 0), first)
    result = f.apply(new, [.15, 0., 0.], 4)
    assert commands(new) == commands(result)
    assert not np.array_equal(result, new)
    assert np.array_equal(result[[0, -1]], new[[0, -1]])
    assert np.max(np.linalg.norm(result - new, axis=1)) <= .04+1e-12
    assert 0. < _bearing_difference(result, _station_bearing(new, _arc(new))) <= 1.
    assert np.array_equal(f.apply(first, [.15, 0., 0.], 4), first)
    assert np.array_equal(f.apply(new, [.2, 0., 0.], 8, interrupted=True), new)
    assert np.array_equal(f.apply(first, [.2, 1., 0.], 12), first)


def test_controller_near_turn_thresholds_and_short_paths():
    f = CommandPreservingFilter(FilterConfig(.75, .5, 0.))
    paths = [line(math.radians(x)) for x in [0., 7.5001, 7.4999, 22.49, 22.51, 38., -7.5]]
    paths += [line(0.)[:2], line(.5)[:5], line(.8)[:7], line(.7)[:9]]
    for index, path in enumerate(paths):
        result = f.apply(path, [0., 0., 0.], index)
        assert commands(result) == commands(path)
    empty = np.zeros((3, 2))
    assert np.array_equal(f.apply(empty, [0., 0., 0.], 200), empty)
    assert f.previous is None


def test_filter_rejects_invalid_parameters_and_nonfinite_input():
    for weight in (True, 1.1, -1., math.inf, math.nan):
        with pytest.raises(ValueError):
            FilterConfig(gain=weight)
    f = CommandPreservingFilter()
    for path in (np.ones((3, 2)), np.full((3, 2), np.nan), [], np.zeros((3, 3))):
        with pytest.raises(ValueError):
            f.apply(path, [0., 0., 0.], 0)


def test_select_excludes_action_and_expert_regressions():
    methods = list(CANDIDATES)
    means = dict(center=1., **dict.fromkeys(methods, 1.))
    counts = {'changed_'+k: 0 for k in methods}
    counts['changed_'+methods[0]] = 1
    summary = {k: dict(means=dict(means)) for k in ['expert50', 'expert100', 'prefix50', 'prefix100']}
    summary['expert50']['means'][methods[1]] = 1.001
    summary['expert100']['means'][methods[2]] = 1.002
    summary['prefix50']['means'][methods[3]] = .7
    result = select(summary, counts)
    assert result['passed'] and result['name'] == methods[3] and result['accepted'] == methods[3:]
