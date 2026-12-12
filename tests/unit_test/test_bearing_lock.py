"""The rotated prefix must preserve the arc-length steering target."""
import numpy as np
import pytest

from internnav.model.utils.adaptive_prefix import (
    AdaptivePrefix, AdaptivePrefixConfig, _arc, _bearing_difference, _rotate_prefix, _station_bearing,
)
from internnav.model.utils.trajectory_selection import _rotation


def path(angle):
    arc = np.linspace(0., 1.55, 32)
    return np.column_stack((arc, arc**2/12)) @ _rotation(np.deg2rad(angle)).T


@pytest.mark.parametrize('direction,before', [(179, -177), (-178, 178), (33, 12), (-33, -12)])
@pytest.mark.parametrize('limit', [0., 1.])
def test_heading_bound_retains_some_smoothing(direction, before, limit):
    selector = AdaptivePrefix(AdaptivePrefixConfig(bearing_mode='rotate', bearing_limit_deg=limit))
    selector.choose([path(before)], [0, 0, 0])
    mean = path(direction)
    chosen = selector.choose([mean], [0, 0, 0])
    reference = _station_bearing(mean, _arc(mean))
    assert _bearing_difference(chosen, reference) <= limit + 1e-8
    np.testing.assert_array_equal(chosen[_arc(mean) >= .9], mean[_arc(mean) >= .9])
    assert np.linalg.norm(chosen-mean) > 1e-5
    assert np.max(np.diff(_arc(chosen))) <= .5


def test_degenerate_and_unreliable_paths_keep_mean():
    mean = path(0.)
    for new, horizon in [(path(45), 1.), (path(10)*.2, 1.), (path(10), .49)]:
        np.testing.assert_array_equal(_rotate_prefix(mean, _arc(mean), new, horizon, 0.), mean)
    with pytest.raises(ValueError):
        AdaptivePrefixConfig(bearing_mode='rotate')
    with pytest.raises(ValueError):
        AdaptivePrefixConfig(bearing_mode='bad')
