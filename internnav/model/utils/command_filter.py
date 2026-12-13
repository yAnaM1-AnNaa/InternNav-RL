"""A causal filter for planar trajectories at the input to the four-command discrete controller."""

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np

from .adaptive_prefix import _arc, _bearing_difference, _sample, _station_bearing
from .trajectory_selection import _prior_in_ego, _rotation
from .vln_utils import trajectory_to_discrete_actions_close_to_goal


@dataclass(frozen=True)
class FilterConfig:
    gain: float = .75
    reuse: float = 0.
    restore: float = 0.

    def __post_init__(self):
        for v in (self.gain, self.reuse, self.restore):
            if type(v) not in (float, int) or not 0 <= v <= 1:
                raise ValueError('Each weight must be finite and in [0, 1]')


def commands(path):
    """Use the actual controller on positions, without another quantize/dequantize step."""
    return trajectory_to_discrete_actions_close_to_goal(path, max_actions=4)


@lru_cache(maxsize=64)
def _smoother(n):
    # Solve for the offset at internal points with the first and last offsets fixed to zero.
    # The two axes minimize ||offset-target||² + 2 ||D² offset||² independently.
    diff = np.diff(np.eye(n), n=2, axis=0)[:, 1:-1]
    result = np.linalg.inv(np.eye(n-2) + 2.*diff.T @ diff)
    result.setflags(write=False)
    return result


def correction(path, pose, previous, config, gain):
    if previous is None or not gain:
        return None
    old = _prior_in_ego(previous, pose, .22)
    if old is None:
        return None
    line, length, cursor = old
    arc = _arc(path)
    horizon = min(1.25, length[-1]-cursor, arc[-1])
    if horizon < .5 or np.diff(arc).max() > .5:
        return None
    end = int(np.searchsorted(arc, horizon, side='left'))
    if end < 3:
        return None
    stations = arc[1:end]
    relative = _sample(line, length, np.r_[cursor, cursor+stations])
    anchor = relative[0]
    shape = relative[1:] - anchor
    residual = shape - path[1:end]
    mismatch = np.max(np.linalg.norm(residual[stations <= .5], axis=1), initial=0.)
    # Permit sharp intentional turns. Reduce carry-over when the plans or the origins disagree.
    support = max(0., 1.-(mismatch/.18)**2) * max(0., 1.-(np.linalg.norm(anchor)/.22)**2)
    if support <= 1e-8:
        return None
    taper = np.minimum(1., 2.*(1.-stations/horizon))
    taper = taper**2*(3.-2.*taper)
    restored = config.restore*np.minimum(1., stations[:, None]/.35)*anchor
    target = (gain*support*taper[:, None])*(residual+restored)
    update = np.zeros_like(path)
    update[1:end] = _smoother(end+1) @ target
    peak = np.max(np.linalg.norm(update, axis=1))
    if peak <= 1e-9:
        return None
    return update * min(1., .04/peak)


def guarded(path, update):
    """Only return a trial that passed both geometric and exact discrete constraints."""
    if update is None:
        return path
    bearing = _station_bearing(path, _arc(path))
    if bearing is None:
        return path
    block = commands(path)
    if not block:
        return path
    for exponent in range(7):
        trial = path + 2.**(-exponent)*update
        shift = _bearing_difference(trial, bearing)
        if shift is None or shift > 1.:
            continue
        if np.max(np.linalg.norm(np.diff(trial, axis=0), axis=1)) > .5:
            continue
        if commands(trial) == block:
            return trial
    return path


class CommandPreservingFilter:
    """Update once per consecutive pixel plan. Reset after a gap, collision or episode change."""

    def __init__(self, config=FilterConfig()):
        self.config = config
        self.reset()

    def reset(self):
        self.previous = None
        self.source = None

    def apply(self, points, pose, source, *, interrupted=False):
        path = np.asarray(points, dtype=np.float64)
        pose = np.asarray(pose, dtype=np.float64)
        if (path.ndim != 2 or path.shape[1] != 2 or len(path) < 2 or not np.isfinite(path).all()
                or np.any(path[0] != 0.) or pose.shape != (3,) or not np.isfinite(pose).all()
                or not isinstance(source, (int, np.integer)) or isinstance(source, bool) or source < 0):
            raise ValueError('Need finite local points starting at zero, pose and integer plan source')
        if interrupted:
            self.reset()
        gain = self.config.gain*(self.config.reuse if source == self.source else 1.)
        result = guarded(path, correction(path, pose, self.previous, self.config, gain))
        if math.hypot(*result[-1]) <= .2 or not commands(result):
            self.reset()
        else:
            self.previous = result @ _rotation(pose[2]).T + pose[:2]
            self.source = int(source)
        return result
