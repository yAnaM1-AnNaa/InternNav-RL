"""Predict small lateral offsets of an emitted planar trajectory from past information only."""
from collections import deque
from dataclasses import dataclass

import numpy as np

from .adaptive_prefix import _arc, _sample
from .command_filter import commands, guarded
from .trajectory_selection import _prior_in_ego, _rotation

STATIONS = np.array([.25, .5, .75, 1.])
WIDTH = {'shape': 4, 'history': 13, 'motion': 21}


@dataclass(frozen=True)
class Features:
    path: np.ndarray
    arc: np.ndarray
    points: np.ndarray
    normals: np.ndarray
    vector: np.ndarray
    prior: np.ndarray
    overlap: np.ndarray

    def target(self, local):
        return np.sum((local - self.points)*self.normals, axis=1)


class CausalFeatures:
    """Track at most three past poses and the preceding raw plan. No target or future poses."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.poses = deque(maxlen=3)
        self.previous = None
        self.source = None

    def observe(self, points, pose, source, *, interrupted=False):
        path = np.asarray(points, dtype=np.float64)
        pose = np.asarray(pose, dtype=np.float64)
        if (path.ndim != 2 or path.shape[1] != 2 or len(path) < 2 or not np.isfinite(path).all()
                or np.any(path[0] != 0.) or pose.shape != (3,) or not np.isfinite(pose).all()
                or not isinstance(source, (int, np.integer)) or isinstance(source, bool) or source < 0):
            raise ValueError('Expected finite local positions, pose and nonnegative plan source')
        if interrupted:
            self.reset()
        arc = _arc(path)
        samples = _sample(path, arc, STATIONS)
        chords = np.linalg.norm(samples, axis=1)
        normals = np.column_stack((-samples[:, 1], samples[:, 0])) / np.maximum(chords, 1.e-6)[:, None]
        valid = (arc[-1] >= STATIONS) & (chords > 1.e-6)
        vector = np.zeros(WIDTH['motion'])
        vector[:4] = -normals[:, 0]*valid
        prior = np.zeros(4)
        overlap = np.zeros(4, dtype=bool)
        old = None if self.previous is None else _prior_in_ego(self.previous, pose, .22)
        if old is not None:
            local, old_arc, start = old
            origin, *ahead = _sample(local, old_arc, np.r_[start, start+STATIONS])
            overlap = valid & (start+STATIONS <= old_arc[-1])
            residual = np.sum((np.asarray(ahead)-origin-samples)*normals, axis=1)
            vector[4:8] = np.where(overlap, residual, 0.)
            vector[8:12] = vector[4:8]*float(source != self.source)
            vector[12] = origin[1]
            prior = np.where(overlap, residual + normals @ origin, 0.)
        rot = _rotation(pose[2])
        for lag, previous in enumerate(reversed(self.poses)):
            d = (pose[:2]-previous[:2]) @ rot
            yaw = np.sin(pose[2]-previous[2])
            vector[13+lag*2:15+lag*2] = (d[1], yaw)
            if lag == 0:
                vector[19:21] = vector[:2]*np.linalg.norm(d)
        self.poses.append(pose.copy())
        self.previous = path @ rot.T + pose[:2] if commands(path) else None
        self.source = int(source)
        return Features(path, arc, samples, normals, vector, prior, overlap)


def apply_offsets(frame, prediction):
    lateral = np.asarray(prediction, dtype=float)
    if lateral.shape != (4,) or not np.isfinite(lateral).all():
        raise ValueError('Expected exactly four finite lateral displacements')
    n = int(np.sum(STATIONS < frame.arc[-1]-1.e-5))
    if n < 2 or not commands(frame.path):
        return frame.path
    offsets = np.clip(lateral[:n], -.04, .04)
    knots = np.r_[0., STATIONS[:n], min(frame.arc[-1], 1.5)]
    change = frame.normals[:n]*offsets[:, None]
    vectors = np.vstack([np.zeros(2), change, np.zeros(2)])
    adjustment = _sample(vectors, knots, frame.arc)
    return guarded(frame.path, adjustment)


class LateralCorrector:
    """Call once for each consecutive pixel output, reset on interruptions or new instructions."""

    def __init__(self, model):
        self.feature_group = model['features']
        self.weights = np.asarray(model['weights'], dtype=float)
        if (self.weights.shape != (WIDTH[self.feature_group], 4)
                or not np.isfinite(self.weights).all()):
            raise ValueError('Invalid lateral regression model')
        self.context = CausalFeatures()

    def reset(self):
        self.context.reset()

    def apply(self, points, pose, source, *, interrupted=False):
        frame = self.context.observe(points, pose, source, interrupted=interrupted)
        return apply_offsets(frame, frame.vector[:len(self.weights)] @ self.weights)
