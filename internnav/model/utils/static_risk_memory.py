"""Short-lived fallback for image-exterior footprint points on a static plane."""
from collections import deque

import numpy as np


def _world_from_ego(pose):
    x, y, yaw = pose
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, x], [s, c, y], [0., 0., 1.]])


class StaticRiskMemory:
    """Project old fixed-mount cameras only where the current image has no pixel.

    Never substitute for a missing current observation. Moving obstacles,
    changing camera pitch and non-planar terrain invalidate this approximation.
    """
    def __init__(self, seconds):
        if not 0 < seconds <= 2:
            raise ValueError("Static risk history must be within (0, 2] seconds")
        self.seconds = seconds
        self.frames = deque(maxlen=64)
        self.reset()

    def reset(self):
        self.frames.clear()
        self.current = None

    def observe(self, pose, projection, grid, now):
        if not np.isfinite(now):
            self.reset()
            raise ValueError('Expected a finite observation time')
        if self.frames and now < self.frames[-1][0]:
            self.reset()
        while self.frames and self.frames[0][0] < now - self.seconds:
            self.frames.popleft()
        self.current = _world_from_ego(pose)
        view = projection @ np.linalg.inv(self.current)
        if self.frames and self.frames[-1][0] == now:
            self.frames.pop()
        self.frames.append((now, view, grid.copy()))

    def recover(self, points, now):
        """Return flat risks and validity flags, using newest qualifying past pixels."""
        scores = np.zeros(len(points))
        found = np.zeros(len(points), dtype=bool)
        if len(self.frames) < 2 or now < self.frames[-1][0]:
            return scores, found
        pending = np.arange(len(points))
        for at, project, grid in reversed(tuple(self.frames)[:-1]):
            if not len(pending) or now - at > self.seconds:
                break
            view = project @ self.current
            xyw = points[pending] @ view[:, :2].T + view[:, 2]
            z = xyw[:, 2]
            uv = xyw[:, :2] / np.where(z > 1e-8, z, 1)[:, None]
            inside = (z > 1e-8) & ((uv >= 0) & (uv < grid.shape[::-1])).all(axis=1)
            keep = pending[inside]
            cols, rows = uv[inside].astype(int).T
            scores[keep] = grid[rows, cols]
            found[keep] = True
            pending = pending[~inside]
        return scores, found
