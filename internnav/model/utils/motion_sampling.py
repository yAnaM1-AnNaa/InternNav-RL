"""Update a causal step tracker at fixed intervals of measured robot motion."""
import math

ARC = .35


def segment(a, b):
    dx, dy, turn = b[0]-a[0], b[1]-a[1], math.remainder(b[2]-a[2], math.tau)
    return (dx, dy, turn), math.hypot(dx, dy)+ARC*abs(turn)


class MotionSampler:
    """Incremental polyline sampling. Only the previous pose and residual are retained."""

    def __init__(self, spacing):
        if not math.isfinite(spacing) or spacing <= 0:
            raise ValueError('Expected a positive motion spacing')
        self.spacing = float(spacing)
        self.previous = None
        self.left = self.spacing

    def push(self, pose):
        current = tuple(float(v) for v in pose)
        if len(current) != 3 or not all(math.isfinite(v) for v in current):
            raise ValueError('Expected a finite x, y, yaw observation')
        start = self.previous
        if start is None:
            self.previous = current
            return [current]
        delta, length = segment(start, current)
        if not math.isfinite(length) or length/self.spacing > 10000:
            raise ValueError('Discontinuous motion or invalid sampling density')
        self.previous = current
        knots = []
        if length:
            while self.left <= length + self.spacing*1.e-10:
                frac = min(1., self.left/length)
                point = tuple(start[i]+frac*delta[i] for i in range(3))
                knots.append((point[0], point[1], math.remainder(point[2], math.tau)))
                self.left += self.spacing
            self.left -= length
        return knots


class MotionTracker:
    """Apply a TemporalTracker after motion resampling. Never extrapolate beyond a received pose."""

    def __init__(self, tracker, spacing):
        self.tracker = tracker
        self.spacing = spacing
        self.sampler = None

    def reset(self, steps):
        self.tracker.reset(steps)
        self.sampler = MotionSampler(self.spacing)
        self.output = None
        self.updates = 0

    def update(self, pose):
        if self.sampler is None:
            raise ValueError('Initialize the tracker')
        for point in self.sampler.push(pose):
            self.output = self.tracker.update(point)
            self.updates += 1
        return dict(self.output, probabilities=list(self.output['probabilities']), updates=self.updates)
