"""Causal step probabilities from a segmented instruction and measured planar odometry."""
from dataclasses import dataclass
import math
import re

import numpy as np
import torch
from torch import nn

from .step_types import KINDS, kind

FORMAT = 'internnav-progress-v1'
FEATURES = ('distance', 'history')


@dataclass
class Odometry:
    """Constant-size state. Never asks for a route end, total duration, map or target."""
    origin: tuple | None = None
    last: tuple | None = None
    meters: float = 0.
    yaw: float = 0.
    turns: float = 0.
    recent: float = 0.
    old: float = 0.

    def push(self, pose):
        x, y, h = map(float, pose)
        if not all(math.isfinite(v) for v in (x, y, h)):
            raise ValueError('Pose must be finite')
        if self.last is None:
            self.origin = self.last = (x, y, h)
        px, py, ph = self.last
        step = math.hypot(x-px, y-py)
        delta = math.remainder(h-ph, math.tau)
        self.meters += step
        self.yaw += delta
        self.turns += abs(delta)
        arc = step+.35*abs(delta)
        self.recent = math.exp(-arc/.55)*self.recent+delta
        self.old = math.exp(-arc/2.)*self.old+delta
        self.last = x, y, h
        x0, y0, h0 = self.origin
        u, v = x-x0, y-y0
        forward = u*math.cos(h0)+v*math.sin(h0)
        left = v*math.cos(h0)-u*math.sin(h0)
        return (self.meters, self.yaw, self.turns, self.recent, self.old, forward, left)


def trajectory(poses):
    history = Odometry()
    return np.asarray([history.push(p) for p in poses], dtype=np.float64)


def directions(step):
    tokens = re.findall('[a-z]+', step.casefold())
    return len(tokens), tokens.count('left')-tokens.count('right')


def design(steps, summary, lengths, mode):
    if (mode not in FEATURES or not 1 <= len(steps) <= 6 or
            any(not isinstance(s, str) or not s.strip() for s in steps)):
        raise ValueError('Expected one to six nonempty steps')
    x = np.array(summary, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 7 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Invalid odometry features')
    d, yaw, turns, recent, old, forward, left = x.T
    classes = [kind(s) for s in steps]
    meters = np.array([lengths[k] for k in classes])
    if not np.isfinite(meters).all() or min(meters) < .25:
        raise ValueError('Invalid step length prior')
    edges = np.r_[0., meters.cumsum()]
    sizes, signs = np.transpose([directions(s) for s in steps])
    signs = np.clip(signs, -1., 1.)
    words = np.r_[0., sizes.cumsum()]
    heading = np.r_[0., signs.cumsum()]
    flips = np.r_[0., np.abs(signs).cumsum()]
    rows = []
    for j, c in enumerate(classes):
        start, end = edges[j], edges[j+1]
        center = (start+end)/2
        n = len(steps)
        known = [j/5., (n-j-1)/5., n/6., float(j == 0), float(j == n-1),
                 *(float(c == k) for k in KINDS), sizes[j]/12., words[j]/25., words[-1]/40.,
                 signs[j], heading[j]/2., flips[j]/2., start/10., end/10., edges[-1]/15.]
        dyn = [d/10., d/edges[-1], (d-start)/4., (d-end)/4., np.abs(d-center)/4.,
               np.tanh(d-start), np.tanh(d-end), np.maximum(start-d, 0.)/4., np.maximum(d-end, 0.)/4.]
        if mode == 'history':
            a = yaw/(np.pi/2.)
            b = turns/(np.pi/2.)
            displacement = np.hypot(forward, left)
            dyn += [a/3., b/5., np.sin(yaw), np.cos(yaw), recent, old/2., forward/8., left/8.,
                    (d-displacement)/5., (a-heading[j])/2., (a-heading[j+1])/2.,
                    np.abs(a-heading[j])/2., np.abs(a-heading[j+1])/2., (b-flips[j])/3.,
                    signs[j]*recent, signs[j]*old/2., signs[j]*a/2.]
        rows.append(np.column_stack([np.broadcast_to(known, (len(x), len(known))), *dyn]))
    return torch.from_numpy(np.stack(rows, axis=1).astype(np.float32))


def width(mode):
    return design(['Walk.'], [Odometry().push((0., 0., 0.))], {'move': 1.}, mode).size(-1)


class ProgressScorer(nn.Module):
    """Shared candidate score. Softmax is over steps at the current observation only."""

    def __init__(self, mode):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(width(mode), 48), nn.GELU(), nn.Dropout(.1),
                                     nn.Linear(48, 24), nn.GELU(), nn.Dropout(.1), nn.Linear(24, 1))

    def forward(self, x):
        return self.network(x).squeeze(-1)


class StepTracker:
    """Estimate which step to continue. This module never issues STOP."""

    def __init__(self, mode, models, lengths):
        if mode not in FEATURES or not models:
            raise ValueError('Invalid progress ensemble')
        self.mode = mode
        self.models = [model.eval() for model in models]
        self.lengths = dict(lengths)
        self.reset()

    @classmethod
    def load(cls, checkpoint):
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if saved['format'] != FORMAT:
            raise ValueError('Wrong progress checkpoint')
        models = []
        for state in saved['states']:
            net = ProgressScorer(saved['mode'])
            net.load_state_dict(state)
            models.append(net)
        return cls(saved['mode'], models, saved['lengths'])

    def reset(self):
        self.odom = Odometry()
        self.latest = None

    def observe(self, pose):
        self.latest = self.odom.push(pose)

    @torch.inference_mode()
    def probabilities(self, features):
        return torch.stack([model(features).softmax(-1) for model in self.models]).mean(0)

    def predict(self, steps):
        if self.latest is None:
            raise ValueError('First observe the current pose')
        x = design(steps, [self.latest], self.lengths, self.mode)
        values = self.probabilities(x)[0]
        return dict(index=int(values.argmax()), probabilities=values.tolist(), meters=self.odom.meters)
