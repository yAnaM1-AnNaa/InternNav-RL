"""Causal STOP features for a direct policy with 0.25 m forward and 15 degree rotations.

No image, simulator coordinates or ground truth are required. Call decide before
querying the navigator. Call after only after the command has executed.
"""

import math
import re

import numpy as np

MOVES = ('move_forward', 'turn_left', 'turn_right')
SPECS = ('distance', 'history')
TARGETS = ('near', 'finish')


class MotionPrefix:
    def __init__(self, text):
        self.words = len(re.findall(r"[a-zA-Z0-9]+(?:[-'][a-zA-Z0-9]+)*", text))
        self.positions = [0j]
        self.meters = [0.]
        self.turns = [0]
        self.rotations = [0]
        self.collisions = [0]
        self.spin = self.stalls = 0
        self.max_displacement = 0.

    def after(self, action, moved_m, collided):
        if action not in MOVES or not math.isfinite(moved_m) or moved_m < 0:
            raise ValueError('Expected an executed action with nonnegative measured translation')
        angle = math.pi*self.turns[-1]/12
        self.positions.append(self.positions[-1]+moved_m*complex(math.cos(angle), math.sin(angle)))
        self.max_displacement = max(self.max_displacement, abs(self.positions[-1]))
        self.meters.append(self.meters[-1]+moved_m)
        increment = 1 if action == 'turn_left' else -1 if action == 'turn_right' else 0
        self.turns.append(self.turns[-1]+increment)
        self.rotations.append(self.rotations[-1]+abs(increment))
        self.collisions.append(self.collisions[-1]+int(bool(collided)))
        self.spin = self.spin+1 if increment else 0
        if not increment:
            self.stalls = self.stalls+1 if collided else 0

    def inputs(self, spec):
        if spec not in SPECS:
            raise ValueError('Unknown representation')
        m, n, w = self.meters[-1], len(self.positions)-1, self.words
        x = [m, math.log1p(m), w, m*w, m/max(w, 1)]
        if spec == 'distance':
            return x
        p = self.positions[-1]
        old = self.positions[:-11]
        x.extend([n, self.rotations[-1], abs(self.turns[-1]), self.spin, self.stalls, self.collisions[-1],
                  abs(p), self.max_displacement-abs(p), abs(p)/max(m, .25),
                  sum(abs(t-p) < .5 for t in old), sum(abs(t-p) < 1.5 for t in old)])
        for k in (4, 12, 24):
            j = max(0, n-k)
            x.extend([m-self.meters[j], abs(p-self.positions[j]),
                      self.rotations[-1]-self.rotations[j], abs(self.turns[-1]-self.turns[j]),
                      self.collisions[-1]-self.collisions[j]])
        return x


def predict(model, rows):
    x = np.asarray(rows, dtype=float)
    mean = np.asarray(model['mean'])
    scale = np.asarray(model['scale'])
    weights = np.asarray(model['weights'])
    bias = np.asarray(model['bias'])
    if (x.ndim != 2 or mean.shape != x.shape[1:] or scale.shape != mean.shape or (scale <= 0).any()
            or weights.shape != (mean.size, 2) or bias.shape != (2,)):
        raise ValueError('Incompatible prediction dimensions')
    z = ((x-mean)/scale) @ weights + bias
    if not np.isfinite(z).all():
        raise ValueError('Nonfinite probability input')
    return np.exp(-np.logaddexp(0., -z))


def signals(probs):
    return dict(near=probs[..., 0], gain=probs[..., 0]-probs[..., 1])


class EarlyStop(MotionPrefix):
    def __init__(self, text, card, spec='history', key='gain'):
        super().__init__(text)
        if card.get('version') != 1 or spec not in SPECS or key not in ('near', 'gain', 'fixed'):
            raise ValueError('Unsupported stop model')
        self.spec = spec
        self.key = 'gain' if key == 'fixed' else key
        self.model = card['models'][spec]
        self.threshold = .2 if key == 'fixed' else card['choices'][spec+'_'+key]['threshold']

    def decide(self):
        probs = predict(self.model, [self.inputs(self.spec)])[0]
        score = float(signals(probs)[self.key])
        return dict(near=float(probs[0]), finish=float(probs[1]), score=score,
                    stop=self.threshold is not None and self.meters[-1] >= 2.-1e-5 and score >= self.threshold)


class StopBeforeQuery:
    """Wrap a navigator. The new decision precedes any access to its next action."""

    def __init__(self, policy, card):
        self.base = policy
        self.card = card
        self.needs_rgb = policy.needs_rgb

    def reset(self, text, seed, *, guide=''):
        self.base.reset(text, seed, guide=guide)
        self.gate = EarlyStop(text, self.card)
        self.previous = None
        self.step = 0
        self.cut = None

    @property
    def nav(self):
        return self.base.nav

    def act(self, obs, down_view):
        if obs.index != self.step or self.cut is not None:
            raise ValueError('Expected the next observation of a running route')
        if self.previous is not None:
            self.gate.after(self.previous, obs.distance, obs.collided)
        decision = self.gate.decide()
        self.step += 1
        if decision['stop']:
            self.cut = obs.index
            return 'done', dict(early_stop=decision)
        action, info = self.base.act(obs, down_view)
        self.previous = action
        return action, dict(info, early_stop=decision)
