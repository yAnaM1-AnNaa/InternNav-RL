"""Causal progress features for a STOP-only intervention in discrete navigation."""
import math
from functools import lru_cache

import numpy as np

from .early_stop import MotionPrefix, predict
from .route_outline import InvalidOutline
from .step_progress import Odometry, StepTracker, design
from .step_types import KINDS, kind
from .tagged_outline import ContextOutline

VERSION = 'internnav-step-stop-v1'
MODES = ('context', 'adapt')
FIXED = .15


class StepFeatures:
    """Cache text partitions only. Progress inputs always come from the supplied prefix."""

    def __init__(self, tracker, planners):
        self.tracker = tracker
        self.planners = dict(planners)
        if not set(self.planners).issubset((*MODES, 'action')) or not self.planners:
            raise ValueError('Unknown step planner')

    @classmethod
    def load(cls, root, *, action=False):
        tracker = StepTracker.load(root/'progress/history.pt')
        if tracker.mode != 'history':
            raise ValueError('Expected the odometry-based progress model')
        planners = dict(context=ContextOutline(root/'context/context.pt'),
                        adapt=ContextOutline(root/'alignment/adapt.pt'))
        if action:
            planners['action'] = ContextOutline(root/'action_lora/action.pt')
        return cls(tracker, planners)

    @lru_cache(maxsize=4096)
    def split(self, text, mode):
        if mode not in self.planners or not isinstance(text, str) or not text.strip():
            raise ValueError('Expected a registered segmentation model and nonempty instruction')
        try:
            steps = self.planners[mode](text)
        except InvalidOutline:
            return (text,), True
        return tuple(steps), False

    def features(self, steps, odometry):
        x = design(steps, odometry, self.tracker.lengths, self.tracker.mode)
        p = self.tracker.probabilities(x).numpy().astype(float)
        types = [kind(s) for s in steps]
        lengths = np.asarray([self.tracker.lengths[t] for t in types])
        route = lengths.sum()
        remaining = route-np.asarray(odometry)[:, 0]
        n = len(steps)
        fixed = [n, *(types.count(t) for t in KINDS), route, float(types[-1] == 'stop')]
        uncertainty = -(p*np.log(np.maximum(p, 1.e-15))).sum(1)/math.log(max(n, 2))
        return np.column_stack([np.broadcast_to(fixed, (len(p), len(fixed))), remaining,
                                remaining.clip(min=0.), p[:, -1], p @ np.arange(n-1, -1, -1),
                                p @ (route-lengths.cumsum()), uncertainty, p.max(1)])


class StepStop(MotionPrefix):
    """Like EarlyStop, decide before querying the navigator, and observe executed moves only."""

    def __init__(self, text, features, mode, card, *, tuned=False):
        super().__init__(text)
        if card.get('version') != VERSION or mode not in features.planners or mode not in card.get('models', {}):
            raise ValueError('Unregistered strategy')
        self.features = features
        self.steps, self.fallback = features.split(text, mode)
        self.model = card['models'][mode]
        self.level = card['choices'][mode]['threshold'] if tuned else FIXED
        self.odom = Odometry()
        self.status = self.odom.push((0., 0., 0.))

    def after(self, action, moved_m, collided):
        super().after(action, moved_m, collided)
        self.status = self.odom.push(pose(self))

    def decide(self):
        extra = self.features.features(self.steps, [self.status])
        row = np.column_stack(([self.inputs('history')], extra))
        near, finish = predict(self.model, row)[0]
        score = float(near-finish)
        stop = self.level is not None and self.meters[-1] >= 2.-1.e-5 and score >= self.level
        return dict(near=float(near), finish=float(finish), score=score, stop=bool(stop))


def pose(motion):
    z = motion.positions[-1]
    return (z.real, z.imag, motion.turns[-1]*math.pi/12.)


def observations(text, commands, features):
    """commands contains only prior (action, moved_m, collided) triples. Include time zero."""
    prefix = MotionPrefix(text)
    history, odometry, odom = [], [], Odometry()

    def append():
        history.append(prefix.inputs('history'))
        odometry.append(odom.push(pose(prefix)))

    append()
    for act, distance, collided in commands:
        prefix.after(act, distance, collided)
        append()
    out = dict(history=np.asarray(history))
    for mode in features.planners:
        steps, _ = features.split(text, mode)
        out[mode] = np.column_stack((out['history'], features.features(steps, odometry)))
    return np.array(prefix.meters), out
