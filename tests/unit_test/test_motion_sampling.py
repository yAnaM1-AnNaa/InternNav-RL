import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from internnav.model.utils.motion_sampling import ARC, MotionSampler, MotionTracker
from internnav.model.utils.step_progress import ProgressScorer, StepTracker
from internnav.model.utils.temporal_progress import MODES, TemporalProgress, TemporalTracker
from scripts.eval.score_motion_sampling import predict, sample, train_spacing


def test_short_turn_through_wrap_boundary():
    y = math.pi-0.1
    sampler = MotionSampler(.1*ARC)
    assert sampler.push((0, 0, y)) == [(0., 0., y)]
    knots = sampler.push((0, 0, -y))
    assert len(knots) == 2 and abs(knots[0][-1]) == pytest.approx(math.pi)
    assert knots[-1][-1] == pytest.approx(-y)
    assert not sampler.push((0, 0, -y))


def test_collinear_splitting_and_repeats():
    a, i = sample([(0, 0, 0), (.1, 0, 0), (.1, 0, 0), (.5, 0, 0), (1., 0, 0)], .25)
    b, j = sample([(0, 0, 0), (1., 0, 0)], .25)
    np.testing.assert_allclose(a, b)
    assert i.tolist() == [0, 0, 0, 2, 4] and j.tolist() == [0, 4]
    with pytest.raises(ValueError):
        MotionSampler(0.)
    sampler = MotionSampler(.1)
    with pytest.raises(ValueError):
        sampler.push((0, 0, float('nan')))


def test_no_future_information_and_no_mutable_outputs():
    class Base:
        def reset(self, steps):
            self.x = 0

        def update(self, point):
            self.x += 1
            return dict(probabilities=[1., 0.], x=self.x)

    tracker = MotionTracker(Base(), .4)
    tracker.reset(['first', 'second'])
    v = tracker.update((0, 0, 0))
    v['probabilities'][0] = 0.
    now = tracker.update((.39, 0, 0))
    assert now['updates'] == 1 and now['probabilities'] == [1., 0.]
    assert tracker.update((.8, 0, 0))['updates'] == 3


def test_keep_one_motion_record_per_route():
    a = SimpleNamespace(key='a', poses=np.array([[0., 0, 0], [1., 0, 0]]))
    b = SimpleNamespace(key='b', poses=np.array([[0., 0, 0], [.1, 0, 0], [.2, 0, 0]]))
    result = train_spacing([a, a, b])
    assert result['routes'] == 2 and result['steps'] == 3
    assert result['spacing'] == pytest.approx(.4)
    with pytest.raises(ValueError):
        train_spacing([a, SimpleNamespace(key='a', poses=b.poses)])


def test_sampled_stream_matches_batch_with_holds_and_multiple_updates():
    torch.manual_seed(42)
    lengths = {'move': 2.}
    models = {m: TemporalTracker([TemporalProgress(m)], m, lengths) for m in MODES}
    models['history'] = StepTracker('history', [ProgressScorer('history')], lengths)
    poses = np.array([[0., 0., 0.], [.04, .0, .1], [.6, .1, .3], [.8, .18, .6]])
    check = {k: dict(max_error=0., steps=0, choices=0) for k in MODES}
    (choices, _), count = predict(models, .18, ['Walk through.', 'Walk to exit.'], poses, check)
    assert count['held'] == 1 and count['peak'] >= 3
    assert len(choices['chain_motion']) == 4
    for v in check.values():
        assert v['steps'] == 4 and v['choices'] == 0
