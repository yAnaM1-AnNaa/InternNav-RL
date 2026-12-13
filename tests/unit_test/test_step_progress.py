import math

import numpy as np
import pytest
import torch

from internnav.model.utils.step_progress import Odometry, ProgressScorer, StepTracker, design, trajectory
from internnav.model.utils.step_types import KINDS
from scripts.train.fit_step_progress import collate, forward

PLAN = ['Go down the hall.', 'Turn left.', 'Stop by the bed.']
DISTANCE = dict.fromkeys(KINDS, 3.)


def test_odometry_is_causal_and_invariant_to_global_pose():
    poses = np.array([[0., 0., 0.], [1., 0., .3], [2., .2, .8], [2., .2, 1.5]])
    stream = trajectory(poses)
    assert np.array_equal(stream[:2], trajectory(poses[:2]))
    moved = np.column_stack((3.-poses[:, 1], poses[:, 0]-2., poses[:, 2]+np.pi/2.))
    assert np.allclose(stream, trajectory(moved))
    assert trajectory([[0., 0., 3.1], [0., 0., -3.1]])[-1, 1] == pytest.approx(math.tau-6.2)
    with pytest.raises(ValueError):
        Odometry().push([0., 0., math.inf])


def test_distance_control_cannot_see_turns_and_runtime_matches_batch():
    first = trajectory([[0., 0., 0.], [1., 0., .1]])
    second = trajectory([[0., 0., 0.], [1., 0., 1.]])
    for mode in ('distance', 'history'):
        x, y = (design(PLAN, seq, DISTANCE, mode) for seq in (first, second))
        assert torch.equal(x, y) is (mode == 'distance')
        m = StepTracker(mode, [ProgressScorer(mode)], DISTANCE)
        with pytest.raises(ValueError):
            m.predict(PLAN)
        expected = m.probabilities(x)
        for i, pose in enumerate([[0., 0., 0.], [1., 0., .1]]):
            m.observe(pose)
            result = m.predict(PLAN)
            assert result['index'] == int(expected[i].argmax())
            assert result['probabilities'] == pytest.approx(expected[i].tolist())
        m.reset()
        assert m.latest is None


def test_training_weights_each_route_once_and_masks_missing_candidates():
    x = design(PLAN, trajectory([[0., 0., 0.], [1., 0., 1.]]), DISTANCE, 'distance')
    rows = [('a', x, torch.tensor([0, 1]), .5), ('a', x[:1], torch.tensor([0]), .5),
            ('b', x[:, :1], torch.tensor([0, 0]), 1.)]
    _, y, mask, weights = collate(rows)
    assert y.tolist() == [0, 1, 0, 0, 0] and mask.sum(-1).tolist() == [3, 3, 3, 5, 5]
    assert weights.tolist() == [.25, .25, .5, .5, .5]
    net = ProgressScorer('distance')
    for p in net.parameters():
        p.data.zero_()
    loss, hits, total = forward(net, rows)
    assert loss.item() == pytest.approx(math.log(3))
    assert total == 2 and hits == pytest.approx(1.75)


def test_automatic_progress_uses_word_offsets_instead_of_segment_ordinals():
    from scripts.eval.score_step_progress import suffix_metrics

    scores = suffix_metrics(10, [0, 4, 4, 8], [0, 5, 3, 8])
    assert scores['correct'].tolist() == [True, False, False, True]
    assert scores['suffix_iou'].tolist() == pytest.approx([1., 5/6, 6/7, 1.])
    assert np.flatnonzero(scores['skips']).tolist() == [1]
    assert np.flatnonzero(scores['behind']).tolist() == [2]
    assert np.flatnonzero(scores['backward']).tolist() == [2]
    for positions in ([-1], [10], [0, 0]):
        with pytest.raises(ValueError):
            suffix_metrics(10, [0], positions)


def test_progress_report_averages_instructions_then_routes_and_pairs_whole_scenes():
    from scripts.eval.score_step_progress import METHODS, METRICS, report

    def row(scene, route, correct):
        values = {name: {m: (correct if name == 'history' else 0.) for m in METRICS} for name in METHODS}
        return dict(scene=scene, route=route, automatic=dict(all=values))

    rows = [row('a', 0, 1), row('a', 0, 0), row('a', 1, 1), row('b', 1, 0)]
    data = report(rows, 'automatic', 'all', draws=500)
    assert data['routes'] == 3 and data['instructions'] == 4
    pair = data['paired']['history_minus_distance']['correct']
    assert pair['delta'] == data['means']['history']['correct'] == .5
    assert pair['ci95'] == [0., .75]
    assert 'ce' not in data['means']['history']
