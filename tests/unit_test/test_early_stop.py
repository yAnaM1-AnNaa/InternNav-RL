import copy

import numpy as np
import pytest

from internnav.model.utils.early_stop import EarlyStop, MotionPrefix, SPECS, predict
from scripts.train.fit_early_stop import first, fit, sequence, supervision, tune


def route():
    events = [dict(index=i, action='move_forward', moved_m=.25, collided=False) for i in range(10)]
    events.append(dict(index=10, action='done'))
    return dict(task=dict(radius=3., instruction='Walk to the door and stop.'), events=events,
                distances=[5.-.25*i for i in range(11)], stats=dict(success=True))


@pytest.mark.parametrize('spec', SPECS)
def test_future_and_current_action_not_exposed(spec):
    row = route()
    meters, before = sequence(row)
    cutoff = 8
    assert meters[cutoff] == 2. and not supervision(row)[cutoff, 0]
    short = copy.deepcopy(row)
    short['events'] = short['events'][:cutoff+1]
    short['events'][-1] = dict(index=cutoff, action='blocked')
    short.pop('stats')
    short.pop('distances')
    np.testing.assert_array_equal(sequence(short)[1][spec], before[spec][:cutoff+1])
    altered = copy.deepcopy(row)
    altered['events'][cutoff].update(collided=True, moved_m=0.)
    altered['stats']['success'] = False
    altered['distances'] = [200.]*11
    after = sequence(altered)[1][spec]
    np.testing.assert_array_equal(after[:cutoff+1], before[spec][:cutoff+1])
    assert not np.array_equal(after[cutoff+1:], before[spec][cutoff+1:])


def test_first_valid_no_hindsight():
    meters = np.array([0., 1.99, 2., 4., 4.1])
    scores = np.array([1., .99, .15, .9, .1])
    assert first(meters, scores, .15) == 2
    assert first(meters, scores, .2) == 3
    assert first(meters, scores, None) is None
    assert first(meters, scores, .95) is None


def test_motion_and_stall_tracking():
    v = MotionPrefix('walk then turn')
    for i in range(24):
        v.after('turn_left', 0., False)
    assert v.spin == 24
    v.after('move_forward', .25, False)
    v.after('move_forward', 0., True)
    assert v.spin == 0 and v.stalls == 1
    assert v.positions[-1] == pytest.approx(.25)
    with pytest.raises(ValueError):
        v.after('done', 0., False)


def test_weight_each_trajectory_once_and_sequential_decisions():
    original = route()
    x = sequence(original)[1]['history']
    y = supervision(original)
    model = fit([x, x[:2]], [y, np.zeros((2, 2))])
    assert model['base'][1] == pytest.approx(.5)
    assert model['base'][0] == pytest.approx(1/11)
    offline = predict(model, x)
    card = dict(version=1, models=dict(history=model), choices=dict(history_gain=dict(threshold=.1)))
    net = EarlyStop(original['task']['instruction'], card)
    for i, event in enumerate(original['events']):
        current = net.decide()
        np.testing.assert_allclose([current['near'], current['finish']], offline[i])
        if i < 8:
            assert not current['stop']
        if event['action'] != 'done':
            net.after(event['action'], event['moved_m'], event['collided'])


def test_disable_on_tie():
    row = dict(meters=np.array([2.1]), scene='A', y=np.array([[1, 1]]), cv=dict(history=np.array([[.8, .1]])))
    _, best = tune([row], 'history', 'gain')
    assert best['threshold'] is None and best['calls'] == 0


def test_prefix_metrics_keep_actual_cost_and_all_harms():
    from scripts.eval.interactive_vln import score
    from scripts.eval.score_early_stop import metrics
    r = route()
    r['stats'] = score(r['distances'], 2.5, 'done', 3.)
    meters, _ = sequence(r)
    out = metrics(r, 8, meters)
    assert out['harm'] and out['false_stop'] and out['success'] == 0 and out['path_m'] == 2.
    assert metrics(r, 10, meters)['earlier'] == 0
    assert metrics(r, None, meters)['calls'] == 0
    with pytest.raises(ValueError):
        metrics(r, len(r['events']), meters)
    r['stats'] = score([*r['distances'], 3.4], 3.5, 'timeout', 3.)
    r['events'][-1]['action'] = 'move_forward'
    assert metrics(r, 10, meters)['saves'] == 1


def test_loss_uses_correct_classes():
    from scripts.eval.score_early_stop import losses
    y = np.array([[1., 0.], [0., 1.]])
    p = np.array([[.9, .4], [.1, .6]])
    data = losses(y, p)
    assert data['near']['bce'] == pytest.approx(-np.log(.9))
    assert data['finish']['brier'] == pytest.approx(.4**2)
