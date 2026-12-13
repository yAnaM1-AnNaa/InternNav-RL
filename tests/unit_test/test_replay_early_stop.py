import pytest

from internnav.model.utils.early_stop import MotionPrefix, StopBeforeQuery
from scripts.eval.interactive_vln import Observation
from scripts.eval.replay_early_stop import Tape, compare


def card():
    d = len(MotionPrefix('instruction').inputs('history'))
    model = dict(mean=[0]*d, scale=[1]*d, weights=[[0., 0.]]*d, bias=[4., -4.])
    return dict(version=1, models=dict(history=model), choices=dict(history_gain=dict(threshold=.15)))


def test_does_not_consume_at_trigger():
    # Exactly eight movements are available. Peeking before the override raises.
    wrap = StopBeforeQuery(Tape(['move_forward']*8), card())
    wrap.reset('walk to the shelf', 12)
    for i in range(9):
        obs = Observation(None, (1., 1., -1.), i, False, .25 if i else 0.)
        command, extra = wrap.act(obs, None)
        assert command == ('done' if i == 8 else 'move_forward')
        assert extra['early_stop']['stop'] == (i == 8)
    assert wrap.cut == 8 and wrap.base.read == 8
    with pytest.raises(ValueError):
        wrap.act(obs, None)


def test_stall_does_not_add_distance():
    wrap = StopBeforeQuery(Tape(['move_forward']*8+['blocked']), card())
    wrap.reset('walk to the shelf', 42)
    for i in range(9):
        obs = Observation(None, (0., 0., 0.), i, i == 8, .25 if 0 < i < 8 else 0.)
        command, extra = wrap.act(obs, None)
    assert command == 'blocked' and wrap.cut is None
    assert wrap.gate.stalls == 1 and wrap.gate.meters[-1] == 1.75


def test_compare_checks_actions_and_outcomes():
    base = dict(uid='a', events=[dict(action='done')], positions=[[0, 0, 0]], distances=[2.9])
    stats = dict(success=True, false_stop=False, spl=1., ne_m=2.9, path_m=0., strict_1m=False,
                 oracle_success=True)
    estimate = dict(uid='a', cuts=dict(history_gain=None), scores=dict(history_gain=stats))
    actual = dict(base, stats=dict(stats, status='done'))
    result = compare(base, estimate, actual, None, 1)
    assert result['success'] and result['geodesic_error'] == 0.
    with pytest.raises(ValueError, match='Simulator replay'):
        compare(base, estimate, dict(actual, distances=[3.01]), None, 1)
    with pytest.raises(ValueError, match='Action prefix'):
        compare(base, estimate, dict(actual, events=[dict(action='blocked')]), None, 1)
    with pytest.raises(ValueError, match='Decision differs'):
        compare(base, estimate, actual, None, 0)
