from types import SimpleNamespace

import pytest

from internnav.model.utils.early_stop import EarlyStop, MotionPrefix, StopBeforeQuery
from internnav.model.utils.joint_stop import JointGate, JointStop
from scripts.eval.interactive_vln import Observation
from scripts.eval.replay_early_stop import Tape
from scripts.eval.run_live_stop import selected, wrapper
from scripts.eval.score_joint_stop import first_event, summarize
from scripts.eval.score_live_stop import verify_gate


def card(learn=False):
    n = len(MotionPrefix('go').inputs('history'))
    network = dict(mean=[0.]*n, scale=[1.]*n, weights=[[0., 0.]]*n, bias=[3., -3.] if learn else [0., 0.])
    return dict(version=1, models=dict(history=network), choices=dict(history_gain=dict(threshold=.15)))


@pytest.mark.parametrize('learn', [False, True])
def test_joint_cannot_consume_the_action_it_preempts(learn):
    steps = ['move_forward']*8 + ([] if learn else ['turn_right', 'turn_left']*12)
    observed = []
    for cls, gate in [(JointStop, StopBeforeQuery), (wrapper(True), wrapper())]:
        policy = cls(gate(Tape(steps), card(learn)))
        policy.reset('go', 42)
        events = []
        for i in range(len(steps)+1):
            obs = Observation(None, (0., 0., 0.), i, False, .25 if 0 < i <= 8 else 0.)
            action, info = policy.act(obs, None)
            assert action == ('done' if i == len(steps) else steps[i])
            events.append(dict(index=i, action=action, info=info, collided=False,
                               moved_m=.25 if i < 8 else 0.))
        assert policy.base.read == policy.cut == len(steps)
        record = dict(task=dict(instruction='go'), events=events)
        assert verify_gate(record, card(learn), joint=True) == policy.cut
        assert first_event('go', events, card(learn)) == (policy.cut, 'history_gain' if learn else 'spin')
        observed.append(events)
    assert observed[0] == observed[1]


def test_attempted_forward_resets_spin_and_stalled_moves_do_not_increase_distance():
    gate = JointGate(EarlyStop('go', card()))
    for _ in range(9):
        gate.after('move_forward', 0., True)
    for _ in range(28):
        gate.after('turn_left', 0., False)
    assert not gate.decide()['stop']
    for _ in range(8):
        gate.after('move_forward', .25, False)
    for _ in range(23):
        gate.after('turn_left', 0., False)
    assert not gate.decide()['stop']
    gate.after('move_forward', 0., True)
    gate.after('turn_right', 0., False)
    assert not gate.decide()['stop']
    with pytest.raises(ValueError):
        JointGate(EarlyStop('go', card(), key='fixed'))


def test_part_three_is_matched_without_including_other_phrasings():
    tasks = [(p, i, SimpleNamespace(uid=f'{p}_{i}', scene='one')) for p in (1, 2, 3) for i in range(10)]
    sample, remaining = selected(tasks, 3)
    assert len(sample) == 6 and len(remaining) == 4 and all(p == 3 for p, _, _ in sample+remaining)
    assert selected(tasks[::-1], 3) == (sample, remaining)
    with pytest.raises(ValueError):
        summarize([], (3,))
