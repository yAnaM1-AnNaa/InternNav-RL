from copy import deepcopy
from types import SimpleNamespace

import pytest

from internnav.model.utils.early_stop import EarlyStop, MotionPrefix
from scripts.eval.interactive_vln import score
from scripts.eval.run_live_stop import selected, wrapper
from scripts.eval.score_live_stop import compare, verify_gate


def test_outcome_blind_and_full_selection():
    data = []
    for scene, count in [('s', 21), ('t', 2)]:
        for i in range(count):
            task = SimpleNamespace(scene=scene, uid=f'{scene}/{i}')
            data.extend([(1, i+1, task), (2, i+1, task)])
    panel, remaining = selected(data)
    assert (len(panel), len(remaining)) == (8, 15)
    assert selected(data[::-1]) == (panel, remaining)
    assert all(part == 1 for part, _, _ in panel+remaining)
    assert wrapper().__name__ == 'StopBeforeQuery'


def example():
    d = len(MotionPrefix('walk').inputs('history'))
    model = dict(mean=[0]*d, scale=[1]*d, weights=[[0., 0.]]*d, bias=[4., -4.])
    card = dict(version=1, models=dict(history=model), choices=dict(history_gain=dict(threshold=.15)))
    row = dict(task=dict(instruction='walk', radius=3.), seed=42,
               distances=[4.-i*.25 for i in range(10)], events=[
                   dict(index=i, action='move_forward', moved_m=.25, collided=False, info={})
                   for i in range(9)]+[dict(index=9, action='done', info={})])
    row['stats'] = score(row['distances'], 2.25, 'done', 3.)
    live = deepcopy(row)
    agent = EarlyStop('walk', card)
    live['events'] = live['events'][:8]+[dict(index=8, action='done', info={})]
    live['distances'] = live['distances'][:9]
    live['stats'] = score(live['distances'], 2., 'done', 3.)
    for e in live['events']:
        e['info']['early_stop'] = agent.decide()
        if e['action'] != 'done':
            agent.after(e['action'], e['moved_m'], e['collided'])
    return row, live, card


def test_reproduced_prefix_and_changed_query():
    a, b, card = example()
    result = compare(a, b, card)
    assert result['match'] and result['inferred'] == 8
    assert result['first_action_difference'] is None and result['first_query_difference'] is None
    b['events'][2]['info']['queries'] = [dict(reply='↑', frames=[0])]
    assert compare(a, b, card)['first_query_difference'] == 2
    a['events'][2]['action'] = 'turn_right'
    assert compare(a, b, card)['first_action_difference'] == 2
    b['events'][-1]['info']['queries'] = [dict(reply='STOP', frames=[0])]
    with pytest.raises(ValueError, match='precede'):
        verify_gate(b, card)
