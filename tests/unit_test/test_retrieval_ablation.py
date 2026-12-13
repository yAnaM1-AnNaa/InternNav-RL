from copy import deepcopy

import pytest

from scripts.eval.score_retrieval_ablation import diagnose, summarize_diagnostics


def pair():
    events = [dict(index=i, pose=(float(i), 0., 0.), action='move_forward', info={}) for i in range(8)]
    for i in (0, 4, 6):
        frames = list(range(i+1)) if i < 6 else [0, 2, 3, 4, 5, 6]
        events[i]['info']['queries'] = [dict(frames=frames, instruction='Go.', reply='↑')]
    a = dict(arm='coverage', uid='x/1', seed=42, events=events, task=dict(instruction='Go.'),
             stats=dict(success=0))
    b = dict(deepcopy(a), arm='coverage_start')
    return a, b


def test_first_histories_can_change_before_the_anchor():
    a, b = pair()
    a['events'][6]['info']['queries'][0]['frames'][0] = 1
    b['events'][6]['info']['queries'][0]['reply'] = '→'
    b['events'][6]['action'] = 'turn_right'
    b['events'][7]['pose'] = (4., 0., 0.)
    b['stats']['success'] = 1
    audit = diagnose(a, b)
    assert audit['common_eligible'] == audit['start_absent'] == audit['gained'] == 1
    assert audit['first'] == dict(frames=6, text=6, action=6)
    assert not audit['unexplained']
    tot = summarize_diagnostics([dict(uid='x/1', retrieval=audit)])
    assert not tot['anomalies'] and tot['counts']['eligible'] == 1
    b['events'][6]['info']['queries'][0]['frames'][0] = 1
    with pytest.raises(ValueError, match='retrieved start'):
        diagnose(a, b)


def test_an_anchor_excludes_late_start_priority_and_keeps_unexplained_differences():
    a, b = pair()
    for arm in (a, b):
        arm['events'][0]['info']['queries'][0]['reply'] = '10 22'
    assert diagnose(a, b)['common_eligible'] == 0
    a['events'][6]['info']['queries'][0]['frames'][1] = 1
    assert diagnose(a, b)['unexplained']
    a, b = pair()
    a['events'][4]['action'] = 'turn_right'
    assert diagnose(a, b)['unexplained']
    a['events'][4]['pose'] = (1., 3., 0.)
    with pytest.raises(ValueError, match='Pose mismatch'):
        diagnose(a, b)
