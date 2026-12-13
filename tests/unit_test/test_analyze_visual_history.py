from copy import deepcopy
import math

import numpy as np
import pytest

from scripts.eval.analyze_visual_history import compare, coverage, inspect, summarize
from scripts.eval.score_route_panel import MODES


def example():
    # A common tilt response at the first pose. The second query can retrieve the upright start as well.
    events = [dict(index=i, pose=(float(i), 0., 0.), action='move_forward', info={}) for i in range(6)]
    events[0]['info']['queries'] = [dict(frames=[0], instruction='go', reply='↓', down_replies=['11 25'])]
    events[4]['info']['queries'] = [dict(frames=[1, 2, 3, 4, 5], instruction='go', reply='↑')]
    events[-1]['action'] = 'done'
    base = dict(arm='bounded', task=dict(scene='s', route='a', instruction='go'), uid='s/1',
                seed=17, events=events, stats={'success': True}, part=1)
    other = deepcopy(base)
    other['arm'] = 'coverage_start'
    other['events'][4]['info']['queries'][0].update(frames=list(range(6)), reply='→')
    other['events'][4]['action'] = 'turn_right'
    other['events'][-1]['pose'] = (4., 0., .26)
    other['stats']['success'] = False
    return dict(zip(MODES, [base, other], strict=True))


def test_memory_looks_only_at_eligible_history_and_breaks_at_divergence():
    arms = example()
    row = compare(arms)
    assert row['first'] == dict(frames=4, text=4, action=4)
    assert row['counts']['unexplained'] == 0 and row['counts']['joint_queries'] == 2
    result = summarize([row])
    values = result['stats']['aligned']['start']
    assert values['difference'] == 1 and values['ci95'] is None
    assert result['stats']['aligned']['coverage']['difference'] == 0
    assert inspect(arms['bounded'])[4]['keys'][0] == (0, 1)
    assert inspect(arms['coverage_start'])[4]['keys'][0] == (0, 0)


def test_divergence_before_history_change_is_flagged_and_pose_drift_fails():
    arms = example()
    e = arms['coverage_start']['events']
    e[0]['info']['queries'][0]['down_replies'] = ['12 25']
    row = compare(arms)
    assert summarize([row])['anomalies'] == ['s/1']
    e[2]['pose'] = (3., 0., 0.)
    with pytest.raises(ValueError):
        compare(arms)


def test_pose_coverage_uses_wrapped_yaw_and_position():
    poses = np.array([[0., 0., -math.pi], [1., 0., math.pi], [0., 0., 0.], [1.001, 0., -math.pi]])
    assert list(coverage(poses, [0])) == [True, True, False, False]
    assert not coverage(poses, []).any()
