import numpy as np
import pytest

from internnav.model.utils.route_outline import InvalidOutline
from internnav.model.utils.step_progress import ProgressScorer, StepTracker
from internnav.model.utils.step_stop import MODES, VERSION, StepFeatures, StepStop, observations
from internnav.model.utils.step_types import KINDS
from scripts.eval.score_step_stop import measure, summarize

TEXT = 'Turn right. Walk past a chair. Wait by the sofa.'
GO = ('move_forward', .25, False)


def inputs():
    def refuse(text):
        raise InvalidOutline('Deliberate rejection')
    tracker = StepTracker('history', [ProgressScorer('history')], dict.fromkeys(KINDS, 2.))
    return StepFeatures(tracker, {'context': lambda t: t.strip('.').split('. '), 'adapt': refuse})


def policy(features):
    models = {}
    for mode, x in observations(TEXT, [], features)[1].items():
        n = x.shape[1]
        models[mode] = dict(mean=[0.]*n, scale=[1.]*n, weights=[[0., 0.]]*n, bias=[2., -2.])
    return dict(version=VERSION, models=models, choices={m: dict(threshold=None) for m in MODES})


def test_uses_no_future_and_falls_back_to_full_instruction():
    f = inputs()
    assert f.split(TEXT, 'adapt') == ((TEXT,), True)
    moves = [GO, ('turn_left', 0., False), GO, ('move_forward', 0., True), ('turn_right', 0., False)]
    a, b = observations(TEXT, moves, f)
    c, d = observations(TEXT, moves+[GO]*10, f)
    assert np.allclose(a, c[:6])
    for k in b:
        np.testing.assert_allclose(b[k], d[k][:6], atol=1.e-6)
        assert np.isfinite(b[k]).all()
    assert np.allclose(b['adapt'][:, -2], 0)
    assert np.allclose(b['adapt'][:, -1], 1)
    assert not np.array_equal(b['adapt'], b['context'])
    with pytest.raises(ValueError):
        f.split(TEXT, 'other')


def test_guard_and_restart():
    f = inputs()
    card = policy(f)
    gate = StepStop(TEXT, f, 'context', card)
    other = StepStop(TEXT, f, 'adapt', card, tuned=True)
    for _ in range(8):
        assert not gate.decide()['stop']
        gate.after(*GO)
        other.after(*GO)
    assert gate.decide()['stop'] and not other.decide()['stop']
    assert not StepStop(TEXT, f, 'context', card).decide()['stop']


def test_every_decision_and_equal_multiplicity():
    f = inputs()
    events = [dict(index=i, action=GO[0], moved_m=GO[1], collided=False) for i in range(10)]
    events.append(dict(index=10, action='done'))
    stats = dict(success=False, false_stop=False, strict_1m=False, spl=0., ne_m=2.5,
                 path_m=2.5, oracle_success=True)
    row = dict(uid='a/1', part=1, stats=stats, task=dict(instruction=TEXT, radius=3., scene='a', route='b'),
               events=events, distances=[4.75-.25*i for i in range(11)])
    combined = StepFeatures(f.tracker, {**f.planners, 'action': lambda t: [t]})
    extra = policy(combined)
    extra['choices']['action'] = dict(threshold=.1)
    full = measure(row, combined, extra)
    stats = summarize([full], 1)
    assert stats['decisions'] == 33 and stats['fallback']['action'] == 0
    assert 'action_minus_adapt' in stats['paired']
    v = measure(row, f, policy(f))
    for name in v['scores']:
        assert full['scores'][name] == v['scores'][name]
    with pytest.raises(ValueError):
        StepStop(TEXT, f, 'action', extra)
    with pytest.raises(ValueError):
        StepFeatures(f.tracker, {'unknown': lambda t: [t]})
    assert v['plans']['adapt']['fallback']
    assert v['cuts']['context'] == 8 and v['cuts']['adapt_tuned'] is None
    assert v['scores']['context']['saves'] == 1
    s = summarize([v], 1)
    assert s['decisions'] == 22 and s['paired']['context_minus_original']['gained'] == 1
    with pytest.raises(ValueError):
        summarize([v], 2)
