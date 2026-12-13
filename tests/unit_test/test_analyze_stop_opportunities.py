"""The final timeout position is observable to the evaluator alone."""
import pytest

from scripts.eval.analyze_stop_opportunities import MODES, audit, paired_row, summarize


def trace(status, distances, prompts):
    count = len(distances)-int(status == 'timeout')
    events = []
    for i in range(count):
        action = status if i+1 == count and status != 'timeout' else 'move_forward'
        info = {'queries': [dict(reply=prompts[i])]} if i in prompts else {}
        events.append(dict(action=action, index=i, info=info))
    return dict(events=events, distances=distances, part=1, task=dict(scene='s', route='a', radius=3.),
                stats=dict(status=status, success=status == 'done' and distances[-1] < 3,
                           oracle_success=min(distances) < 3))


@pytest.mark.parametrize('status,key', [('done', 'done'), ('blocked', 'blocked'),
                                        ('timeout', 'timeout'), ('invalid_plan', 'other')])
def test_boundary_is_outside(status, key):
    values, details = audit(trace(status, [4., 3.], {0: '→', 1: 'STOP'}))
    assert values['never_'+key] and details['outcome'] == 'never'
    assert values['false_stop'] == (status == 'done')


def test_final_position_after_last_action():
    values, details = audit(trace('timeout', [3.1, 3., 2.9], {1: '10 80'}))
    assert values['visit_only'] and values['terminal_only']
    assert details['entry_type'] == 'after_budget' and details['first_entry'] == 2
    assert details['first_request'] is None


def test_transient_and_driver_reasons():
    log = trace('done', [3.1, 2.9, 3.1], {0: '↓', 2: 'STOP'})
    values, details = audit(log)
    assert values['false_stop'] and values['visit_only'] and not values['queried_miss']
    assert details['entry_type'] == 'queued'
    log['events'][1]['info']['continuations'] = [dict(source=0)]
    assert audit(log)[1]['entry_type'] == 'tracking'
    assert audit(trace('blocked', [3.1, 2.9], {0: '→'}))[1]['entry_type'] == 'blocked'


def test_first_request_after_entry_then_stopped_outside():
    log = trace('done', [3.1, 2.9, 2.8, 3.1], {0: '→', 2: '↓', 3: 'STOP'})
    log['events'][2]['info']['queries'][0]['down_replies'] = ['↓', '10 50']
    values, details = audit(log)
    assert values['queried_miss'] and values['false_stop']
    assert details['first_proposal'] == 'pixel' and details['stop_proposal'] == 'stop'
    assert details['first_entry'] == 1 and details['first_request'] == 2
    assert details['requests_inside'] == 1 and not values['first_queried']


def test_malformed_trace():
    log = trace('done', [3.1, 2.9], {0: '→'})
    with pytest.raises(ValueError, match='terminal'):
        audit(log)
    log['events'][-1]['info'] = {'queries': [{'reply': 'STOP'}]*2}
    with pytest.raises(ValueError, match='one direct'):
        audit(log)
    log['events'][1]['index'] += 1
    with pytest.raises(ValueError, match='pre-action'):
        audit(log)


def test_paired_conservation_and_example_ordering():
    positive = trace('done', [3.1, 2.9], {0: '→', 1: 'STOP!'})
    negative = trace('timeout', [3.1, 2.9], {0: '→'})
    rows = []
    for uid in ('u1', 'u2', 'u3'):
        row = paired_row({MODES[0]: {uid: negative}, MODES[1]: {uid: positive}}, uid)
        row['route'] = uid
        rows.append(row)
    report = summarize(rows, 1)
    d = report['paired']['difference']
    assert d['success'] == d['visited']-d['visit_only']-d['queried_miss'] == 1.
    assert report['review']['01']['count'] == 3 and len(report['review']['01']['examples']) == 2
    assert report['review'] == summarize(rows[::-1], 1)['review']
