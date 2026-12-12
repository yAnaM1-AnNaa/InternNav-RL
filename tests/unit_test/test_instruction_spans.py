import json
import math

import pytest

from internnav.model.utils.instruction_spans import BoundaryModel, attach_end_verbs, partition, project
from scripts.eval.source_retention import retention
from scripts.train.outline_examples import outline_examples, source_targets


def model(**params):
    base = dict(format=BoundaryModel.FORMAT, intercept=-.4, threshold=.5, weights={'word0=turn': .8})
    return BoundaryModel({**base, **params})


def test_partition_preserves_all_source_characters_and_connectors():
    text = '  Move 2.5 m.\r\nAnd then turn right,  stop at the door.  '
    data = model()(text)
    assert data['cuts'] == [4] and not data['used_outline']
    assert data['spans'][1]['text'].startswith('And then turn')
    assert ''.join(row['text'] for row in data['spans']) == text
    assert all(s['text'] == text[s['start']:s['end']] for s in data['spans'])
    for cuts in [[0], [4, 1], [2, 2], [110], [None], [True]]:
        with pytest.raises(ValueError, match='ordered'):
            partition(text, cuts)


def test_outline_votes_and_missing_boundaries():
    x = model()
    goal = 'Go through door then turn left and wait here.'
    steps = ['Go through door then turn left.', 'Wait here.']
    assert x(goal)['cuts'] == [3]
    result = x(goal, steps)
    assert result['used_outline'] and result['cuts'] == [5]
    assert result['spans'][1]['text'] == 'and wait here.'
    assert x(goal, ['Go.', 'Navigate kitchen.']) == x(goal)
    assert x(goal, []) == x(goal)
    assert x(goal, ['Go.']*7) == x(goal)
    assert model(intercept=1.)('a b c d e f g h')['cuts'] == [1, 2, 3, 4, 5]
    for bad in ('<|end|>', '', '\x00', 'hello'*300):
        with pytest.raises(ValueError):
            x(bad)
    for bad in (dict(intercept=math.inf), dict(weights={'x': math.nan}), dict(threshold=0)):
        with pytest.raises(ValueError):
            model(**bad)


def test_reattach_terminal_verb_only_when_unambiguous():
    goal = 'Exit and wait next to the counter.'
    steps = ['Exit.', 'Go next to the counter.']
    assert project(goal, steps) == [2]
    assert attach_end_verbs(goal, [2]) == [1]
    assert source_targets(goal, steps) == ['Exit', 'and wait next to the counter.']
    assert attach_end_verbs('Wait next to the chairs.', [1]) == [1]
    assert attach_end_verbs('Go and wait. Walk then stop.', [2]) == [2]
    assert attach_end_verbs('Go and wait then turn right.', [2]) == [2]
    with pytest.raises(ValueError, match='Missing'):
        source_targets(goal, ['Exit.', 'Enter kitchen.'])
    assert retention(goal, steps)['end_lost'] == 1
    assert retention(goal, source_targets(goal, steps))['verbatim_words'] == 1
    assert retention('Go straight and turn left.', ['Go right.'])['direction_changed'] == 1


def test_only_outline_supervision_changes(tmp_path):
    episode = dict(goal='Go forward and wait by the bench.', steps=[
        dict(target='NEXT Go forward.', outcome='stop', image='0.png'),
        dict(target='NEXT Go by the bench.', outcome='stop', image='6.png'),
        dict(target='DONE', image='10.png')])
    path = tmp_path/'train.jsonl'
    path.write_text(json.dumps(episode), encoding='utf8')
    old, = outline_examples(path)
    new, = outline_examples(path, source_spans=True)
    assert new == old._replace(target=new.target)
    assert json.loads(new.target) == ['Go forward', 'and wait by the bench.']
    assert json.loads(old.target) == ['Go forward.', 'Go by the bench.']


def test_source_report_compares_both_checkpoints_against_both_references():
    from scripts.eval.source_retention import evaluate

    goal = 'Go forward and wait by the bench.'
    targets = ['NEXT Go forward.', 'NEXT Go by the bench.', 'DONE']
    task = dict(line=1, key=('A', '1', '2'), goal=goal, targets=targets, splits=[3])
    pred = [dict(mode='self_history', episode_line=1, episode_id='2', scene_id='A', route_id='1',
                 step_index=i, expected=t, generated=t, input_goal=goal) for i, t in enumerate(targets)]
    old = json.dumps(['Go forward.', 'Go by the bench.'])
    new = json.dumps(['Go forward', 'and wait by the bench.'])
    plan = dict(line=1, scene='A', route='1', reference=targets, instruction=goal, answers=dict(rgb=old, gray=old))
    source = dict(plan, answers=dict(rgb=new, gray='bad'))
    results = evaluate([task], model(), pred, [plan], replacement=[source], replicates=0)
    assert results['adjusted'] == 1
    assert results['counts']['outline']['end_lost'] == 1 and results['counts']['trained']['end_lost'] == 0
    assert results['route_macro']['trained']['source_exact'] == 1
    assert results['route_macro']['trained']['exact_route'] == 0
    assert results['paired']['trained_minus_outline']['end_loss']['delta'] == -1
    assert results['counts']['trained_gray']['invalid'] == 1
    with pytest.raises(ValueError, match='all original'):
        evaluate([task], model(), pred, [plan], replacement=[], replicates=0)
    with pytest.raises(ValueError, match='different inputs'):
        evaluate([task], model(), pred, [plan], replacement=[dict(source, instruction='Right.')], replicates=0)


def test_outline_runtime_revalidates_source_and_rejects_invalid_generation():
    from internnav.model.utils.route_outline import InvalidOutline, OutlinePlanner

    obj = OutlinePlanner.__new__(OutlinePlanner)
    text = 'Turn right then wait next to the counter.'
    generated = '["Turn right.", "Go next to the counter."]'
    obj.boundaries = None
    assert obj.validate(text, generated) == json.loads(generated)
    obj.boundaries = model()
    assert obj.validate(text, generated) == ['Turn right', 'then wait next to the counter.']
    for instruction, raw in [(text, 'invalid'), ('Walk <danger>.', generated), ('exit '*60, '["Go."]')]:
        with pytest.raises(InvalidOutline):
            obj.validate(instruction, raw)
