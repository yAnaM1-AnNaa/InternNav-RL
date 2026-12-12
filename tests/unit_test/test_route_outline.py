import json
from types import SimpleNamespace

import pytest
import torch

from scripts.eval.outline_diagnostics import commands, decode, evaluate
from internnav.model.utils.goal_planner import GoalTask
from internnav.model.utils.route_outline import InvalidOutline


def test_outline_execution_is_local_to_each_task_and_requires_explicit_stops():
    calls = []

    def outline(goal, rgb):
        calls.append((goal, rgb))
        return [goal, 'Stop at the window.']

    planner = SimpleNamespace(uses_outline=True, outline=outline)
    a, b = [GoalTask('simulation', dict(goal=g, step_time=8), mode='closed_loop')
            for g in ('Exit room.', 'Go right.')]
    for i, task in enumerate((a, b)):
        task.plan(planner, i, clock=lambda: 0)
        assert task.active == task.goal
    assert a.update(2, stopped=True)
    a.plan(planner, 10, clock=lambda: 3)
    assert a.active == 'Stop at the window.' and not a.completed
    assert a.update(4, stopped=True)
    a.plan(planner, 11, clock=lambda: 5)
    assert a.status == 'declared_done' and a.report()['outline'] == ['Exit room.', 'Stop at the window.']
    assert b.update(8)
    b.plan(planner, 12, clock=lambda: 9)
    assert b.status == 'blocked' and b.history[0]['outcome'] == 'step_timeout'
    assert calls == [('Exit room.', 0), ('Go right.', 1)]
    a.reset(50)
    assert a.outline is None
    a.plan(planner, 30, clock=lambda: 51)
    assert calls[-1] == ('Exit room.', 30)


@pytest.mark.parametrize('arm', ['outline', 'rewrite'])
def test_outline_navigation_and_invalid_format(arm):
    from scripts.eval.interactive_policy import Hierarchy
    from scripts.eval.interactive_vln import Observation
    instructions = []

    def move(obs, text, view, info):
        instructions.append(text)
        return 'stop'

    def bad(goal, rgb):
        raise InvalidOutline('Fail early')

    nav = SimpleNamespace(reset=lambda seed: None, new_step=lambda: None, move=move)
    planner = SimpleNamespace(uses_outline=True, outline=lambda goal, rgb: ['Turn right.', 'Go upstairs.'])
    policy = Hierarchy(nav, arm, planner)
    obs = Observation(None, (0., 0., 0.), 0, False, 0.)
    policy.reset('Visit the library.', 42)
    action, info = policy.act(obs, None)
    assert action == 'done' and info['outline'] == ['Turn right.', 'Go upstairs.']
    assert instructions == (['Turn right.', 'Go upstairs.'] if arm == 'outline' else ['Turn right. Go upstairs.'])
    planner.outline = bad
    policy.reset('Visit the library.', 42)
    action, info = policy.act(obs, None)
    assert action == 'invalid_plan' and info['outline_error']


def test_outline_end_is_format_success_not_endpoint_success():
    rows = [
        dict(line=i, instruction='Turn left and go.', scene='a', route=str(i),
             reference=['NEXT Turn left.', 'NEXT Go.', 'DONE'],
             answers=dict(gray='not a list', rgb=json.dumps(['Turn left.', 'Go.'])))
        for i in (1, 2)
    ]
    controls = [dict(mode='self_history', step_index=j, episode_line=r['line'], scene_id='a',
                     route_id=r['route'], expected=action, generated=action, input_goal=r['instruction'])
                for r in rows for j, action in enumerate(r['reference'])]
    result = evaluate(rows, stepwise=controls)
    assert result['routes'] == 2 and result['instructions'] == 2
    assert result['exact_counts'] == dict(sentence=0, stepwise=2, gray=0, rgb=2)
    assert result['route_macro']['gray']['other_end'] == 1
    assert commands('["Turn left.", ""]') == ['INVALID']
    controls[1]['route_id'] = '3'
    with pytest.raises(ValueError, match='Mismatched'):
        evaluate(rows, stepwise=controls)
    with pytest.raises(ValueError, match='duplicate'):
        evaluate(rows*2)


def test_outline_decode_uses_left_padding_and_strips_the_whole_prompt():
    def generate(input_ids, attention_mask, **kwargs):
        assert input_ids.tolist() == [[99, 2], [1, 2]]
        assert attention_mask.tolist() == [[0, 1], [1, 1]]
        assert not kwargs['do_sample'] and kwargs['max_new_tokens'] > 1
        return torch.cat([input_ids, torch.tensor([[4], [5]])], dim=1)

    processor = SimpleNamespace(tokenizer=SimpleNamespace(
        pad_token_id=99, batch_decode=lambda x, **kw: x.tolist()))
    model = SimpleNamespace(config=None, generate=generate, device='cpu')
    rows = [dict(input_ids=torch.tensor([ids]), attention_mask=torch.ones((1, len(ids))),
                 pixel_values=torch.zeros(1, 1), image_grid_thw=torch.zeros(1, 3))
            for ids in ([2], [1, 2])]
    assert decode(model, processor, rows) == [[4], [5]]
