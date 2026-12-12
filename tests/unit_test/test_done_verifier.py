from types import SimpleNamespace

import numpy as np
import pytest
import torch

from internnav.model.utils import goal_planner as gp


@pytest.mark.parametrize('text, enabled, margins, expected', [
    ('NEXT Leave.', True, [], 'NEXT Leave.'),
    ('DONE', False, [], 'DONE'),
    ('DONE', True, [1.0, 1.0], 'BLOCKED'),
    ('DONE', True, [3.0, 2.0], 'DONE'),
    ('DONE', True, [float('nan'), 1.0], 'BLOCKED'),
])
def test_gray_control_abstains_instead_of_continuing(monkeypatch, text, enabled, margins, expected):
    prompts = []
    answers = iter(margins)

    def fake_encode(processor, goal, history, image, device):
        prompts.append((goal, history.copy(), image.getpixel((0, 0))))
        return {}

    monkeypatch.setattr(gp, 'encode_goal', fake_encode)
    monkeypatch.setattr(gp, 'generate_decision', lambda *a: text)
    monkeypatch.setattr(gp, 'completion_evidence', lambda *a: next(answers))
    planner = gp.GoalPlanner.__new__(gp.GoalPlanner)
    planner.model = SimpleNamespace(device='cpu')
    planner.processor = planner.adapter = None
    planner.verify_done = enabled
    history = [dict(step='Go ahead', outcome='stop')]
    assert planner('Find door', history, np.zeros((10, 10, 3), np.uint8)) == expected
    assert len(prompts) == (2 if margins else 1)
    if margins:
        assert prompts[0][:2] == prompts[1][:2] and prompts[1][2] == (128,)*3
        assert planner.last_evidence['confirmed'] == (expected == 'DONE')


def test_log_odds_at_last_position():
    processor = SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda s, **kw: [int(s == 'DONE')]))
    def model(**kwargs):
        assert kwargs['logits_to_keep'] == 1
        return SimpleNamespace(logits=torch.tensor([[[3., 5., 9.]]]))
    assert gp.completion_evidence(model, processor, {}) == 2.

def test_previous_view_uses_attempt_start_and_resets_per_goal(monkeypatch):
    answers = iter(['NEXT Exit.', 'NEXT Exit.', 'DONE', 'DONE', 'DONE'])
    frames = []

    def fake_encode(processor, goal, history, image, device):
        frames.append((goal, history.copy(), image.getpixel((0, 0))[0]))
        return {'value': frames[-1][2]}

    monkeypatch.setattr(gp, 'encode_goal', fake_encode)
    monkeypatch.setattr(gp, 'generate_decision', lambda *a: next(answers))
    monkeypatch.setattr(gp, 'completion_evidence', lambda model, processor, batch: batch['value'])
    planner = gp.GoalPlanner.__new__(gp.GoalPlanner)
    planner.model = SimpleNamespace(device='cpu')
    planner.processor = planner.adapter = None
    planner.verify_done = planner.previous_control = True
    a, b = [gp.GoalTask(name, dict(goal='Find a sink')) for name in ('a', 'b')]
    rgb = np.full((5, 5, 3), 20, np.uint8)
    a.plan(planner, rgb, clock=lambda: 0.)
    rgb[:] = 40
    b.plan(planner, rgb, clock=lambda: 0.)
    rgb[:] = 30
    for task in (a, b):
        task.update(1., stopped=True)
        task.plan(planner, rgb, clock=lambda: 2.)
    assert [entry[-1] for entry in frames] == [20, 40, 30, 20, 30, 40]
    assert frames[2][:2] == frames[3][:2]
    assert a.status == 'declared_done' and b.status == 'blocked'
    assert a.completion_checks[0]['previous'] == 20.
    b.reset(4.)
    b.plan(planner, rgb, clock=lambda: 4.)
    assert b.status == 'declared_done' and b.completion_checks[0]['available'] is False
    assert len(frames) == 7
