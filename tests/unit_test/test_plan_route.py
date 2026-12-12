from types import SimpleNamespace

import pytest

from scripts.eval.plan_route import attempts, infer


def test_only_completed_local_attempts_are_accepted():
    row = dict(step='Exit the room.', outcome='stop')
    assert attempts([row]) == [row]
    for bad in ({}, [row] * 9, [dict(row, outcome='done')], [dict(row, step='NEXT\n')],
                [dict(row, step='STOP')], [dict(row, distance=1.)], [dict(row, step='')]):
        with pytest.raises(ValueError):
            attempts(bad)
    with pytest.raises(ValueError, match='starting view'):
        infer(None, None, 'Exit.', None, [row], outline_adapter='outline.pt')


def test_predict_both_without_executing_a_motion(monkeypatch):
    from internnav.model.utils import goal_planner, route_outline
    from internnav.model.utils.goal_lora import GoalLoRA

    calls = []

    def load(cls, model, name):
        calls.append((cls.checkpoint_format, name))
        return SimpleNamespace(targets=[], branches={})

    monkeypatch.setattr(GoalLoRA, 'load', classmethod(load))
    monkeypatch.setattr(goal_planner, 'encode_goal', lambda *args: {})
    monkeypatch.setattr(goal_planner, 'generate_decision', lambda *args: 'NEXT Exit.')
    monkeypatch.setattr(route_outline, 'encode_outline', lambda *args: {})
    monkeypatch.setattr(route_outline, 'decode_outlines', lambda *args: ['["Exit.","Turn left."]'])
    result = infer(SimpleNamespace(device='cpu'), None, 'Exit and turn.', None, [],
                   adapter='full.pt', outline_adapter='outline.pt')
    assert result == dict(decision='NEXT Exit.', outline=['Exit.', 'Turn left.'])
    assert calls == [('internnav-goal-v1', 'full.pt'), ('internnav-outline-v1', 'outline.pt')]
    monkeypatch.setattr(route_outline, 'decode_outlines', lambda *args: ['["Exit.",'])
    with pytest.raises(ValueError):
        infer(SimpleNamespace(device='cpu'), None, 'Exit.', None, [], outline_adapter='outline.pt')
    result = infer(SimpleNamespace(device='cpu'), None, 'Exit.', None, [], outline_adapter='outline.pt',
                   boundaries=lambda goal, answer: [goal, answer])
    assert result == dict(outline_error=True, source=['Exit.', None])
