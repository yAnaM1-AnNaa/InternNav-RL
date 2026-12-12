"""Exercise the real goal state machine and HTTP/sim transition semantics with deterministic model doubles."""
import io
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from internnav.model.utils.goal_planner import GoalTask, decision
from scripts.realworld.http_internvla_server import create_app


def post(client, *, reset=False, value=15):
    files = {}
    for key, dtype in [('image', np.uint8), ('depth', np.uint16)]:
        buffer = io.BytesIO()
        Image.fromarray(np.full((8, 8), value, dtype=dtype)).save(buffer, format='PNG')
        buffer.seek(0)
        files[key] = (buffer, key + '.png')
    response = client.post('/eval_dual', data={
        **files, 'json': json.dumps({'reset': reset, 'path_key': 'scene-A-01', 'scene_id': 'A'})
    })
    assert response.status_code == 200
    return response.get_json()


def proposal(action, status):
    return SimpleNamespace(output_action=action, status=status, metrics={'status': status},
                           output_trajectory=np.array([[0., 0.], [.1, .2]]), output_pixel=None)


def test_loop_requires_a_new_view_and_rechecks_after_local_stop(tmp_path, monkeypatch):
    log = tmp_path / 'run.jsonl'
    monkeypatch.setenv('INTERNVL_EPISODE_LOG', str(log))
    task = GoalTask('target', {'goal': 'Go to the bathroom.'})
    planner = Mock(side_effect=['NEXT Exit the bedroom.', 'NEXT Turn left.', 'DONE'])
    agent = Mock()
    agent.step.side_effect = [proposal(None, 'trajectory'), proposal([0], 'stop'), proposal([0], 'stop')]
    client = create_app(agent, task, planner=planner).test_client()
    assert post(client, reset=True)['subtask'] == 'Exit the bedroom.'
    agent.step.assert_not_called()
    assert 'trajectory' in post(client)
    assert agent.step.call_args.args[3] == 'Exit the bedroom.'
    assert post(client) == {'discrete_action': [0]}
    agent.reset.assert_called_with(preserve_memory=True)
    assert post(client, value=42)['subtask'] == 'Turn left.'
    goal, history, rgb = planner.call_args.args
    assert goal == task.goal and rgb[0, 0, 0] == 42
    assert history == [{'step': 'Exit the bedroom.', 'outcome': 'stop'}]
    assert 'task_completed' not in post(client)
    result = post(client)
    assert result['goal_status'] == 'declared_done'
    assert post(client) == result
    row = json.loads(log.read_text())
    assert row['path_key'] == 'scene-A-01' and row['success'] is None
    assert [event['status'] for event in row['system_events']] == ['trajectory', 'stop', 'stop']
    assert len(row['planning_ms']) == 3


def test_repeated_blockage_replans_without_fake_stop():
    task = GoalTask('target', {'goal': 'Find an exit.'})
    planner = Mock(side_effect=['NEXT Cross the room.', 'BLOCKED'])
    agent = Mock()
    agent.step.return_value = proposal([-1], 'blocked')
    client = create_app(agent, task, planner=planner).test_client()
    post(client, reset=True)
    for _ in range(2):
        assert post(client)['status'] == 'blocked'
        assert not task.needs_plan
    post(client)
    assert task.needs_plan and task.history[0]['outcome'] == 'blocked'
    assert post(client)['goal_status'] == 'blocked'
    assert agent.step.call_count == 3


@pytest.mark.parametrize('answer', ['STOP', 'NEXT STOP', 'NEXT <image>', '', 'NEXT Go.\nDONE', None])
def test_invalid_text_is_never_executed(answer):
    with pytest.raises(ValueError):
        decision(answer)
    task = GoalTask('target', {'goal': 'Find an exit.'})
    task.plan(lambda *args: answer, None, clock=lambda: 1.)
    assert task.status == 'invalid_plan' and task.active is None


def test_step_deadline_loop_limit_and_independent_new_episode():
    task = GoalTask('target', {'goal': 'Find an exit.', 'step_time': 5, 'total_time': 60})
    for n in range(2):
        task.plan(lambda *args: 'NEXT Walk forward.', None, clock=lambda: 10 * n)
        assert task.update(10 * n + 5, stopped=True)
        assert task.history[-1]['outcome'] == 'step_timeout'
    task.plan(lambda *args: 'NEXT  walk   forward.', None, clock=lambda: 20)
    assert task.status == 'repeated_plan'
    task.reset(100)
    assert not task.history and task.needs_plan
    task.plan(lambda *args: 'NEXT Walk forward.', None, clock=iter((101, 160)).__next__)
    assert task.status == 'task_timeout' and task.active is None


def test_direct_control_receives_same_raw_goal_without_planner(monkeypatch):
    monkeypatch.setenv('INTERNVL_GOAL_MODE', 'direct')
    task = GoalTask('target', {'goal': 'Go to the bathroom.'})
    agent = Mock()
    agent.step.return_value = proposal([0], 'stop')
    client = create_app(agent, task).test_client()
    result = post(client, reset=True)
    assert agent.step.call_args.args[3] == task.goal
    assert result['goal_mode'] == 'direct' and result['planning_ms'] == []
    assert result['goal_status'] == 'declared_done'


def test_no_route_mixing_and_no_special_tokens():
    for config in ({'goal': 'bathroom', 'instructions': {'a': 'go'}}, {'goal': '<|image_pad|>'}):
        with pytest.raises(ValueError):
            GoalTask('target', config)


def test_simulator_holds_between_subtasks_and_only_stops_for_final_decision():
    from test_latent_scheduling import load_definition, Task
    import time

    source = 'internnav/evaluator/vln_distributed_evaluator.py'
    status = load_definition(source, 'runner_status_code')
    cls = load_definition(source, 'VLNDistributedEvaluator', {
        'DistributedEvaluator': object, 'EvalCfg': object, 'InstructionTask': Task,
        'runner_status_code': status, 'monotonic': time.monotonic, 'time': time.time, 'log': Mock(),
    })
    ev = cls.__new__(cls)
    ev.instruction_tasks = [None]
    ev.eval_config = SimpleNamespace(agent=SimpleNamespace(model_name='internvla_n1'))
    ev.runner_status = np.array([status.NORMAL])
    ev.robot_name, ev.robot_flash, ev.fake_obs = 'h1', True, {}
    ev.agent = Mock()
    ev.agent.step.return_value = [{'action': [0], 'ideal_flag': True, 'metrics': {'status': 'stop'}}]
    ev.goal_planner = Mock(side_effect=['NEXT Exit the room.', 'NEXT Turn right.', 'DONE'])
    config = {'name': 'test', 'goal': 'Go to the kitchen.'}
    ev.start_instruction_tasks([SimpleNamespace(data={'instruction_task': config, 'path_key': 'k'})], [0])
    for expected in ('stand_still', 'stand_still', 'stop'):
        _, action = ev.get_action([{'rgb': np.zeros((4, 4, 3), np.uint8)}], [])
        assert action.tolist() == [{'h1': {expected: []}}]
    assert ev.agent.step.call_count == 2 and ev.agent.reset.call_count == 2
    assert ev.instruction_tasks[0].status == 'declared_done'


def test_intervening_motion_makes_the_third_turn_legal():
    task = GoalTask('a', {'goal': 'Find the table.'})
    for i, action in enumerate(['Turn right.', 'Walk ahead.', 'Turn right.', 'Walk ahead.', 'Turn right.']):
        task.plan(lambda *args: 'NEXT ' + action, None, clock=lambda: i)
        assert task.active == action and task.update(i + .1, stopped=True)
    task.plan(lambda *args: 'DONE', None, clock=lambda: 8)
    assert task.status == 'declared_done'


def test_failed_terminal_near_goal_has_same_score_with_or_without_trace(tmp_path, monkeypatch):
    from internnav.utils.episode_trace import EpisodeTrace, episode_result
    task = GoalTask('a', {'goal': 'Find the table.'})
    task.plan(lambda *args: 'BLOCKED', None, clock=lambda: 1)
    external = {'success': 1, 'stopped': True, 'spl': .9, 'fail_reason': 'success'}
    scored = episode_result(task, external)
    assert scored['proximity_success'] and not scored['success'] and scored['spl'] == 0
    assert scored['fail_reason'] == 'blocked'
    path = tmp_path / 'episode.jsonl'
    monkeypatch.setenv('INTERNVL_EPISODE_LOG', str(path))
    EpisodeTrace('a').finish(task, scored)
    trace = json.loads(path.read_text())
    for key in ('success', 'proximity_success', 'fail_reason', 'spl'):
        assert trace[key] == scored[key]


def test_pilot_frame_precedes_first_move_even_at_high_level_boundary():
    from scripts.dataset_converters.alfred_goal_pilot import segments
    record = {
        'images': [{'high_idx': 0, 'low_idx': 0, 'image_name': 'previous.png'},
                   {'high_idx': 1, 'low_idx': 1, 'image_name': 'moving.png'},
                   {'high_idx': 1, 'low_idx': 1, 'image_name': 'arrived.png'}],
        'plan': {'low_actions': [{'high_idx': 0, 'api_action': {'action': 'PickupObject'}},
                                 {'high_idx': 1, 'api_action': {'action': 'MoveAhead'}}],
                 'high_pddl': [{'high_idx': 1, 'discrete_action': {'action': 'GotoLocation', 'args': ['fridge']}}]},
    }
    _, goal, labels = next(segments(record))
    assert goal == 'Go to the refrigerator.'
    assert labels[0][0] == 'previous.png' and labels[1] == ('arrived.png', 'DONE')
