"""Paired starts, controller semantics and independent rescoring without Habitat or a GPU."""
import copy
import gzip
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.eval.interactive_policy import Hierarchy, Navigation, Straight, split_sentences
from scripts.eval.interactive_vln import (
    Episode, Observation, landmarks, relative_pose, route_episodes, run_episode, score, select_tasks,
)
from scripts.eval.interactive_vln import World as HabitatWorld
from scripts.eval.run_interactive import write_record
from scripts.eval.summarize_interactive import check, read_arm, summarize

ROOT = Path(__file__).resolve().parents[2]


class World:
    def __init__(self):
        self.sim = self
        self.distance_calls = 0

    def reset(self, position, yaw):
        self.position = position
        self.distance_calls = 0
        return dict(position=position, yaw=yaw)

    def step(self, action):
        assert self.distance_calls == 0
        assert action == 'move_forward'
        self.position = (0., 0., self.position[2]-.25)
        return dict(position=self.position, yaw=0., distance=.25, collided=False)

    def geodesic(self, a, b):
        self.distance_calls += 1
        return math.dist(a, b)

    def down_view(self):
        raise AssertionError('The control is blind')


def sample(key='0', goal=5., scene='room', **kwargs):
    return Episode(scene, key, (0., 0., 0.), 0., (0., 0., -goal), 'Walk forward.', 1., **kwargs)


def record(task, count, rank=1, *, budget=21):
    row = run_episode(World(), task, Straight(count), seed=42, budget=budget)
    row.update(arm='straight', rank=rank, elapsed_s=.1,
               config=dict(protocol=1, dataset='dummy', budget=budget, seed=42, keep_near=False, manifest='x'))
    return row


def test_explicit_stop_and_same_start_control(tmp_path):
    ref = record(sample(), 0)
    end = record(sample(), 20)
    assert not ref['stats']['success']
    assert end['stats']['success'] and end['stats']['spl'] == 1.
    assert check(end).uid == 'room/0'
    timeout = record(sample(), 20, budget=20)
    assert check(timeout).uid == 'room/0'
    assert timeout['stats']['missed_stop'] and not timeout['stats']['success']
    assert not score([1.0], 0., 'done', 1.)['success']
    assert score([0.], 0., 'done', 1.)['spl'] == 1.
    with pytest.raises(ValueError):
        score([np.inf], 0., 'done', 1.)
    file = tmp_path / 'straight' / 'room' / '0.json'
    write_record(file, end)
    read = read_arm(file.parents[1], limit=1)
    assert list(read) == ['room/0']
    with pytest.raises(ValueError, match='Missing ranks'):
        read_arm(file.parents[1], limit=2)
    for update in ({'seed': -1}, {'distances': [0.]}, {'events': []},
                   {'stats': dict(end['stats'], success=False)}, {'positions': [[0., 0., 0.]]*21}):
        with pytest.raises(ValueError):
            check(dict(end, **update))


def test_review_export_preserves_yaw_escapes_instructions_and_rejects_bad_images(tmp_path):
    from scripts.eval.export_rollouts import render, serialize
    task = sample()
    row = record(task, 2)
    row['task']['instruction'] = 'Exit. </script><script>alert(1)</script> & stop.'
    row['events'][0]['rgb'] = '../source.jpg'
    folder = tmp_path / 'straight'
    with pytest.raises(ValueError, match='frame name'):
        serialize(row, folder, images=True)
    row['events'][0]['rgb'] = '0000.jpg'
    write_record(folder / (task.uid + '.json'), row)
    dest = tmp_path / 'report.html'
    render({'straight': folder}, dest)
    text = dest.read_text(encoding='utf8')
    assert '__VLN_DATA__' not in text and '<script>alert' not in text
    raw = text.split('id="dataset">', 1)[1].split('</script>', 1)[0]
    route = json.loads(raw)['routes'][0]
    assert route['instruction'] == row['task']['instruction']
    assert route['records'][0]['yaw'] == task.yaw
    assert len(route['records'][0]['points']) == 3


def test_stopping_rules_use_only_measured_prefix_and_cannot_append_a_stop_after_timeout():
    from scripts.eval.stop_prefix import compare, intervene, trigger
    move = dict(action='move_forward', moved_m=.25)
    left = dict(action='turn_left', moved_m=0.)
    assert trigger([move]*8 + [left]*24, 'spin') is None
    assert trigger([move]*8 + [left]*24 + [{}], 'spin') == 32
    assert trigger([move]*7 + [left]*24 + [left], 'spin') is None
    assert trigger([move]*8 + [left]*23 + [dict(move, moved_m=0.), left, left], 'spin') is None
    timeout = dict(record(sample(), 20, budget=20), arm='direct')
    assert not intervene(timeout, 'travel5')['intervened']
    past = dict(record(sample(), 25, budget=25), arm='direct')
    result = intervene(past, 'travel5')
    assert result['stats']['success'] and result['stats']['moves'] == 20
    assert result['events'][-1]['action'] == 'done' and not past['stats']['success']
    assert 'elapsed_s' not in compare({past['uid']: past})['arms']['travel5']['macro']


def test_diagnostic_counts_timeout_done_and_event_frame_prefixes():
    from scripts.eval.rollout_diagnostics import command_change, diagnose, failures, handoffs
    row = record(sample(), 3)
    row['events'][-1]['info'] = dict(plans=[dict(answer='declared_done')], feedback='step_timeout')
    assert failures(row) == 'done_after_timeout'
    row['events'][-1]['info']['ends'] = [dict(outcome='stop')]
    assert failures(row) == 'done_after_local_stop'
    line = [[x/8, 0] for x in range(9)]
    for step in row['events'][:3]:
        step['info'] = dict(queries=[dict(reply='40 65', prefix=line)])
    diag = diagnose({'base': {row['uid']: row}}, 1)['arms']['base']
    assert diag['answers'] == {'pixel': 3} and diag['differing_sequences'] == 0
    assert diag['handoffs']['prefixes']['50cm'] == dict(n=2, routes=1, mean_m=pytest.approx(0.))
    row['events'][1]['info']['plans'] = [dict(answer='continue')]
    assert handoffs([row])['adjacent'] == 1
    row['events'][1]['info'] = dict(queries=[dict(reply='←')])
    assert handoffs([row])['adjacent'] == 0
    assert command_change(row, record(sample(), 2)) == 2


def test_macro_and_matching_bootstrap():
    a, b = {}, {}
    for i, scene in enumerate(['a', 'b', 'b', 'b']):
        task = sample(str(i), scene=scene)
        a[task.uid] = record(task, 0)
        b[task.uid] = record(task, 20 if not i else 0)
    summary = summarize(dict(base=a, new=b), expected_scenes=2)
    assert summary['arms']['new']['micro']['success'] == .25
    assert summary['arms']['new']['macro']['success'] == .5
    assert summary['paired']['new']['difference']['success'] == .5
    assert summary['paired']['new']['ci95']['success'] == [0., 1.]
    assert summary['paired']['new']['gained'] == 1 and not summary['paired']['new']['lost']
    bad = copy.deepcopy(b)
    bad['a/0']['rank'] = 2
    with pytest.raises(ValueError, match='Different episode'):
        summarize(dict(base=a, changed=bad))
    del bad['a/0']
    with pytest.raises(ValueError, match='Unpaired'):
        summarize(dict(base=a, changed=bad))
    with pytest.raises(ValueError, match='Expected 3 scenes'):
        summarize(dict(base=a), expected_scenes=3)


def test_pairs_start_together_and_swap_targets():
    pairs = list(landmarks(ROOT / 'scripts/eval/configs/paired_landmarks.json'))
    assert len(pairs) == 24 and len({item.pair for item in pairs}) == 12
    for a, b in zip(pairs[::2], pairs[1::2]):
        assert a.seed(314) == b.seed(314) and a.start == b.start and a.yaw == b.yaw
        assert a.other_goal == b.goal and b.other_goal == a.goal
    left = sample(pair='p', other_goal=(0., 0., -2.))
    right = Episode('room', '1', left.start, left.yaw, left.other_goal, 'Walk a little.', 1.,
                    pair='p', other_goal=left.goal)
    rows = {task.uid: record(task, 20, i) for i, task in enumerate([left, right], 1)}
    assert check(rows[right.uid]) == right
    summary = summarize(dict(test=rows))['arms']['test']
    assert summary['pairs'] == dict(pairs=1, both_success=0, both_swapped=0, different_commands=0)
    assert summary['macro']['swap_gap'] == 0
    with pytest.raises(ValueError, match='Incomplete'):
        summarize(dict(test={left.uid: rows[left.uid]}))


def test_distance_subgroup_does_not_mask_missing_pairs():
    a = {'a/0': record(sample(scene='a', goal=10.), 0), 'b/0': record(sample(scene='b'), 0)}
    result = summarize(dict(base=a), expected_scenes=2, min_start_m=10.)
    assert (result['total_episodes'], result['episodes'], result['scenes']) == (2, 1, 1)
    with pytest.raises(ValueError, match='Unpaired'):
        summarize(dict(base=a, subset={'a/0': a['a/0']}), min_start_m=10.)
    with pytest.raises(ValueError):
        summarize(dict(base=a), min_start_m=float('nan'))


def test_camera_pitch_restored_on_render_error_and_repeated_view_is_bounded():
    pitch = []
    stub = SimpleNamespace(sim=SimpleNamespace(step=lambda action: pitch.append(action)),
                           image=lambda s: 1/0)
    with pytest.raises(ZeroDivisionError):
        HabitatWorld.down_view(stub, 2)
    assert pitch == ['look_down']*4 + ['look_up']*4
    with pytest.raises(ValueError):
        HabitatWorld.down_view(stub, 4)
    obs = Observation(None, (0., 0., 0.), 0, False, 0.)
    calls = []
    agent = SimpleNamespace(_capture_s2_frame=lambda *a, **kw: None, _s2_input_frames=[], device='cpu')
    nav = Navigation(agent)
    agent.reset = lambda: None
    for answers, outcome, levels in [(['↓', '↓', 'STOP'], 'stop', [1, 2]),
                                    (['↓']*4, 'invalid_plan', [1, 2, 3])]:
        nav.reset(42)
        calls.clear()

        def step(*args, **kwargs):
            agent.llm_output = answers.pop(0)
            return None, None, None

        agent.step_s2 = step
        info = {}
        assert nav.move(obs, 'Visit the desk.', calls.append, info) == outcome
        assert calls == levels
        assert len(info['queries'][0]['down_replies']) == len(levels)


def test_second_block_uses_current_observation_and_is_cancelled_by_contact_or_reset():
    import torch
    from scripts.eval.summarize_interactive import metrics
    observations = []
    prompts = []

    def prepare(plan, rgb, depth, **kwargs):
        observations.append((plan.rgb_memory, rgb, plan.source))
        return rgb, None

    def predict(latent, inputs, **kwargs):
        delta = torch.zeros(2, 32, 3)
        delta[:, :, 0] = .25
        return delta

    def step(rgb, depth, pose, instruction, *args, **kwargs):
        prompts.append((rgb, instruction))
        agent.llm_output = '42 65'
        return None, 'latent', [65, 42]

    agent = SimpleNamespace(_capture_s2_frame=lambda *a, **kw: None, _s2_input_frames=[], device='cpu',
                            _s1_inputs=SimpleNamespace(prepare=prepare), model=SimpleNamespace(generate_traj=predict),
                            step_s2=step, reset=lambda **kw: None, s1_noise='shared', s1_steps=4,
                            _visual_history=SimpleNamespace(anchor=None), _trajectory_selector=None)
    nav = Navigation(agent, waypoint_blocks=2)
    nav.reset(42)

    def move(i, *, contact=False):
        info = {}
        obs = Observation(i, (i/4, 0., 0.), i, contact, .25)
        assert nav.move(obs, 'Go.', lambda level=1: (i, level), info) == 'move_forward'
        return info

    events = [dict(info=move(i)) for i in range(9)]
    assert prompts == [(0, 'Go.'), (8, 'Go.')]
    assert observations == [((0, 1), (0, 1), 0), ((0, 1), (4, 1), 0), ((8, 1), (8, 1), 8)]
    met = metrics(dict(stats={'status': 'timeout'}, elapsed_s=0., events=events))
    assert met['s2'] == 2 and met['dit'] == 3
    assert 'queries' in move(9, contact=True)
    nav.new_step()
    assert 'queries' in move(10)
    nav.reset(43)
    assert 'queries' in move(0)
    with pytest.raises(ValueError):
        Navigation(agent, waypoint_blocks=3)


def test_context_turn_obeys_measured_yaw_and_global_stop_requires_verification():
    from scripts.eval.interactive_policy import relative_turn
    for text in ('Turn right through the door.', 'Walk to the right.', 'Turn left if you see stairs.',
                 'Take a slight right.', 'At the counter turn around.', 'Look to your left.'):
        assert relative_turn(text) is None
    assert relative_turn('Make a right turn.') == -math.pi / 2
    assert relative_turn('Turn to your left.') == math.pi / 2
    assert relative_turn('Turn around.') == math.pi
    goal = 'Turn left then enter the kitchen.'
    prompts, attempts = [], []
    motion = iter(['move_forward', 'stop'])

    def plan(instruction, history, image):
        attempts.append(history.copy())
        return 'DONE' if history else 'NEXT Turn left.'

    def move(obs, instruction, view, info):
        prompts.append(instruction)
        return next(motion)

    nav = SimpleNamespace(reset=lambda seed: None, observe=lambda obs: None, new_step=lambda: None, move=move)
    policy = Hierarchy(nav, 'context', plan)
    policy.reset(goal, 42)
    for i, angle in enumerate((150, 165, -180, -165, -150, -135)):
        obs = Observation(None, (0., 0., math.radians(angle)), i, False, 0.)
        assert policy.act(obs, None)[0] == 'turn_left'
    assert not prompts
    action, info = policy.act(Observation(None, (0., 0., math.radians(-120)), 6, False, 0.), None)
    assert action == 'move_forward' and info['verify_route'] and info['ends'][0]['source'] == 'odometry'
    assert attempts == [[], [{'step': 'Turn left.', 'outcome': 'stop'}]]
    assert policy.act(Observation(None, (0., .25, math.radians(-120)), 7, False, .25), None)[0] == 'done'
    assert prompts == [goal, goal]


def test_context_timeout_is_not_an_implicit_stop():
    planner = lambda goal, history, rgb: 'DONE' if history else 'NEXT Go ahead.'
    nav = SimpleNamespace(reset=lambda seed: None, new_step=lambda: None, move=lambda *a: 'move_forward')
    task = Hierarchy(nav, 'context', planner)
    task.reset('Go to the door.', 42)
    for i in range(33):
        action, info = task.act(Observation(None, (0., 0., 0.), i, False, 0.), None)
        assert action == 'move_forward'
    assert info['feedback'] == 'step_timeout' and info['verify_route']


def test_metric_language_is_blind_and_bounded():
    from scripts.eval.metric_language import MetricLanguage, fit, read_commands
    text = 'Pass the doors on your right for 2.5 meters. Then turn slightly left and go 1 m.'
    assert read_commands(text) == ['move_forward']*10 + ['turn_left'] + ['move_forward']*4
    assert read_commands('Make a sharp right turn.') == ['turn_right']*10
    assert read_commands('Walk the 2-meter stretch.') == ['move_forward']*8
    assert len(read_commands('Walk 9999 meters.')) == 120
    assert read_commands(text, False) == ['move_forward']*14
    policy = MetricLanguage(True)
    policy.reset(text, 42)
    assert not policy.needs_rgb
    for i in range(4):
        cmd, _ = policy.act(Observation(None, (), i, i > 0, 0), None)
        assert cmd == ('blocked' if i == 3 else 'move_forward')
    data = [dict(instruction=dict(instruction_text='Then turn right.'),
                 reference_path=[[0, 0, 0], [0, 0, -1], [1, 0, -1]])]
    assert fit(data)['ordinary']['ticks'] == 6


def test_routes_are_deduplicated_before_ranking(tmp_path):
    file = tmp_path / 'v.json.gz'
    base = dict(scene_id='mp3d/room/room.glb', start_position=[0, 0, 0], start_rotation=[0, 0, 0, 1],
                goals=[dict(position=[5, 0, 0])], instruction=dict(instruction_text='Turn left.'))
    with gzip.open(file, 'wt', encoding='utf8') as f:
        json.dump(dict(episodes=[dict(base, episode_id=i, trajectory_id=i//3) for i in reversed(range(6))]), f)
    routes = list(route_episodes(file))
    selected = select_tasks(World(), routes, unique_routes=True)
    assert {task.key for task in selected} == {'0', '3'}
    assert select_tasks(World(), routes[::-1], unique_routes=True, limit=1) == selected[:1]
    with pytest.raises(ValueError, match='Unexpected initial'):
        select_tasks(World(), [sample(goal=.1)], unique_routes=True)
    with pytest.raises(ValueError, match='Ill-posed'):
        select_tasks(World(), [sample(other_goal=(0., 0., -4.))])
    for scene in ('../', 'a/b', '.'):
        with pytest.raises(ValueError):
            sample(scene=scene)


def test_holdout_is_removed_before_the_distance_filter_and_limit():
    from dataclasses import replace

    tasks = sorted([sample(str(i), route=str(i)) for i in range(7)], key=lambda item: item.rank)
    tasks = [replace(t, goal=(0., 0., -d)) for t, d in zip(tasks, (11., 9., 12., 8., 10., 7., 15.))]
    assert select_tasks(World(), tasks[::-1], after_rank=2, min_start_m=10., unique_routes=True,
                        limit=2) == [tasks[2], tasks[4]]
    assert not select_tasks(World(), tasks, after_rank=7)
    for options in [dict(after_rank=-1), dict(min_start_m=float('nan'))]:
        with pytest.raises(ValueError):
            select_tasks(World(), tasks, **options)


def test_relative_pose_and_stall_limit():
    origin = dict(position=(12., 1., 10.), yaw=math.pi/2)
    current = dict(position=(11., 1., 11.), yaw=-math.pi)
    assert relative_pose(origin, current) == pytest.approx([1., 1., math.pi/2])
    nav = SimpleNamespace(reset=lambda seed: None, move=lambda *args: 'move_forward')
    for mode in ['direct', 'sentence', 'lora']:
        policy = Hierarchy(nav, mode, lambda *args: 'NEXT Go.')
        policy.reset('Go forward.', 0)
        for i in range(4):
            command, _ = policy.act(Observation(None, (0., 0., 0.), i, i > 0, 0.), None)
            assert command == ('blocked' if i == 3 else 'move_forward')


def test_local_stop_replans_with_no_evaluator_information():
    nav_calls = []
    nav = SimpleNamespace(reset=lambda seed: None, new_step=lambda: nav_calls.append('boundary'),
                          move=lambda obs, text, down, info: nav_calls.append(text) or 'stop')
    route = 'Turn right. Go to desk.'
    assert split_sentences(route) == ['Turn right.', 'Go to desk.']
    view = Observation(None, (0., 0., 0.), 0, False, 0.)
    policy = Hierarchy(nav, 'sentence')
    policy.reset(route, 0)
    result, info = policy.act(view, None)
    assert result == 'done' and len(info['plans']) == 3
    assert nav_calls == ['Turn right.', 'boundary', 'Go to desk.']
    calls = []

    def planner(text, history, rgb):
        calls.append(history.copy())
        return 'NEXT Turn left.' if not history else 'BLOCKED'

    policy = Hierarchy(nav, 'lora', planner)
    policy.reset(route, 42)
    assert policy.act(view, None)[0] == 'blocked'
    assert calls == [[], [dict(step='Turn left.', outcome='stop')]]
    policy = Hierarchy(nav, 'history_free', planner)
    policy.reset(route, 42)
    assert policy.act(view, None)[0] == 'repeated_plan'
    assert calls[-3:] == [[], [], []]


def test_exhaustive_blind_controls_keep_goal_and_reject_missing_donors(tmp_path):
    import hashlib
    from dataclasses import replace
    from scripts.eval.gs_instruction_controls import METRICS, Mirrored, audit_start, summarize as audit, trial
    world = World()
    left = replace(sample('a'), instruction='Go 5 meters.')
    right = replace(sample('b', goal=1.), instruction='Go 1 meter.')
    mirror = Mirrored(True)
    mirror.reset('Turn slightly left and go 1 meter.', 42)
    assert mirror.commands == ['turn_right'] + ['move_forward']*4
    rows = []
    for task, other in [(left, right), (right, left)]:
        ref = trial(world, task)[0]
        rows.append(audit_start(world, task, [other], ref))
        with pytest.raises(ValueError, match='distinct'):
            audit_start(world, task, [task], ref)
        with pytest.raises(ValueError, match='disagrees'):
            audit_start(world, task, [other], dict(ref, events=[]))
    cohort = hashlib.sha256(b'room/a\nroom/b\n').hexdigest()
    path = tmp_path/'scenes/room.json'
    scene = dict(rows=rows, config=dict(metrics=list(METRICS), sample=cohort))
    write_record(path, scene)
    report = audit(tmp_path)
    assert report['turning'] is None
    assert report['all']['correct_successes'] == report['all']['pairs'] == 2
    assert report['all']['macro']['other']['success'] == 0
    rows[0]['other'].clear()
    write_record(path, scene)
    with pytest.raises(ValueError, match='Missing'):
        audit(tmp_path)
