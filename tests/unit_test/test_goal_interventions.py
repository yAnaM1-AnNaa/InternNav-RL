import json
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from scripts.eval import goal_interventions as interventions


def make_episode(scene, route, episode_id, frames, *, outcome='stop', terminal='DONE'):
    images = [f'frames/{scene}/{route}/{frame:06d}.png' for frame in frames]
    steps = [dict(image=image, target=f'NEXT Walk segment {i}.', outcome=outcome)
             for i, image in enumerate(images[:-1])]
    steps.append(dict(image=images[-1], target=terminal))
    return dict(scene_id=scene, route_id=route, episode_id=episode_id, goal='Go to the chair.', steps=steps)


def write_manifest(path, episodes):
    path.write_text(''.join(json.dumps(episode) + '\n' for episode in episodes), encoding='utf-8')
    return path


def save_poses(root, scene, route, poses):
    directory = root / scene / route
    directory.mkdir(parents=True)
    np.savez(directory / 'state.npz', poses=poses)


def test_same_goal_and_last_eight_attempts_for_all_views(tmp_path):
    example = make_episode('s1', 'r1', 'e1', list(range(11)))
    path = write_manifest(tmp_path / 'test.jsonl', [
        example,
        make_episode('s1', 'r2', 'e2', [1, 2], outcome='blocked'),
        make_episode('s1', 'r3', 'e3', [1, 2], terminal='BLOCKED'),
        make_episode('s1', 'r4', 'e4', [2]),
    ])
    cases, counts = interventions.read_interventions(path)
    assert counts == dict(last_attempt_without_stop=1, terminal_not_done=1, missing_final_attempt=1)
    sent = []

    def generate(prompts):
        sent.extend(prompts)
        return ['DONE', 'NEXT Check the next room.', 'BLOCKED', 'invalid']

    rows = list(interventions.predict(cases, generate, batch_size=4))
    assert [image.name if image else None for _, _, image in sent] == ['000010.png', '000009.png', '000000.png', None]
    assert {goal for goal, _, _ in sent} == {example['goal']}
    assert {history for _, history, _ in sent} == {tuple((f'Walk segment {i}.', 'stop') for i in range(2, 10))}
    assert [row['view'] for row in rows] == list(interventions.VIEWS)
    assert [row['generated_action'] for row in rows] == ['DONE', 'NEXT', 'BLOCKED', 'INVALID']
    assert all(row['final_attempt_displacement_m'] is None for row in rows)


def test_duplicate_failure_and_initial_images_reuse_a_single_result(tmp_path):
    path = write_manifest(tmp_path / 'test.jsonl', [make_episode('s1', 'r1', 'e1', [5, 8])])
    cases, _ = interventions.read_interventions(path)
    batches = []

    def generate(prompts):
        batches.append(prompts)
        return ['  DONE  ' for _ in prompts]

    rows = list(interventions.predict(cases, generate, batch_size=2))
    assert [len(batch) for batch in batches] == [2, 1]
    assert rows[1]['input_image'] == rows[2]['input_image']
    assert all(row['generated'] == '  DONE  ' for row in rows)


def test_displacement_uses_image_stems_and_planar_coordinates(tmp_path):
    path = write_manifest(tmp_path / 'test.jsonl', [make_episode('s1', 'r1', 'e1', [1, 3, 4])])
    root = tmp_path / 'routes'
    poses = np.array([[50, 50, 0], [0, 0, 0], [99, 99, 0], [1, 2, 100], [1, 4, 200]], dtype=float)
    save_poses(root, 's1', 'r1', poses)
    cases, _ = interventions.read_interventions(path, root)
    assert cases[0].displacement_m == 2.0

    write_manifest(path, [make_episode('s1', 'r1', 'e1', [1, 3, 5])])
    with pytest.raises(ValueError, match='increasing frame indices'):
        interventions.read_interventions(path, root)


def test_route_macro_and_scene_paired_bootstrap_use_shared_routes():
    def episode_rows(scene, route, line, actions):
        return [dict(scene_id=scene, route_id=route, episode_line=line, view=view, generated_action=action)
                for view, action in zip(interventions.VIEWS, actions, strict=True)]

    base, comparison = [], []
    for line, scene, route, failure in [(1, 's1', 'r1', 'INVALID'), (2, 's1', 'r1', 'BLOCKED'),
                                        (3, 's1', 'r2', 'NEXT'), (4, 's2', 'r1', 'DONE')]:
        base.extend(episode_rows(scene, route, line, ('DONE', failure, 'NEXT', 'INVALID')))
        comparison.extend(episode_rows(scene, route, line, ('DONE', 'NEXT', 'NEXT', 'INVALID')))
    report = interventions.summarize({'A': base, 'B': comparison}, replicates=500, seed=7)
    assert report['reference_adapter'] == 'A'
    a, b = report['conditions']
    assert a['episodes'] == 4 and a['routes'] == 3 and a['scenes'] == 2
    assert a['route_macro']['failure_done_rate'] == pytest.approx(1 / 3)
    assert a['route_macro']['failure_pair_correct_rate'] == pytest.approx((0.5 + 1 + 0) / 3)
    assert a['route_macro']['failure_done_sensitivity'] == pytest.approx(2 / 3)
    assert a['route_macro']['gray_invalid_rate'] == 1
    assert a['route_macro']['gray_pair_correct_rate'] == 0
    assert b['route_macro']['failure_pair_correct_rate'] == 1
    assert a['paired_done_sensitivity']['failure'] == dict(delta=2 / 3, paired_routes=3, paired_scenes=2, ci95=[0.0, 1.0])
    delta = report['comparisons'][0]['metrics']['failure_done_sensitivity']
    assert delta == dict(delta=1 / 3, paired_routes=3, paired_scenes=2, ci95=[0.0, 1.0])
    empty = interventions.summarize({'A': [], 'B': []}, replicates=5, seed=0)
    assert empty['conditions'][0]['route_macro']['endpoint_done_rate'] is None
    assert empty['comparisons'][0]['metrics']['failure_done_sensitivity']['paired_routes'] == 0


@pytest.mark.parametrize('batch_size', [1, 8])
def test_cli_adapters_write_predictions_and_ge_two_meter_subset(tmp_path, monkeypatch, batch_size):
    from internnav.model.basemodel.internvla_n1 import vision_sdpa
    from internnav.model.utils import goal_lora, goal_planner

    examples = [make_episode(scene, 'r1', scene, [0, 2, 4]) for scene in ['s1', 's2']]
    episodes = write_manifest(tmp_path / 'test.jsonl', examples)
    routes = tmp_path / 'recordings'
    for distance, example in zip([2.0, 1.9], examples, strict=True):
        save_poses(routes, example['scene_id'], 'r1', np.array([[0, 0, 0]] * 4 + [[distance, 0, 90]]))
        for step, shade in zip(example['steps'], [10, 50, 200], strict=True):
            image = tmp_path / step['image']
            image.parent.mkdir(parents=True, exist_ok=True)
            Image.new('RGB', (2, 2), (shade,) * 3).save(image)

    model = SimpleNamespace(device='cpu')
    processor = object()
    base_loads, vision_installs, generated_sizes = [], [], []
    active_adapter = None

    def load_base(*args, **kwargs):
        base_loads.append(args)
        return model, processor

    @contextmanager
    def activate(adapter):
        nonlocal active_adapter
        active_adapter = adapter
        yield
        active_adapter = None

    def response(shade):
        if shade == 200 or (shade == 50 and active_adapter == 'A'):
            return 'DONE'
        if shade == 128:
            return '  invalid  '
        return 'NEXT Walk to the chair.'

    def generate_batch(model_arg, processor_arg, prompts, load_image):
        assert model_arg is model and processor_arg is processor
        assert all(history[-1] == ('Walk segment 1.', 'stop') for _, history, _ in prompts)
        generated_sizes.append(len(prompts))
        return [response(load_image(image).getpixel((0, 0))[0]) for _, _, image in prompts]

    def encode(processor_arg, goal, history, image, device):
        assert history[-1] == dict(step='Walk segment 1.', outcome='stop')
        generated_sizes.append(1)
        return image.getpixel((0, 0))[0]

    monkeypatch.setattr(goal_lora, 'load_goal_model', load_base)
    monkeypatch.setattr(goal_lora.GoalLoRA, 'load', lambda _, path: path.stem)
    monkeypatch.setattr(goal_lora.GoalLoRA, 'activate', activate)
    monkeypatch.setattr(goal_planner, 'encode_goal', encode)
    monkeypatch.setattr(goal_planner, 'generate_decision', lambda _, __, shade: response(shade))
    monkeypatch.setattr(interventions, 'generate_decisions', generate_batch)
    monkeypatch.setattr(vision_sdpa, 'install_vectorized_vision_sdpa', vision_installs.append)
    first, second = tmp_path / 'A.pt', tmp_path / 'B.pt'
    output, summary_path = tmp_path / 'predictions.jsonl', tmp_path / 'report.json'
    flags = ['--vectorized-vision', '--batch-size', str(batch_size)] if batch_size > 1 else []
    monkeypatch.setattr(sys, 'argv', ['goal_interventions', '--episodes', str(episodes), '--routes', str(routes),
                                    '--model', 'test-model', '--adapter', str(first), '--adapter', str(second),
                                    '--output', str(output), '--summary', str(summary_path), *flags])

    interventions.main()

    assert len(base_loads) == 1
    assert max(generated_sizes) == (7 if batch_size == 8 else 1)
    assert vision_installs == ([model] if batch_size == 8 else [])
    raw = [json.loads(line) for line in output.read_text(encoding='utf-8').splitlines()]
    assert len(raw) == 16 and any(row['generated'] == '  invalid  ' for row in raw)
    report = json.loads(summary_path.read_text(encoding='utf-8'))
    all_episodes = report['results']['all']
    subset = report['results']['displacement_ge_2m']
    assert all_episodes['conditions'][0]['route_macro']['failure_done_rate'] == 1
    assert all_episodes['conditions'][1]['route_macro']['failure_done_rate'] == 0
    assert all_episodes['comparisons'][0]['metrics']['failure_done_rate']['ci95'] == [-1.0, -1.0]
    assert [condition['episodes'] for condition in subset['conditions']] == [1, 1]
    assert subset['comparisons'][0]['metrics']['failure_done_rate']['ci95'] is None
