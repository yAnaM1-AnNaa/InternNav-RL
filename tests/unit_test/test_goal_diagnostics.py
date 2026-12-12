import json
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from PIL import Image

from internnav.model.utils import goal_lora, goal_planner
from scripts.eval import goal_diagnostics as diagnostics
from test_trajectory_latents import model


def write_episodes(path, routes):
    path.write_text(''.join(json.dumps(route) + '\n' for route in routes), encoding='utf-8')
    return path


def episode(scene, route, commands, *, goal='Find a chair.', image='frame.png', terminal='DONE'):
    return dict(scene_id=scene, episode_id=route, goal=goal,
                steps=[dict(image=image, target=f'NEXT {command}', outcome='stop') for command in commands]
                      + [dict(image='terminal.png', target=terminal)])


def test_self_history_keeps_all_frames_and_uses_only_previous_predictions(tmp_path):
    example = episode('scene1', 'route1', ['Turn left.'] * 11)
    for index, step in enumerate(example['steps']):
        step['image'] = f'{index}.png'
    path = write_episodes(tmp_path / 'episodes.jsonl', [example])

    def generate(goal, history, image):
        tick = int(image.stem)
        if tick in (0, 11):
            return 'DONE'
        return f'NEXT Turn right {tick}.'

    routes = list(diagnostics.read_routes(path))
    rows = list(diagnostics.predict(routes, ('self_history', 'teacher', 'history_free'), generate, {}))
    self_rows = [row for row in rows if row['mode'] == 'self_history']
    assert len(self_rows) == 12
    assert self_rows[0]['generated'] == 'DONE'
    assert self_rows[1]['history'] == []
    assert self_rows[2]['history'] == [dict(step='Turn right 1.', outcome='stop')]
    assert [item['step'] for item in self_rows[-1]['history']] == [f'Turn right {tick}.' for tick in range(3, 11)]
    assert all(not row['history'] for row in rows if row['mode'] == 'history_free')
    assert next(row['history'] for row in rows if row['mode'] == 'teacher' and row['step_index'] == 1) == [
        dict(step='Turn left.', outcome='stop')]
    metrics = diagnostics.episode_metrics(self_rows)
    assert metrics['done_precision'] == 0.5
    assert metrics['done_recall'] == 1
    assert metrics['early_stop_rate'] == 1
    assert metrics['first_done_at_endpoint_rate'] == 0
    assert metrics['next_token_f1'] == pytest.approx(4 / 11)
    assert metrics['next_direction_accuracy'] == 0
    assert metrics['next_left_accuracy'] == 0
    assert metrics['next_right_accuracy'] is None


def test_goal_and_image_controls_keep_reference_frame_and_target(tmp_path):
    route1 = episode('scene1', 'route1', ['Walk forward.'])
    route2 = episode('scene1', 'route2', ['Turn right.'], goal='Find a door.', terminal='BLOCKED')
    routes = list(diagnostics.read_routes(write_episodes(tmp_path / 'eval.jsonl', [route1, route2])))
    swaps = diagnostics.goal_swaps(routes, 7)
    rows = list(diagnostics.predict(routes, ('goal_swap', 'image_free'), lambda *_: 'invalid', swaps))
    assert swaps == {route1['goal']: route2['goal'], route2['goal']: route1['goal']}
    goal_row, image_row = rows[:2]
    assert goal_row['input_goal'] == route2['goal']
    assert goal_row['input_image'] == goal_row['reference_image']
    assert image_row['input_goal'] == route1['goal']
    assert image_row['input_image'] == 'constant_rgb_128'
    assert image_row['expected'] == goal_row['expected'] == 'NEXT Walk forward.'
    assert image_row['expected_direction'] == 'straight'
    assert image_row['generated_action'] == 'INVALID'
    assert image_row['next_token_f1'] == 0


def test_batch_interleaves_routes_and_preserves_every_mode_and_causal_history(tmp_path):
    long_route = episode('s1', 'long', ['Turn left.'] * 11, goal='Find a chair.')
    short_route = episode('s2', 'short', ['Turn right.'], goal='Find a door.', terminal='BLOCKED')
    for index, step in enumerate(long_route['steps']):
        step['image'] = f'long-{index}.png'
    long_route['steps'][2]['outcome'] = 'blocked'
    short_route['steps'][0]['outcome'] = 'step_timeout'
    routes = list(diagnostics.read_routes(write_episodes(tmp_path / 'episodes.jsonl', [long_route, short_route])))
    swaps = diagnostics.goal_swaps(routes, 0)
    batches = []

    def generate(goal, history, image):
        if image is None:
            return 'invalid'
        if image.stem in ('long-0', 'long-11'):
            return 'DONE'
        if image.stem == 'long-1':
            return '  invalid raw output  '
        if image.stem == 'terminal':
            return 'BLOCKED'
        if goal == 'Find a door.':
            return 'NEXT Walk forward.'
        return f'NEXT Turn right after {len(history)} attempts.'

    def generate_batch(prompts):
        batches.append(prompts)
        return [generate(goal, diagnostics.attempts(history), image) for goal, history, image in prompts]

    serial = list(diagnostics.predict(routes, diagnostics.MODES, generate, swaps))
    batched = list(diagnostics.predict_batched(iter(routes), diagnostics.MODES, generate_batch, swaps, 2))

    assert batched == serial
    assert [(goal, image.name) for goal, _, image in batches[0]] == [
        ('Find a chair.', 'long-0.png'), ('Find a door.', 'frame.png'),
    ]
    assert all(len(batch) <= 2 for batch in batches)
    inferred = [prompt for batch in batches for prompt in batch]
    assert len(inferred) == len(set(inferred)) < len(batched)
    own = [row for row in batched if row['episode_id'] == 'long' and row['mode'] == 'self_history']
    assert own[2]['history'] == []
    assert own[3]['history'] == [dict(step='Turn right after 0 attempts.', outcome='blocked')]
    assert len(own[-1]['history']) == 8


def test_batched_generation_left_pads_and_removes_generation_padding(monkeypatch):
    import torch

    def encode(processor, goal, history, image, device):
        assert device == 'cpu'
        ids = torch.tensor([[1, 2, 3]] if goal == 'first' else [[4, 5]])
        return dict(input_ids=ids, attention_mask=torch.ones_like(ids),
                    pixel_values=torch.tensor([[image]]), image_grid_thw=torch.tensor([[1, 1, 1]]))

    def generate(**kwargs):
        assert kwargs['input_ids'].tolist() == [[1, 2, 3], [99, 4, 5]]
        assert kwargs['attention_mask'].tolist() == [[1, 1, 1], [0, 1, 1]]
        assert kwargs['pixel_values'].tolist() == [[7], [8]]
        assert kwargs['image_grid_thw'].tolist() == [[1, 1, 1]] * 2
        assert kwargs['max_new_tokens'] == goal_planner.GOAL_MAX_NEW_TOKENS
        assert kwargs['do_sample'] is False and kwargs['use_cache'] is True
        return torch.tensor([[1, 2, 3, 10, 11, 99], [99, 4, 5, 12, 13, 14]])

    def decode(sequences, skip_special_tokens):
        assert skip_special_tokens
        assert sequences == [[10, 11], [12, 13, 14]]
        return ['  first answer  ', 'second answer']

    monkeypatch.setattr(goal_planner, 'encode_goal', encode)
    model = SimpleNamespace(device='cpu', config=object(), generation_config=SimpleNamespace(eos_token_id=[11, 14]),
                            generate=generate)
    processor = SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=99, batch_decode=decode))
    assert diagnostics.generate_decisions(model, processor, [('first', (), 7), ('second', (), 8)], int) == [
        '  first answer  ', 'second answer',
    ]


@pytest.mark.parametrize('vectorized_vision', [False, True])
def test_internvla_batched_prefill_and_cached_decode_match_unpadded_rows(model, monkeypatch, vectorized_vision):
    import torch

    from internnav.model.basemodel.internvla_n1 import internvla_n1
    from internnav.model.basemodel.internvla_n1.vision_sdpa import install_vectorized_vision_sdpa

    # The shared test model has a tiny vocabulary, so it cannot emit the production trajectory token.
    monkeypatch.setattr(internvla_n1, 'TRAJ_TOKEN_INDEX', 151667)
    monkeypatch.setattr(goal_planner, 'GOAL_MAX_NEW_TOKENS', 3)
    original_generate = model.generate

    def generate(**kwargs):
        assert kwargs.pop('suppress_tokens') == [151667]
        return original_generate(**kwargs)

    monkeypatch.setattr(model, 'generate', generate)
    prompts = [
        torch.tensor([[3, 122, 124, 124, 124, 124, 123, 4]]),
        torch.tensor([[5, 6, 7, 122, 124, 124, 124, 124, 124, 124, 123, 8, 9]]),
    ]

    def encode(processor, goal, history, image, device):
        ids = prompts[image]
        return dict(input_ids=ids, attention_mask=torch.ones_like(ids),
                    pixel_values=torch.randn((4 + image * 2, 24), generator=torch.Generator().manual_seed(image)),
                    image_grid_thw=torch.tensor([[1, 2, 2 + image]]))

    tokenizer = SimpleNamespace(
        pad_token_id=0, decode=lambda tokens, **_: repr(tokens.tolist()),
        batch_decode=lambda rows, **_: [repr(tokens) for tokens in rows],
    )
    processor = SimpleNamespace(tokenizer=tokenizer)
    monkeypatch.setattr(goal_planner, 'encode_goal', encode)
    positions, logits = [], []

    def capture_positions(module, args, kwargs):
        positions.append(kwargs['position_ids'].clone())

    def capture_logits(module, args, output):
        logits.append(output[:, -1].clone())

    handles = [model.model.register_forward_pre_hook(capture_positions, with_kwargs=True),
               model.lm_head.register_forward_hook(capture_logits)]
    try:
        expected = [goal_planner.generate_decision(model, processor, encode(processor, '', [], image, 'cpu'))
                    for image in range(2)]
        serial_positions, serial_logits = positions.copy(), logits.copy()
        positions.clear()
        logits.clear()
        if vectorized_vision:
            install_vectorized_vision_sdpa(model)
        with torch.inference_mode():
            actual = diagnostics.generate_decisions(model, processor, [('short', (), 0), ('long', (), 1)], int)
    finally:
        for handle in handles:
            handle.remove()

    assert actual == expected
    assert len(positions) == len(logits) == 3
    for row in range(2):
        for step in range(3):
            expected_positions = serial_positions[3 * row + step][:, 0]
            torch.testing.assert_close(positions[step][:, row, -expected_positions.shape[-1]:], expected_positions)
            torch.testing.assert_close(logits[step][row], serial_logits[3 * row + step][0])


def test_paired_bootstrap_groups_by_scene_and_refuses_single_scene_interval():
    a, b, c = ('s1', 'a'), ('s1', 'b'), ('s2', 'c')
    base = {a: {'score': 0.0}, b: {'score': 0.0}, c: {'score': 0.0}}
    trained = {a: {'score': 1.0}, b: {'score': 1.0}, c: {'score': 0.0}}
    paired = diagnostics.paired_bootstrap(base, trained, replicates=1000, seed=2)['score']
    assert paired == dict(delta=2 / 3, paired_routes=3, paired_scenes=2, ci95=[0.0, 1.0])
    assert diagnostics.paired_bootstrap(base, trained, 1000, 2)['score'] == paired
    one_scene = diagnostics.paired_bootstrap(base, {a: trained[a], b: trained[b]}, 1000, 2)['score']
    assert one_scene == dict(delta=1.0, paired_routes=2, paired_scenes=1, ci95=None)


@pytest.mark.parametrize('batch_size', [1, 2])
def test_cli_loads_base_once_writes_raw_predictions_and_route_macro(tmp_path, monkeypatch, batch_size):
    from internnav.model.basemodel.internvla_n1 import vision_sdpa

    manifest = write_episodes(tmp_path / 'episodes.jsonl', [episode('s1', 'one', ['Turn left.']),
                                                         episode('s2', 'two', ['Turn left.'] * 3)])
    for name, color in (('frame.png', 20), ('terminal.png', 200)):
        Image.new('RGB', (4, 4), (color,) * 3).save(tmp_path / name)
    first, second = tmp_path / 'first.pt', tmp_path / 'second.pt'
    output = tmp_path / 'predictions.jsonl'
    model = SimpleNamespace(device='cpu')
    processor = object()
    weights_loaded = []
    base_loads = []
    batches = []
    vectorized = []
    active_adapter = None

    def load_base(*args, **kwargs):
        base_loads.append((args, kwargs))
        return model, processor

    def load_adapter(model_arg, path):
        assert model_arg is model
        weights_loaded.append(path)
        return path.stem

    @contextmanager
    def activate(adapter):
        nonlocal active_adapter
        active_adapter = adapter
        yield
        active_adapter = None

    def generate(model_arg, processor_arg, batch):
        assert model_arg is model and processor_arg is processor
        goal, history, brightness = batch
        if brightness == 200:
            return 'DONE'
        if active_adapter == 'first' or (active_adapter == 'second' and not history):
            return 'NEXT Turn left.'
        return '  unparseable raw output  '

    monkeypatch.setattr(goal_lora, 'load_goal_model', load_base)
    monkeypatch.setattr(goal_lora.GoalLoRA, 'load', load_adapter)
    monkeypatch.setattr(goal_lora.GoalLoRA, 'activate', activate)
    monkeypatch.setattr(goal_planner, 'encode_goal', lambda p, goal, history, rgb, dev: (goal, history, rgb.getpixel((0, 0))[0]))
    monkeypatch.setattr(goal_planner, 'generate_decision', generate)
    monkeypatch.setattr(vision_sdpa, 'install_vectorized_vision_sdpa', vectorized.append)

    def generate_batch(model_arg, processor_arg, prompts, load_image):
        batches.append(len(prompts))
        return [generate(model_arg, processor_arg, goal_planner.encode_goal(
            processor_arg, goal, diagnostics.attempts(history), load_image(path), model_arg.device,
        )) for goal, history, path in prompts]

    monkeypatch.setattr(diagnostics, 'generate_decisions', generate_batch)
    batch_flags = ['--batch-size', str(batch_size), '--vectorized-vision'] if batch_size > 1 else []
    monkeypatch.setattr(sys, 'argv', ['goal_diagnostics', '--episodes', str(manifest), '--model', 'model',
                                    '--output', str(output), '--adapter', str(first), '--adapter', str(second),
                                    '--modes', 'teacher', 'history_free', '--base', '--bootstrap-samples', '40',
                                    *batch_flags])

    diagnostics.main()

    assert len(base_loads) == 1
    assert weights_loaded == [first, second]
    assert vectorized == ([model] if batch_size > 1 else [])
    assert (max(batches) if batches else 1) == batch_size
    rows = [json.loads(line) for line in output.read_text(encoding='utf-8').splitlines()]
    assert len(rows) == 36
    assert any(row['generated'] == '  unparseable raw output  ' for row in rows)
    summary = json.loads((tmp_path / 'summary.json').read_text(encoding='utf-8'))
    assert summary['batch_size'] == batch_size
    assert summary['vectorized_vision'] is (batch_size > 1)
    condition = next(row for row in summary['conditions']
                     if row['adapter'] == f'adapter:{second}' and row['mode'] == 'teacher')
    assert condition['route_macro']['next_token_f1'] == pytest.approx((1 + 1 / 3) / 2)
    assert condition['decisions'] == 6
    assert summary['comparisons']
