import json
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from internnav.model.utils import goal_lora, goal_planner
from scripts.eval import goal_evidence as evidence
from test_trajectory_latents import model


def logged_row(step, *, line=1, scene='s1', adapter='adapter:/old/path/A.pt', target='NEXT', generated='NEXT Turn left.'):
    return dict(adapter=adapter, mode='self_history', episode_line=line, episode_id=f'e{line}', route_id='r1',
                scene_id=scene, step_index=step, input_goal='Find a chair.', history=[dict(step='Try the door.', outcome='stop')],
                reference_image=f'data/g2/frames/{scene}/r1/{step:06d}.png', expected_action=target, generated=generated)


def write_rows(path, rows):
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    return path


def test_rescoring_uses_frozen_prompts_and_exact_done_with_strict_evidence_threshold():
    rows = [logged_row(0, generated='DONE'), logged_row(1, generated='DONE.'),
            logged_row(2, target='DONE', generated='  DONE  ')]
    rows[1]['input_goal'] = 'Keep this logged goal verbatim.'
    rows[1]['history'] = [dict(step='Try first.', outcome='blocked'), dict(step='Try second.', outcome='step_timeout')]
    rows[2]['history'] = []
    observed = []
    margins = iter([2.0, 2.0, 4.0, -1.0, -1.0, -2.0])

    def score(prompts):
        observed.extend(prompts)
        assert len(prompts) <= 3
        return [next(margins) for _ in prompts]

    scored = list(evidence.rescore(rows, score, batch_size=3))
    assert [row['original_done'] for row in scored] == [True, False, True]
    assert [row['gated_done'] for row in scored] == [False, False, True]
    assert [row['s_delta'] for row in scored] == [0, 5, 1]
    assert all('s_previous' not in row for row in scored)
    assert len(observed) == 6
    for row, current, gray in zip(rows, observed[::2], observed[1::2], strict=True):
        assert current[:2] == gray[:2] == (row['input_goal'], row['history'])
        assert current[2].as_posix() == row['reference_image']
        assert gray[2] is None


def test_previous_view_uses_prior_image_with_current_prompt_and_keeps_first_done():
    rows = [logged_row(1, generated='DONE'), logged_row(0, line=2, scene='s2', generated='DONE'),
            logged_row(0), logged_row(2, target='DONE', generated='DONE'),
            logged_row(1, line=2, scene='s2', target='DONE', generated='DONE')]
    seen = []
    for index, row in enumerate(rows):
        row['input_goal'] = f'goal {index}'
        row['history'] = [dict(step=f'attempt {index}', outcome='stop')]

    def score(prompts):
        seen.extend(prompts)
        assert len(prompts) <= 2
        return [int(goal.split()[-1]) + (int(image.stem) if image is not None else 8)
                for goal, _, image in prompts]

    observed = list(evidence.rescore(rows, score, batch_size=2, previous_view=True))
    assert [row['s_previous'] for row in observed] == [0, None, None, 4, 4]
    assert [row['s_step_delta'] for row in observed] == [1, None, None, 1, 1]
    assert [row['step_gated_done'] for row in observed] == [True, True, False, True, True]
    previous_rows = [(0, 2), (3, 0), (4, 1)]
    for current, previous in previous_rows:
        prior = rows[previous]['reference_image']
        assert observed[current]['previous_image'] == prior
        assert any(goal == rows[current]['input_goal'] and history == rows[current]['history']
                   and image is not None and image.as_posix() == prior for goal, history, image in seen)
    previous_fields = {'previous_image', 's_previous', 's_step_delta', 'step_gated_done'}
    assert [{key: value for key, value in row.items() if key not in previous_fields} for row in observed] == list(
        evidence.rescore(rows, score, batch_size=2),
    )


def test_completion_and_terminal_auroc_distinguish_early_missed_and_corrected():
    def scored(step, current, gray, original, *, line=1, scene='s1', terminal=False):
        previous = None if step == 0 else 1.0
        return dict(logged_row(step, line=line, scene=scene, target='DONE' if terminal else 'NEXT'),
                    s_current=current, s_gray=gray, s_delta=current - gray,
                    original_done=original, gated_done=original and current > gray,
                    s_previous=previous, s_step_delta=None if previous is None else current - previous,
                    step_gated_done=original and (previous is None or current > previous))

    rows = [scored(0, 4, 5, True), scored(1, 0, 1, False), scored(2, 3, 0, True, terminal=True),
            scored(0, 4, 5, False, line=2, scene='s2'), scored(1, 3, 0, False, line=2, scene='s2', terminal=True)]
    summary = evidence.summarize({'A.pt': rows}, replicates=500, seed=0)['conditions'][0]
    assert summary['completion']['original_done'] == dict(
        first_done_at_endpoint_rate=0.0, early_done_rate=0.5, missed_done_rate=0.5, endpoint_done_rate=0.5)
    assert summary['completion']['gated_done'] == dict(
        first_done_at_endpoint_rate=0.5, early_done_rate=0.0, missed_done_rate=0.5, endpoint_done_rate=0.5)
    assert summary['completion_gating_difference']['first_done_at_endpoint_rate'] == dict(
        delta=0.5, paired_routes=2, paired_scenes=2, ci95=[0.0, 1.0])
    all_frames = summary['terminal_detection']['all_frames']
    assert all_frames['pooled_frame_auroc'] == dict(s_current=1 / 3, s_gray=0.0, s_delta=1.0)
    assert all_frames['route_macro_within_episode_auroc'] == dict(s_current=0.25, s_gray=0.0, s_delta=1.0)
    excluding_first = summary['terminal_detection']['excluding_first_frame']
    assert excluding_first['frames'] == 3 and excluding_first['positive_frames'] == 2
    assert excluding_first['pooled_frame_auroc'] == dict(s_current=1.0, s_gray=0.0, s_delta=1.0)
    assert excluding_first['route_macro_differences_vs_current']['s_delta']['paired_routes'] == 1
    assert excluding_first['route_macro_differences_vs_current']['s_delta']['ci95'] is None
    assert evidence.auroc([dict(row, s_current=0) for row in rows], 's_current') == 0.5
    previous = evidence.summarize({'A.pt': rows}, replicates=500, seed=0, previous_view=True)['conditions'][0]
    assert 's_previous' not in previous['terminal_detection']['all_frames']['pooled_frame_auroc']
    common = previous['terminal_detection']['excluding_first_frame']
    assert common['pooled_frame_auroc'] == dict(s_current=1, s_gray=0, s_delta=1, s_previous=0.5, s_step_delta=1)
    assert common['route_macro_step_delta_vs_gray_delta'] == dict(delta=0, paired_routes=1, paired_scenes=1, ci95=None)


def test_stop_on_first_rejection_partitions_routes_and_cannot_recover_later():
    def frame(line, scene, step, original=False, gray=False, previous=False, terminal=False):
        return dict(logged_row(step, line=line, scene=scene, target='DONE' if terminal else 'NEXT'),
                    s_current=2, s_gray=1 if gray else 2, s_delta=int(gray),
                    original_done=original, gated_done=original and gray,
                    s_previous=None if step == 0 else 1 if previous else 2,
                    s_step_delta=None if step == 0 else int(previous),
                    step_gated_done=original and (step == 0 or previous))

    rows = [
        frame(1, 's1', 0), frame(1, 's1', 1, original=True, previous=True),
        frame(1, 's1', 2, original=True, gray=True, previous=True, terminal=True),
        frame(2, 's1', 0), frame(2, 's1', 1, original=True, gray=True, previous=True, terminal=True),
        frame(3, 's2', 0, original=True, gray=True), frame(3, 's2', 1, terminal=True),
        frame(4, 's2', 0), frame(4, 's2', 1, terminal=True),
    ]
    summary = evidence.summarize({'A.pt': rows}, replicates=500, seed=0, previous_view=True)['conditions'][0]
    stops = summary['stop_on_first_done']
    assert stops['gated_done']['route_macro'] == dict(
        correct=0.25, false_accept_before_endpoint=0.25, abstained_first_done=0.25,
        missed_no_done=0.25, accepted_precision=0.5,
    )
    assert stops['step_gated_done']['route_macro'] == dict(
        correct=0.25, false_accept_before_endpoint=0.5, abstained_first_done=0,
        missed_no_done=0.25, accepted_precision=0.25,
    )
    for values in stops.values():
        assert sum(values['route_macro'][outcome] for outcome in evidence.STOP_OUTCOMES) == 1
        assert values['routes_with_accepted_precision'] == 2
    assert summary['completion']['gated_done']['first_done_at_endpoint_rate'] == 0.5
    contrasts = {(item['baseline'], item['comparison']): item['metrics'] for item in summary['stop_on_first_done_differences']}
    assert contrasts['gated_done', 'step_gated_done']['false_accept_before_endpoint'] == dict(
        delta=0.25, paired_routes=2, paired_scenes=2, ci95=[0, 0.5],
    )
    assert contrasts['original_done', 'gated_done']['accepted_precision'] == dict(
        delta=0.25, paired_routes=2, paired_scenes=2, ci95=[0, 0.5],
    )
    agreement = summary['first_done_gate_agreement']
    assert agreement['before_endpoint']['episodes'] == 1
    assert agreement['before_endpoint']['route_macro']['previous_accept_only'] == 1
    assert agreement['at_endpoint']['episodes'] == 1
    assert agreement['at_endpoint']['route_macro']['both_accept'] == 1


def test_accepted_precision_is_undefined_for_a_route_without_acceptances():
    rows = [dict(logged_row(0, generated='DONE'), original_done=True, gated_done=False),
            dict(logged_row(1, target='DONE'), original_done=False, gated_done=False)]
    metrics = evidence.stop_on_first_done(evidence.episode_rows(rows), 'gated_done')['s1', 'r1']
    assert metrics['abstained_first_done'] == 1
    assert metrics['accepted_precision'] is None


def test_adapter_path_match_accepts_different_roots_and_rejects_ambiguous_sources(tmp_path):
    rows = [logged_row(0), logged_row(1, target='DONE'),
            logged_row(0, adapter=r'adapter:D:\other\B.pt', line=2),
            logged_row(1, adapter=r'adapter:D:\other\B.pt', line=2, target='DONE')]
    source = write_rows(tmp_path / 'predictions.jsonl', rows)
    assert evidence.read_predictions(source, [tmp_path / 'A.pt', tmp_path / 'B.pt']) == {
        'A.pt': rows[:2], 'B.pt': rows[2:],
    }
    write_rows(source, [*rows, dict(rows[0], adapter='adapter:/other/A.pt')])
    with pytest.raises(ValueError, match='Ambiguous adapter filename'):
        evidence.read_predictions(source, [tmp_path / 'A.pt'])
    write_rows(source, rows[:1])
    with pytest.raises(ValueError, match='all recorded steps'):
        evidence.read_predictions(source, [tmp_path / 'A.pt'])


@pytest.mark.parametrize('backend', ['internvla', 'qwen2.5-vl'])
def test_actual_model_batched_last_logits_match_single_prompt_scores(model, monkeypatch, backend):
    if backend == 'qwen2.5-vl':
        from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

        model = Qwen2_5_VLForConditionalGeneration(Qwen2_5_VLConfig(**model.config.to_dict())).eval()
    encoded = [torch.tensor([[3, 122, 124, 124, 124, 124, 123, 4]]),
               torch.tensor([[5, 6, 7, 122, 124, 124, 124, 124, 124, 124, 123, 8, 9]])]

    def encode(processor, goal, history, image, device):
        ids = encoded[image]
        return dict(input_ids=ids, attention_mask=torch.ones_like(ids),
                    pixel_values=torch.randn((4 + image * 2, 24), generator=torch.Generator().manual_seed(image)),
                    image_grid_thw=torch.tensor([[1, 2, 2 + image]]))

    processor = SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0))
    monkeypatch.setattr(goal_planner, 'encode_goal', encode)
    token_ids = (9, 8)
    expected = []
    with torch.inference_mode():
        for index in range(2):
            logits = model(**encode(processor, '', [], index, 'cpu'), use_cache=False, return_dict=True).logits
            expected.append((logits[0, -1, token_ids[0]] - logits[0, -1, token_ids[1]]).item())
    head_shapes = []
    hook = model.lm_head.register_forward_hook(lambda module, args, output: head_shapes.append(output.shape))
    try:
        scores = evidence.score_batch(model, processor, [('short', [], 0), ('long', [], 1)], int, token_ids)
    finally:
        hook.remove()
    assert head_shapes == [torch.Size([2, 1, model.config.vocab_size])]
    assert scores == pytest.approx(expected, abs=1e-6)
    assert not model.lm_head._forward_pre_hooks


@pytest.mark.parametrize('previous_view', [False, True])
def test_cli_reads_images_from_working_directory_and_preserves_adapter_histories(tmp_path, monkeypatch, previous_view):
    from internnav.model.basemodel.internvla_n1 import vision_sdpa

    monkeypatch.chdir(tmp_path)
    current = [logged_row(0, generated='DONE'), logged_row(1, target='DONE', generated='DONE')]
    alternative = [dict(row, adapter='adapter:/remote/B.pt', history=[], generated='NEXT Look forward.') for row in current]
    logs = tmp_path / 'runs'
    logs.mkdir()
    predictions = write_rows(logs / 'predictions.jsonl', [*current, *alternative, dict(current[0], mode='teacher')])
    for row, shade in zip(current, [15, 200], strict=True):
        image = tmp_path / row['reference_image']
        image.parent.mkdir(parents=True, exist_ok=True)
        Image.new('RGB', (2, 2), (shade,) * 3).save(image)

    active_adapter = None
    seen, installed = [], []
    model = object()
    processor = SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda text, **kwargs: [1 if text == 'DONE' else 2]))

    @contextmanager
    def activate(adapter):
        nonlocal active_adapter
        active_adapter = adapter
        yield
        active_adapter = None

    def score(model_arg, processor_arg, prompts, load_image, token_ids):
        assert model_arg is model and processor_arg is processor and token_ids == (1, 2)
        seen.append((active_adapter, len(prompts)))
        assert all(bool(history) == (active_adapter == 'A') for _, history, _ in prompts)
        return [load_image(path).getpixel((0, 0))[0] for _, _, path in prompts]

    monkeypatch.setattr(goal_lora, 'load_goal_model', lambda *args, **kwargs: (model, processor))
    monkeypatch.setattr(goal_lora.GoalLoRA, 'load', lambda _, path: path.stem)
    monkeypatch.setattr(goal_lora.GoalLoRA, 'activate', activate)
    monkeypatch.setattr(vision_sdpa, 'install_vectorized_vision_sdpa', installed.append)
    monkeypatch.setattr(evidence, 'score_batch', score)
    output, summary = tmp_path / 'scores.jsonl', tmp_path / 'summary.json'
    flags = ['--previous-view'] if previous_view else []
    monkeypatch.setattr(sys, 'argv', ['goal_evidence', '--model', 'model', '--adapter', 'A.pt', '--adapter', 'B.pt',
                                    '--predictions', str(predictions), '--output', str(output), '--summary', str(summary),
                                    '--batch-size', '3', '--vectorized-vision', *flags])

    evidence.main()

    assert installed == [model]
    expected_batch_sizes = [3, 1, 1] if previous_view else [3, 1]
    assert seen == [(name, size) for name in ('A', 'B') for size in expected_batch_sizes]
    rows = [json.loads(line) for line in output.read_text(encoding='utf-8').splitlines()]
    assert [row['gated_done'] for row in rows] == [False, True, False, False]
    assert [row['s_gray'] for row in rows] == [128] * 4
    assert [row['s_current'] for row in rows] == [15, 200] * 2
    if previous_view:
        assert [row['s_previous'] for row in rows] == [None, 15] * 2
        assert [row['s_step_delta'] for row in rows] == [None, 185] * 2
        assert [row['step_gated_done'] for row in rows] == [True, True, False, False]
    results = json.loads(summary.read_text(encoding='utf-8'))
    assert results['previous_view'] is previous_view
    assert results['reference_adapter'] == 'A.pt'
    assert results['conditions'][0]['completion']['gated_done']['first_done_at_endpoint_rate'] == 1
    assert results['conditions'][1]['completion']['gated_done']['missed_done_rate'] == 1
    assert results['conditions'][0]['stop_on_first_done']['gated_done']['route_macro']['abstained_first_done'] == 1
