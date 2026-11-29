from unittest.mock import patch

import pytest
import torch

from internnav.model.basemodel.internvla_n1 import internvla_n1 as model_module


@pytest.fixture
def model(monkeypatch):
    # Exercise the real generation/cache code with a small randomly initialized model.
    monkeypatch.setattr(model_module, 'TRAJ_TOKEN_INDEX', 127)
    torch.manual_seed(0)
    config = model_module.InternVLAN1ModelConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        n_query=4,
        image_token_id=124,
        video_token_id=125,
        vision_start_token_id=122,
        vision_end_token_id=123,
        rope_scaling={'type': 'mrope', 'mrope_section': [1, 1, 2]},
        vision_config={
            'depth': 1,
            'hidden_size': 32,
            'intermediate_size': 64,
            'num_heads': 4,
            'out_hidden_size': 32,
            'patch_size': 2,
            'spatial_merge_size': 1,
            'temporal_patch_size': 2,
        },
        bos_token_id=1,
        eos_token_id=None,
        pad_token_id=0,
    )
    result = model_module.InternVLAN1ForCausalLM(config).eval()
    result.model.latent_queries = torch.nn.Parameter(torch.randn(1, 4, config.hidden_size))
    return result


def test_first_call_returns_query_states_from_the_text_prefill(model):
    prompt = torch.tensor([[3, 4, 5]])
    inputs, outputs = [], []

    def record_inputs(module, args, kwargs):
        inputs.append(kwargs['inputs_embeds'].detach().clone())

    def record_outputs(module, args, output):
        outputs.append(output[0].detach().clone())

    input_hook = model.model.register_forward_pre_hook(record_inputs, with_kwargs=True)
    output_hook = model.model.register_forward_hook(record_outputs)
    try:
        generation, latents = model.generate_with_latents(prompt, max_new_tokens=3, do_sample=False)
    finally:
        input_hook.remove()
        output_hook.remove()

    torch.testing.assert_close(inputs[0][:, :-4], model.model.embed_tokens(prompt))
    torch.testing.assert_close(inputs[0][:, -4:], model.model.latent_queries)
    torch.testing.assert_close(latents, outputs[0][:, -4:])
    assert [value.shape[1] for value in inputs] == [7, 1, 1]
    assert latents.shape == (1, 4, 32)
    assert not latents.requires_grad
    assert latents.untyped_storage().nbytes() == latents.numel() * latents.element_size()
    torch.testing.assert_close(generation.sequences[:, :prompt.shape[1]], prompt)
    assert generation.sequences.shape[1] == prompt.shape[1] + 3
    assert not (generation.sequences == model_module.TRAJ_TOKEN_INDEX).any()
    assert not model.model._forward_hooks


def test_next_plan_reads_the_learned_queries_again(model):
    prompt = torch.tensor([[3, 4, 5]])
    _, previous = model.generate_with_latents(prompt, max_new_tokens=1, do_sample=False)
    seen = []

    def record_inputs(module, args, kwargs):
        seen.append(kwargs['inputs_embeds'].detach().clone())

    handle = model.model.register_forward_pre_hook(record_inputs, with_kwargs=True)
    try:
        _, current = model.generate_with_latents(
            prompt, max_new_tokens=2, do_sample=False
        )
    finally:
        handle.remove()

    torch.testing.assert_close(seen[0][:, :-4], model.model.embed_tokens(prompt))
    torch.testing.assert_close(seen[0][:, -4:], model.model.latent_queries)
    assert not torch.allclose(seen[0][:, -4:], previous)
    assert current.shape == previous.shape
    assert current.data_ptr() != previous.data_ptr()


def test_previous_hidden_states_cannot_override_query_embeddings(model):
    prompt = torch.tensor([[3, 4, 5]])
    _, previous = model.generate_with_latents(prompt, max_new_tokens=1)
    with pytest.raises(ValueError, match='memory_latents'):
        model.generate_with_latents(prompt, memory_latents=previous, max_new_tokens=1)


def test_padded_batch_keeps_the_prompt_and_extends_the_mask(model):
    prompt = torch.tensor([[0, 3, 4], [5, 6, 7]])
    mask = torch.tensor([[0, 1, 1], [1, 1, 1]])
    with patch.object(model, 'generate', wraps=model.generate) as generate:
        generation, latents = model.generate_with_latents(
            prompt, attention_mask=mask, max_new_tokens=2, do_sample=False
        )
    expected_mask = torch.cat([mask, torch.ones(2, 4, dtype=mask.dtype)], dim=1)
    torch.testing.assert_close(generate.call_args.kwargs['attention_mask'], expected_mask)
    torch.testing.assert_close(generation.sequences[:, :3], prompt)
    assert latents.shape == (2, 4, 32)


def test_image_is_encoded_once_per_system2_call(model):
    prompt = torch.tensor([[122, 124, 124, 124, 124, 123, 3]])
    with patch.object(model.visual, 'forward', wraps=model.visual.forward) as visual_forward:
        generation, latents = model.generate_with_latents(
            prompt,
            pixel_values=torch.randn(4, 24),
            image_grid_thw=torch.tensor([[1, 2, 2]]),
            max_new_tokens=3,
            do_sample=False,
        )
    assert visual_forward.call_count == 1
    assert generation.sequences.shape[1] == prompt.shape[1] + 3
    assert latents.shape == (1, 4, 32)


def test_generation_failure_removes_the_capture_hook(model):
    with patch.object(model, 'generate', side_effect=RuntimeError('generation failed')):
        with pytest.raises(RuntimeError, match='generation failed'):
            model.generate_with_latents(torch.tensor([[3, 4]]))
    assert not model.model._forward_hooks


def test_generation_preparation_keeps_positional_cache_arguments(model):
    prompt = torch.tensor([[3, 4]])
    inputs = model.prepare_inputs_for_generation(
        prompt, None, torch.ones_like(prompt), cache_position=torch.arange(2)
    )
    torch.testing.assert_close(inputs['input_ids'], prompt)
    torch.testing.assert_close(inputs['cache_position'], torch.arange(2))


def test_anchor_kv_matches_uncached_prefill_and_decode_with_new_frames_and_learned_queries(model):
    cache = model_module.AnchorPrefixCache()
    anchor = torch.randn(4, 24)
    prefix = [3, 122, 124, 124, 124, 124, 123]
    first_prompt = torch.tensor([[*prefix, 4]])
    model.generate_with_latents(
        first_prompt,
        anchor_prefix_cache=cache,
        pixel_values=anchor,
        image_grid_thw=torch.tensor([[1, 2, 2]]),
        max_new_tokens=2,
        do_sample=False,
    )
    assert cache.input_ids.tolist() == [prefix]
    assert all(key.shape[-2] == value.shape[-2] == len(prefix) for key, value in cache.key_values)

    current = torch.randn(6, 24)
    prompt = torch.tensor([[*prefix, 5, 122, *([124] * 6), 123, 6, 7]])
    kwargs = {
        'pixel_values': torch.cat([anchor, current]),
        'image_grid_thw': torch.tensor([[1, 2, 2], [1, 2, 3]]),
        'max_new_tokens': 3,
        'do_sample': False,
        'output_scores': True,
    }
    original_cache = cache.key_values
    original_rope, original_delta = model.get_rope_index(
        torch.cat([prompt, prompt.new_full((1, 4), model_module.TRAJ_TOKEN_INDEX)], dim=1),
        kwargs['image_grid_thw'],
    )
    with patch.object(model.visual, 'forward', wraps=model.visual.forward) as visual_forward:
        cached, cached_latents = model.generate_with_latents(prompt, anchor_prefix_cache=cache, **kwargs)
    assert visual_forward.call_count == 1
    torch.testing.assert_close(visual_forward.call_args.args[0], current)
    torch.testing.assert_close(model.rope_deltas, original_delta)
    assert original_rope.shape == (3, 1, prompt.shape[1] + 4)
    assert cache.key_values is original_cache
    assert all(key.shape[-2] == len(prefix) for key, _ in cache.key_values)
    uncached, uncached_latents = model.generate_with_latents(prompt, **kwargs)
    torch.testing.assert_close(cached.sequences, uncached.sequences)
    torch.testing.assert_close(cached_latents, uncached_latents, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(cached.scores, uncached.scores, atol=1e-5, rtol=1e-5)


def test_anchor_kv_rebuilds_for_changed_instruction_or_anchor_pixels(model):
    cache = model_module.AnchorPrefixCache()
    anchor = torch.randn(4, 24)
    prompt = torch.tensor([[3, 122, 124, 124, 124, 124, 123, 4]])
    grid = torch.tensor([[1, 2, 2]])

    def generate(ids, pixels):
        return model.generate_with_latents(
            ids, anchor_prefix_cache=cache, pixel_values=pixels, image_grid_thw=grid, max_new_tokens=2
        )

    generate(prompt, anchor)
    with patch.object(model.visual, 'forward', wraps=model.visual.forward) as visual_forward:
        generate(prompt, anchor.clone())
    visual_forward.assert_not_called()

    original_key_values = cache.key_values
    changed_instruction = prompt.clone()
    changed_instruction[0, 0] = 8
    generate(changed_instruction, anchor)
    assert cache.key_values is not original_key_values
    torch.testing.assert_close(cache.input_ids, changed_instruction[:, :-1])

    original_key_values = cache.key_values
    changed_anchor = anchor + 1
    generate(changed_instruction, changed_anchor)
    assert cache.key_values is not original_key_values
    torch.testing.assert_close(cache.pixels, changed_anchor)

def test_cached_image_features_match_qwen_across_frame_reorder(model):
    from internnav.model.basemodel.internvla_n1.frame_embedding_cache import FrameEmbeddingCache

    cache = FrameEmbeddingCache()
    prefix_cache = model_module.AnchorPrefixCache()
    torch.manual_seed(22)
    frames = torch.randn(4, 4, 24)
    image = [122, 124, 124, 124, 124, 123]
    prompt = torch.tensor([[3, *image, 4, *image, 5, *image, 6]])
    grid = torch.tensor([[1, 2, 2]] * 3)

    def generate(ids, cached):
        kwargs = {}
        if cached:
            kwargs.update(frame_embedding_cache=cache, frame_ids=ids, anchor_prefix_cache=prefix_cache)
        return model.generate_with_latents(
            prompt, pixel_values=torch.cat([frames[i] for i in ids]), image_grid_thw=grid,
            max_new_tokens=2, do_sample=False, output_scores=True, **kwargs
        )

    first, previous = generate((0, 1, 2), True)
    first_ref, ref_latents = generate((0, 1, 2), False)
    torch.testing.assert_close(first.scores, first_ref.scores)
    torch.testing.assert_close(previous, ref_latents)
    with patch.object(model.visual, 'forward', wraps=model.visual.forward) as visual:
        actual, latents = generate((0, 2, 3), True)
        assert visual.call_count == 1
        torch.testing.assert_close(visual.call_args.args[0], frames[3])
    expected, ref_latents = generate((0, 2, 3), False)
    torch.testing.assert_close(actual.sequences, expected.sequences)
    torch.testing.assert_close(actual.scores, expected.scores, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(latents, ref_latents, atol=1e-5, rtol=1e-5)


def test_memory_prefix_and_learned_queries_with_anchor_cache(model):
    from internnav.model.basemodel.internvla_n1.planning_memory import PlanningMemory, PlanningMemoryAdapter

    memory = PlanningMemory(PlanningMemoryAdapter(32, width=8))
    cache = model_module.AnchorPrefixCache()
    prompt = torch.tensor([[3, 122, 124, 124, 124, 124, 123, 5]])
    kwargs = dict(pixel_values=torch.randn(4, 24), image_grid_thw=torch.tensor([[1, 2, 2]]),
                  max_new_tokens=2, do_sample=False, output_scores=True)
    memory.observe(0, (0, 0, 0))
    memory.generate(model, 0, input_ids=prompt, anchor_prefix_cache=cache, **kwargs)
    memory.observe(1, (1, 0, 0))
    prefix, _ = memory.prepare(1)
    assert prefix.shape == (1, 2, 32)
    seen = []
    def record(module, args, kwargs):
        seen.append(kwargs['inputs_embeds'].detach().clone())
    handle = model.model.register_forward_pre_hook(record, with_kwargs=True)
    try:
        cached, states = memory.generate(model, 1, input_ids=prompt, anchor_prefix_cache=cache, **kwargs)
    finally:
        handle.remove()
    torch.testing.assert_close(seen[0][:, -6:-4], prefix)
    torch.testing.assert_close(seen[0][:, -4:], model.model.latent_queries)
    reference, reference_states = model.generate_with_latents(prompt, plan_prefix=prefix, **kwargs)
    torch.testing.assert_close(states, reference_states, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(cached.scores, reference.scores, atol=1e-5, rtol=1e-5)
    assert cached.sequences.shape[1] == prompt.shape[1] + 2


def test_teacher_supervision_trains_both_compressors(model):
    from internnav.model.basemodel.internvla_n1.planning_memory import PlanningMemory, PlanningMemoryAdapter
    from scripts.train.train_planning_memory import teacher_step

    model.requires_grad_(False)
    adapter = PlanningMemoryAdapter(32, width=8)
    memory = PlanningMemory(adapter)
    inputs = {'input_ids': torch.tensor([[3, 4, 5]])}
    answer = torch.tensor([[9, 10]])
    memory.observe(0, (0, 0, 0))
    _, states = teacher_step(model, inputs, answer, None)
    memory.commit(0, None, states)
    memory.observe(1, (1, 0, 0.5))
    prefix, _ = memory.prepare(1)
    loss, _ = teacher_step(model, inputs, answer, prefix)
    loss.backward()
    for layer in (adapter.latent_projection, adapter.latent_mlp[-1], adapter.path_mlp[-1]):
        assert layer.weight.grad.isfinite().all() and layer.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.parameters())


def test_fit_save_reload_and_plan_on_cpu(model, monkeypatch, tmp_path):
    import json
    import sys
    from types import SimpleNamespace

    from PIL import Image
    from transformers import BatchEncoding
    from scripts.train import train_planning_memory as train
    from internnav.model.basemodel.internvla_n1.planning_memory import PlanningMemory

    class TinyProcessor:
        tokenizer = SimpleNamespace(eos_token_id=2, encode=lambda *args, **kwargs: [7])

        def apply_chat_template(self, messages, **kwargs):
            return messages[0]['content'][0]['text']

        def __call__(self, *, text, images, return_tensors):
            assert 'door' in text[0] and images[0].size == (4, 4)
            return BatchEncoding({
                'input_ids': torch.tensor([[3, 122, 124, 124, 124, 124, 123, 5]]),
                'pixel_values': torch.full((4, 24), images[0].getpixel((0, 0))[0] / 255.),
                'image_grid_thw': torch.tensor([[1, 2, 2]]),
            })

    Image.new('RGB', (4, 4), 'red').save(tmp_path / 'view.png')
    steps = [{'images': ['view.png'], 'poses': [[i, 0, 0]], 'instruction': 'find the door',
              'target': 'STOP' if i == 4 else '1 2'} for i in range(5)]
    manifest = tmp_path / 'episode.jsonl'
    manifest.write_text(json.dumps({'steps': steps}), encoding='utf-8')
    output = tmp_path / 'memory.safetensors'
    monkeypatch.setattr(train.AutoProcessor, 'from_pretrained', lambda *a, **kw: TinyProcessor())
    monkeypatch.setattr(train.InternVLAN1ForCausalLM, 'from_pretrained', lambda *a, **kw: model)
    monkeypatch.setattr(sys, 'argv', ['train', '--episodes', str(manifest), '--model', 'tiny',
                                      '--output', str(output), '--device', 'cpu', '--resize', '4', '4'])
    train.main()
    monkeypatch.setenv('INTERNVL_PLANNING_MEMORY_ADAPTER', str(output))
    memory = PlanningMemory.from_environment(model)
    for i in range(2):
        memory.observe(i, (i, 0, 0))
        _, states = memory.generate(model, i, input_ids=torch.tensor([[3, 4]]), max_new_tokens=1)
        assert states.shape == (1, 4, 32) and states.isfinite().all()
    assert len(memory.paths) == 1 and len(memory.latents) == 2
