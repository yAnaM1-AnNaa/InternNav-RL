from unittest.mock import patch

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from internnav.model.basemodel.internvla_n1.planning_memory import (
    PlanningMemory, PlanningMemoryAdapter, isaac_planar_pose, segment_features,
)
from test_trajectory_latents import model


def test_path_coordinates_and_travel_distance():
    assert isaac_planar_pose(None, None) is None
    half = np.sqrt(0.5)
    assert isaac_planar_pose([5, 6, 2], [half, 0, 0, half]) == pytest.approx([5, 6, np.pi / 2])
    poses = [(5, 6, np.pi / 2), (5, 7, np.pi / 2), (5, 6, -np.pi)]
    features = segment_features(poses)
    assert features[-1] == pytest.approx([0, 0, 1, 0, 2], abs=1e-7)
    assert features[1, 0] > 0
    assert abs(features[1, 1]) < 1e-6


def test_ragged_fifo_retry_async_boundary_and_reset():
    adapter = PlanningMemoryAdapter(32, width=8)
    memory = PlanningMemory(adapter)
    states = torch.randn(1, 4, 32)
    expected_paths, expected_latents = [], []
    for i in range(15):
        if i == 0:
            memory.observe(0, (0, 0, 0))
        memory.observe(i + 1, (i + 1, 0, 0))  # arrived while frame i is being planned
        prefix, path = memory.prepare(i)
        if i:
            torch.testing.assert_close(path, adapter.compact_path([(i - 1, 0, 0), (i, 0, 0)]))
            expected_paths.append(path)
            expected = torch.cat(expected_paths[-4:] + expected_latents[-8:], dim=1)
            torch.testing.assert_close(prefix, expected)
        else:
            assert prefix is path is None
        with pytest.raises(RuntimeError, match='failed'):
            class FailedModel:
                def generate_with_latents(self, **kwargs):
                    raise RuntimeError('failed')
            memory.generate(FailedModel(), i)
        assert len(memory.latents) == min(i, 8)
        memory.commit(i, path, states + i)
        expected_latents.append(adapter.compact_latents(states + i))
    assert len(memory.latents) == 8 and len(memory.paths) == 4
    memory.reset()
    memory.observe(0, None)
    assert memory.prepare(0) == (None, None)


def test_missing_pose_preserves_latent_and_does_not_bridge_gap():
    memory = PlanningMemory(PlanningMemoryAdapter(32))
    memory.observe(0, (0, 0, 0))
    memory.commit(0, None, torch.zeros(1, 4, 32))
    memory.observe(1, None)
    memory.observe(2, (1, 1, 0))
    prefix, path = memory.prepare(2)
    assert prefix.shape == (1, 1, 32) and path is None
    memory.commit(2, path, torch.ones(1, 4, 32))
    memory.observe(3, (1, 2, 0))
    assert memory.prepare(3)[1] is not None


def test_adapter_roundtrip_and_legacy_default(tmp_path, monkeypatch):
    from types import SimpleNamespace
    model = SimpleNamespace(get_n_query=lambda: 4,
                            get_model=lambda: SimpleNamespace(latent_queries=torch.zeros(1, 4, 32)))
    monkeypatch.delenv('INTERNVL_PLANNING_MEMORY_ADAPTER', raising=False)
    assert PlanningMemory.from_environment(model) is None
    adapter = PlanningMemoryAdapter(32, 8)
    path = tmp_path / 'memory.safetensors'
    save_file(adapter.state_dict(), str(path))
    monkeypatch.setenv('INTERNVL_PLANNING_MEMORY_ADAPTER', str(path))
    monkeypatch.delenv('INTERNVL_MEMORY_ISOLATE', raising=False)
    monkeypatch.setenv('INTERNVL_MEMORY_GAIN', 'ignored')
    session = PlanningMemory.from_environment(model)
    assert not session.isolated
    states = torch.randn(1, 4, 32)
    torch.testing.assert_close(session.adapter.compact_latents(states), adapter.compact_latents(states))


def test_isolation_is_opt_in_and_loads_gain(tmp_path, monkeypatch, model):
    filename = tmp_path / 'memory.safetensors'
    save_file(PlanningMemoryAdapter(32, 8).state_dict(), str(filename))
    monkeypatch.setenv('INTERNVL_PLANNING_MEMORY_ADAPTER', str(filename))
    monkeypatch.setenv('INTERNVL_MEMORY_ISOLATE', '1')
    monkeypatch.delenv('INTERNVL_MEMORY_GAIN', raising=False)
    session = PlanningMemory.from_environment(model)
    assert session.isolated and session.gain == 0.25
    monkeypatch.setenv('INTERNVL_MEMORY_GAIN', '0.7')
    assert PlanningMemory.from_environment(model).gain == 0.7

    for value in ('nan', '-0.01', '1.01', 'invalid'):
        monkeypatch.setenv('INTERNVL_MEMORY_GAIN', value)
        with pytest.raises(ValueError, match='INTERNVL_MEMORY_GAIN must be between 0 and 1'):
            PlanningMemory.from_environment(model)


@pytest.mark.parametrize('gain', [0.0, 0.25, 1.0])
def test_isolation_preserves_text_and_forks_prompt_cache_across_plans(model, gain):
    from internnav.model.basemodel.internvla_n1.internvla_n1 import AnchorPrefixCache

    memory = PlanningMemory(PlanningMemoryAdapter(32, 8), isolated=True, gain=gain)
    anchor, clean_anchor = AnchorPrefixCache(), AnchorPrefixCache()
    anchor_pixels = torch.randn(4, 24)
    first_image = [3, 122, 124, 124, 124, 124, 123]
    anchor_kv = None
    for frame in range(3):
        memory.observe(frame, (frame, 0, 0))
        prefix, _ = memory.prepare(frame)
        pixels = torch.randn(6, 24) if frame else None
        prompt = [*first_image, 4 + frame, 122, *([124] * 6), 123, 8] if frame else [*first_image, 4]
        inputs = dict(
            input_ids=torch.tensor([prompt]),
            pixel_values=torch.cat([anchor_pixels, pixels]) if frame else anchor_pixels,
            image_grid_thw=torch.tensor([[1, 2, 2], [1, 2, 3]] if frame else [[1, 2, 2]]),
            max_new_tokens=3, do_sample=False, output_scores=True, output_logits=True,
        )
        clean, clean_states = model.generate_with_latents(
            anchor_prefix_cache=clean_anchor, return_legacy_cache=False, **inputs,
        )
        if frame:
            _, conditioned = model.generate_with_latents(plan_prefix=prefix, **inputs)
            assert not torch.allclose(conditioned, clean_states)
        else:
            conditioned = clean_states
        observed = []

        def observe_decoder(module, args, kwargs):
            cache = kwargs['past_key_values']
            observed.append((kwargs['inputs_embeds'], cache, cache.get_seq_length(), cache.to_legacy_cache()))

        with model.get_model().register_forward_pre_hook(observe_decoder, with_kwargs=True):
            with patch.object(model.visual, 'forward', wraps=model.visual.forward) as visual:
                result, states = memory.generate(model, frame, anchor_prefix_cache=anchor, **inputs)
                visual.assert_called_once()
                torch.testing.assert_close(visual.call_args.args[0], pixels if frame else anchor_pixels)
        torch.testing.assert_close(result.sequences, clean.sequences, rtol=0, atol=0)
        torch.testing.assert_close(result.scores, clean.scores, rtol=0, atol=0)
        torch.testing.assert_close(result.logits, clean.logits, rtol=0, atol=0)
        legacy = result.past_key_values.to_legacy_cache()
        torch.testing.assert_close(legacy, clean.past_key_values.to_legacy_cache(), rtol=0, atol=0)
        torch.testing.assert_close(states, torch.lerp(clean_states, conditioned, gain), atol=1e-5, rtol=1e-5)
        if gain == 0 or not frame:
            torch.testing.assert_close(states, clean_states, atol=0, rtol=0)
        torch.testing.assert_close(memory.latents[-1], memory.adapter.compact_latents(conditioned),
                                   atol=1e-5, rtol=1e-5)

        if frame:
            suffix_embeds, suffix_cache, length, original_prompt_kv = observed[-1]
            assert suffix_cache is not result.past_key_values and length == len(prompt)
            assert suffix_cache.get_seq_length() == len(prompt) + prefix.shape[1] + 4
            torch.testing.assert_close(suffix_embeds[:, :prefix.shape[1]], prefix)
            torch.testing.assert_close(suffix_embeds[:, -4:], model.get_model().latent_queries)
            for (key, value), (clean_key, clean_value) in zip(original_prompt_kv, legacy, strict=True):
                assert key.untyped_storage().data_ptr() != clean_key.untyped_storage().data_ptr()
                assert value.untyped_storage().data_ptr() != clean_value.untyped_storage().data_ptr()
                torch.testing.assert_close(key, clean_key[..., :len(prompt), :], rtol=0, atol=0)
                torch.testing.assert_close(value, clean_value[..., :len(prompt), :], rtol=0, atol=0)
            assert anchor.key_values is anchor_kv
        else:
            anchor_kv = anchor.key_values
            assert anchor_kv


@pytest.mark.parametrize('options', [
    {'num_beams': 2}, {'num_return_sequences': 2}, {'use_cache': False},
    {'cache_implementation': 'static'}, {'return_legacy_cache': True}, {'answer_first': True},
    {'input_ids': torch.tensor([[3, 4], [5, 6]])},
])
def test_isolation_rejects_unsupported_generation_without_committing(model, options):
    memory = PlanningMemory(PlanningMemoryAdapter(32, 8), isolated=True)
    memory.observe(0, (0, 0, 0))
    with pytest.raises(ValueError, match='Isolated planning memory requires'):
        memory.generate(model, 0, **dict({'input_ids': torch.tensor([[3, 4]])}, **options))
    assert not memory.latents and not memory.paths


def test_isolation_rejects_an_unusable_returned_cache_without_committing(model):
    memory = PlanningMemory(PlanningMemoryAdapter(32, 8), isolated=True)
    inputs = dict(input_ids=torch.tensor([[3, 4]]), max_new_tokens=1)
    memory.observe(0, (0, 0, 0))
    memory.generate(model, 0, **inputs)
    memory.observe(1, (1, 0, 0))
    result, states = model.generate_with_latents(**inputs, use_cache=False)
    with patch.object(model, 'generate_with_latents', return_value=(result, states)):
        with pytest.raises(ValueError, match='unsupported text cache'):
            memory.generate(model, 1, **inputs)
    assert len(memory.latents) == 1 and not memory.paths
    memory.generate(model, 1, **inputs)
    assert len(memory.latents) == 2 and len(memory.paths) == 1
