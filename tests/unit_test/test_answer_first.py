from unittest.mock import patch

import pytest
import torch

from internnav.model.basemodel.internvla_n1 import internvla_n1 as model_module
from test_trajectory_latents import model


def forced_answer(prompt_length, rows):
    def allowed_tokens(batch_id, tokens):
        return [rows[batch_id][tokens.shape[-1] - prompt_length]]

    return allowed_tokens


@torch.no_grad()
def full_query_states(model, sequences, **kwargs):
    outputs = model(
        input_ids=model.planning_input_ids(sequences),
        use_cache=False,
        output_hidden_states=True,
        **kwargs,
    )
    return outputs.hidden_states[-1][:, -model.get_n_query():]


def test_answer_first_text_and_scores_match_generation_from_original_prompt(model):
    prompt = torch.tensor([[3, 4, 5]])
    kwargs = dict(max_new_tokens=3, do_sample=False, output_scores=True, output_logits=True)
    expected = model.generate(
        prompt, suppress_tokens=[model_module.TRAJ_TOKEN_INDEX], return_dict_in_generate=True,
        logits_to_keep=0, **kwargs,
    )
    with patch.object(model.lm_head, 'forward', wraps=model.lm_head.forward) as lm_head:
        actual, states = model.generate_with_latents(prompt, answer_first=True, **kwargs)
    torch.testing.assert_close(actual.sequences, expected.sequences)
    torch.testing.assert_close(actual.scores, expected.scores)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(states, full_query_states(model, expected.sequences))
    assert [call.args[0].shape[1] for call in lm_head.call_args_list] == [1, 1, 1]


def test_cached_multimodal_answer_includes_last_token_and_uses_current_rope(model):
    prompt = torch.tensor([[3, 122, 124, 124, 124, 124, 123, 4]])
    pixels = torch.randn(4, 24)
    grid = torch.tensor([[1, 2, 2]])
    multimodal = dict(pixel_values=pixels, image_grid_thw=grid)
    kwargs = dict(
        **multimodal, max_new_tokens=3, eos_token_id=2, return_legacy_cache=False,
        prefix_allowed_tokens_fn=forced_answer(prompt.shape[1], [[9, 10, 2]]),
    )
    _, rope_delta = model.get_rope_index(prompt, grid)
    assert rope_delta.item() != 0
    model.generate_with_latents(torch.tensor([[3, 4, 5]]), answer_first=True, max_new_tokens=1)
    seen = []

    def capture(module, args, decoder_kwargs):
        seen.append(decoder_kwargs)

    with patch.object(model.visual, 'forward', wraps=model.visual.forward) as visual:
        handle = model.model.register_forward_pre_hook(capture, with_kwargs=True)
        try:
            cached, states = model.generate_with_latents(prompt, answer_first=True, **kwargs)
        finally:
            handle.remove()
        assert visual.call_count == 1

    assert [entry['inputs_embeds'].shape[1] for entry in seen] == [prompt.shape[1], 1, 1, 5]
    torch.testing.assert_close(seen[-1]['inputs_embeds'][:, :1], model.model.embed_tokens(torch.tensor([[2]])))
    torch.testing.assert_close(seen[-1]['inputs_embeds'][:, 1:], model.model.latent_queries)
    assert cached.past_key_values.get_seq_length() == cached.sequences.shape[1] - 1
    assert seen[-1]['past_key_values'] is not cached.past_key_values
    torch.testing.assert_close(model.rope_deltas, rope_delta)
    assert cached.sequences[0, prompt.shape[1]:].tolist() == [9, 10, 2]
    assert states.shape == (1, 4, 32)

    with patch.object(model.visual, 'forward', wraps=model.visual.forward) as visual:
        uncached, reference = model.generate_with_latents(
            prompt, answer_first=True, reuse_answer_cache=False, **kwargs,
        )
        assert visual.call_count == 2
    torch.testing.assert_close(cached.sequences, uncached.sequences)
    torch.testing.assert_close(states, reference)
    torch.testing.assert_close(states, full_query_states(model, cached.sequences, **multimodal))


@pytest.mark.parametrize('reuse_answer_cache', [True, False])
def test_padded_answers_keep_eos_and_exclude_pad_tokens(model, reuse_answer_cache):
    prompt = torch.tensor([[0, 3, 4], [5, 6, 7]])
    mask = torch.tensor([[0, 1, 1], [1, 1, 1]])
    generated, states = model.generate_with_latents(
        prompt, attention_mask=mask, answer_first=True, reuse_answer_cache=reuse_answer_cache,
        max_new_tokens=3, eos_token_id=2,
        prefix_allowed_tokens_fn=forced_answer(prompt.shape[1], [[9, 2, 0], [10, 11, 2]]),
    )
    assert generated.sequences[:, 3:].tolist() == [[9, 2, 0], [10, 11, 2]]
    first = full_query_states(model, torch.tensor([[3, 4, 9, 2]]))
    second = full_query_states(model, torch.tensor([[5, 6, 7, 10, 11, 2]]))
    torch.testing.assert_close(states, torch.cat([first, second]))


@pytest.mark.parametrize('answer_token', [9, 10], ids=['stop', 'direction'])
def test_action_routing_can_skip_query_pass(model, answer_token):
    prompt = torch.tensor([[3, 4, 5]])
    routed = []

    def route(outputs):
        routed.append(outputs.sequences[:, prompt.shape[1]:].tolist())
        return False

    with patch.object(model.model, 'forward', wraps=model.model.forward) as decoder:
        generation, states = model.generate_with_latents(
            prompt, answer_first=True, max_new_tokens=2, eos_token_id=2,
            prefix_allowed_tokens_fn=forced_answer(prompt.shape[1], [[answer_token, 2]]),
            should_generate_latents=route,
        )
    assert routed == [[[answer_token, 2]]]
    assert decoder.call_count == 2
    assert states is None
    torch.testing.assert_close(generation.sequences[:, :prompt.shape[1]], prompt)


def test_anchor_cache_reuses_vision_prefix_but_queries_follow_current_answer(model):
    cache = model_module.AnchorPrefixCache()
    anchor_pixels = torch.randn(4, 24)
    anchor = [3, 122, 124, 124, 124, 124, 123]
    first_prompt = torch.tensor([[*anchor, 4]])
    first_kwargs = dict(
        pixel_values=anchor_pixels, image_grid_thw=torch.tensor([[1, 2, 2]]), max_new_tokens=1,
    )
    _, previous = model.generate_with_latents(first_prompt, anchor_prefix_cache=cache, answer_first=True, **first_kwargs)
    key_values = cache.key_values
    assert key_values

    pixels = torch.randn(6, 24)
    prompt = torch.tensor([[*anchor, 5, 122, *([124] * 6), 123, 6]])
    kwargs = dict(
        pixel_values=torch.cat([anchor_pixels, pixels]), image_grid_thw=torch.tensor([[1, 2, 2], [1, 2, 3]]),
        max_new_tokens=2, prefix_allowed_tokens_fn=forced_answer(prompt.shape[1], [[10, 12]]),
    )
    with patch.object(model.visual, 'forward', wraps=model.visual.forward) as visual:
        actual, current = model.generate_with_latents(prompt, anchor_prefix_cache=cache, answer_first=True, **kwargs)
        visual.assert_called_once()
        torch.testing.assert_close(visual.call_args.args[0], pixels)
    expected, reference = model.generate_with_latents(prompt, answer_first=True, reuse_answer_cache=False, **kwargs)
    torch.testing.assert_close(actual.sequences, expected.sequences)
    torch.testing.assert_close(current, reference)
    assert not torch.allclose(current, previous)
    assert cache.key_values is key_values
    assert all(key.shape[-2] == len(anchor) for key, _ in cache.key_values)


def test_inference_projection_matches_full_logits_and_keeps_teacher_forcing(model):
    prompt = torch.tensor([[3, 4, 5, 9, 10]])
    with torch.no_grad():
        full = model(input_ids=prompt, use_cache=False).logits
        last = model(input_ids=prompt, use_cache=False, logits_to_keep=1).logits
    assert last.shape[1] == 1
    torch.testing.assert_close(last, full[:, -1:, :])

    teacher = model(input_ids=prompt, use_cache=False, logits_to_keep=1).logits
    assert teacher.requires_grad and teacher.shape == full.shape
    teacher[:, 2:4, :].sum().backward()
    assert model.lm_head.weight.grad is not None
    with torch.no_grad():
        training = model.train()(input_ids=prompt, use_cache=False, logits_to_keep=1).logits
    assert training.shape == full.shape


@pytest.mark.parametrize('generation_options', [{'use_cache': False}, {'num_beams': 2}], ids=['no-cache', 'beams'])
def test_unusable_generation_cache_replays_the_full_answer(model, generation_options):
    prompt = torch.tensor([[3, 4, 5]])
    with patch.object(model.model, 'forward', wraps=model.model.forward) as decoder:
        generation, states = model.generate_with_latents(
            prompt, answer_first=True, max_new_tokens=2, **generation_options,
        )
    replay = decoder.call_args.kwargs
    assert replay['past_key_values'] is None
    assert replay['inputs_embeds'].shape[1] == generation.sequences.shape[1] + model.get_n_query()
    torch.testing.assert_close(states, full_query_states(model, generation.sequences))
