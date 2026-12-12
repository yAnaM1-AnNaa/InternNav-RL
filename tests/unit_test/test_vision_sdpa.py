import pytest
import torch
import transformers
from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as qwen

from internnav.model.basemodel.internvla_n1.vision_sdpa import install_vectorized_vision_sdpa
from test_trajectory_latents import model


@pytest.fixture
def two_block_model(model):
    config = model.config.vision_config
    config.depth = 2
    config.window_size = 4
    config.fullatt_block_indexes = [1]
    config._attn_implementation = 'sdpa'
    model.visual = qwen.Qwen2_5_VisionTransformerPretrainedModel(config).eval()
    return model


@pytest.mark.parametrize('device', [
    'cpu',
    pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')),
])
@torch.no_grad()
def test_multi_window_multi_frame_visual_features_text_and_logits(two_block_model, device):
    model = two_block_model.to(device)
    grid = torch.tensor([[1, 3, 5], [1, 4, 3]], device=device)
    pixel_values = torch.randn(27, 24, device=device)
    prompt = torch.tensor([[3, 122, *([124] * 15), 123, 6, 122, *([124] * 12), 123, 4]], device=device)
    kwargs = dict(
        input_ids=prompt, pixel_values=pixel_values, image_grid_thw=grid, max_new_tokens=3, do_sample=False,
        output_logits=True, output_scores=True, answer_first=True,
    )

    official_features = model.visual(pixel_values, grid)
    official_outputs, official_latents = model.generate_with_latents(**kwargs)
    install_vectorized_vision_sdpa(model)

    seen_grids, segment_counts = [], []

    def record_grid(module, args, kwargs):
        seen_grids.append(kwargs['grid_thw'] if 'grid_thw' in kwargs else args[1])

    def record_segments(module, args, kwargs):
        segment_counts.append(kwargs['cu_seqlens'].numel() - 1)

    handles = [model.visual.register_forward_pre_hook(record_grid, with_kwargs=True)]
    handles.extend(block.attn.register_forward_pre_hook(record_segments, with_kwargs=True)
                   for block in model.visual.blocks)
    try:
        torch.testing.assert_close(model.visual(pixel_values, grid), official_features)
        torch.testing.assert_close(
            model.visual(hidden_states=pixel_values, grid_thw=grid), official_features,
        )
        outputs, latents = model.generate_with_latents(**kwargs)
    finally:
        for handle in handles:
            handle.remove()

    assert len(seen_grids) == 3
    for seen in seen_grids:
        assert seen.device.type == 'cpu'
        torch.testing.assert_close(seen, grid.cpu())
    assert grid.device.type == device
    assert segment_counts == [10, 2] * 3
    torch.testing.assert_close(outputs.sequences, official_outputs.sequences)
    torch.testing.assert_close(outputs.logits, official_outputs.logits)
    torch.testing.assert_close(outputs.scores, official_outputs.scores)
    torch.testing.assert_close(latents, official_latents)


@torch.no_grad()
def test_repeated_boundaries_and_legacy_rotary_match_the_original_attention(two_block_model):
    model = two_block_model
    attention = model.visual.blocks[0].attn
    hidden_states = torch.randn(6, 32)
    boundaries = torch.tensor([0, 2, 2, 6], dtype=torch.int32)
    rotary = torch.randn(6, 4)
    expected = attention(hidden_states, boundaries, rotary_pos_emb=rotary)

    install_vectorized_vision_sdpa(model)
    torch.testing.assert_close(attention(hidden_states, boundaries, rotary_pos_emb=rotary), expected)


def test_install_is_idempotent_and_does_not_replace_the_class(two_block_model):
    model = two_block_model
    official_forward = qwen.Qwen2_5_VLVisionSdpaAttention.forward
    first_attention = model.visual.blocks[0].attn
    unmodified = qwen.Qwen2_5_VLVisionSdpaAttention(dim=32, num_heads=4)

    install_vectorized_vision_sdpa(model)
    installed_forward = first_attention.forward
    hooks = tuple(model.visual._forward_pre_hooks)
    install_vectorized_vision_sdpa(model)

    assert first_attention.forward is installed_forward
    assert first_attention.forward.__func__ is not official_forward
    assert unmodified.forward.__func__ is official_forward
    assert tuple(model.visual._forward_pre_hooks) == hooks


def test_rejects_mixed_attention_without_partially_installing(two_block_model):
    model = two_block_model
    model.visual.blocks[1].attn = qwen.Qwen2_5_VLVisionAttention(dim=32, num_heads=4)
    first_forward = model.visual.blocks[0].attn.forward

    with pytest.raises(RuntimeError, match='requires native SDPA attention'):
        install_vectorized_vision_sdpa(model)

    assert not model.visual._forward_pre_hooks
    assert model.visual.blocks[0].attn.forward == first_forward


def test_rejects_an_unverified_transformers_version(two_block_model, monkeypatch):
    monkeypatch.setattr(transformers, '__version__', '4.52.0')
    with pytest.raises(RuntimeError, match='requires transformers==4.51.0'):
        install_vectorized_vision_sdpa(two_block_model)
