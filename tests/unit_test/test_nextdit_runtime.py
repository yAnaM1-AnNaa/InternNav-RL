"""Exercise the pinned diffusers API with a real (one-layer) trajectory transformer."""
from types import SimpleNamespace

import torch
from torch import nn

from internnav.model.basemodel.internvla_n1.internvla_n1 import InternVLAN1ForCausalLM
from internnav.model.basemodel.internvla_n1.internvla_n1_arch import SinusoidalPositionalEncoding
from internnav.model.basemodel.internvla_n1.nextdit_crossattn_traj import NextDiTCrossAttn, NextDiTCrossAttnConfig


def test_release_ffn_width_backward_and_paired_cfg():
    torch.manual_seed(45)
    dit = NextDiTCrossAttn(NextDiTCrossAttnConfig(n_layers=1, latent_embedding_size=384))
    assert dit.model.gradient_checkpointing
    assert tuple(dit.model.layers[0].feed_forward.linear_1.weight.shape) == (1024, 384)
    hidden = torch.randn(2, 8, 384, requires_grad=True)
    context = torch.randn(2, 4, 384)
    dit(hidden, torch.tensor([900, 700]), context).square().mean().backward()
    assert torch.isfinite(hidden.grad).all()
    dit.eval()
    backbone = SimpleNamespace(cond_projector=nn.Identity(), action_encoder=nn.Linear(3, 384),
                               pos_encoding=SinusoidalPositionalEncoding(384), traj_dit=dit,
                               action_decoder=nn.Linear(384, 3))
    model = SimpleNamespace(get_model=lambda: backbone, get_system1_type=lambda: 'nextdit')
    sizes = []
    handle = dit.register_forward_pre_hook(
        lambda _, args, kwargs: sizes.append(kwargs['x'].shape[0]), with_kwargs=True
    )

    @torch.inference_mode()
    def run(fast, guidance):
        return InternVLAN1ForCausalLM.generate_traj(
            model, context[:1], None, predict_step_nums=8, num_sample_trajs=2, num_inference_steps=2,
            generator=torch.Generator().manual_seed(19), fast_path=fast, guidance_scale=guidance,
        )

    try:
        normal = run(False, 1.)
        fast = run(True, 1.)
        torch.testing.assert_close(normal, fast, atol=2e-5, rtol=2e-5)
        assert sizes == [4, 4, 2, 2]
        torch.testing.assert_close(run(True, 1.5), run(False, 1.5))
        assert sizes[-4:] == [4, 4, 4, 4]
    finally:
        handle.remove()


def test_cuda_replay_refreshes_condition_and_noise():
    import pytest
    if not torch.cuda.is_available():
        pytest.skip('Dedicated CUDA Graph regression')
    torch.manual_seed(123)
    from internnav.model.basemodel.internvla_n1.nextdit_graph import replay_denoising
    from diffusers.schedulers import FlowMatchEulerDiscreteScheduler

    # Simulate fresh S2 conditioning and independent noise on every held-plan tick.
    class Flow(nn.Module):
        def forward(self, x, timestep, z_latents):
            return x + z_latents.mean(dim=1, keepdim=True) + timestep[:, None, None] / 1000.

    net = nn.Module()
    net.action_encoder = nn.Linear(3, 8)
    net.action_decoder = nn.Linear(8, 3)
    net.traj_dit = Flow()
    net.cuda().eval()
    scheduler = FlowMatchEulerDiscreteScheduler()
    scheduler.set_timesteps(3, sigmas=[1., 2. / 3, 1. / 3])
    pos = torch.randn(1, 8, 8, device='cuda')
    outputs = []
    with torch.no_grad():
        for i in range(3):
            noise = torch.randn(2, 8, 3, device='cuda')
            condition = torch.randn(2, 4, 8, device='cuda') + i
            out = replay_denoising(net, noise, condition, pos, scheduler, None)
            expected = noise
            scheduler.set_timesteps(3, sigmas=[1., 2. / 3, 1. / 3])
            for t in scheduler.timesteps:
                features = net.action_encoder(expected) + pos
                pred = net.action_decoder(net.traj_dit(features, t.long().cuda().expand(2), condition))
                expected = scheduler.step(pred, t, expected).prev_sample
            torch.testing.assert_close(out, expected)
            outputs.append((out, out.clone()))
    for original, snapshot in outputs:
        torch.testing.assert_close(original, snapshot)


def test_rgb_graph_does_not_reuse_old_camera_tokens():
    import pytest
    if not torch.cuda.is_available():
        pytest.skip('RGB graph requires a CUDA device')
    from internnav.model.basemodel.internvla_n1.nextdit_graph import encode_rgb, replay_rgb

    class Backbone(nn.Linear):
        def get_intermediate_layers(self, images):
            return [self(images)]

    net = nn.Module()
    net.rgb_model = Backbone(3, 6)
    net.memory_encoder = nn.Linear(6, 6)
    net.rgb_resampler = nn.Linear(12, 4)
    net.cuda().eval()
    with torch.no_grad():
        pairs = []
        for i in range(3):
            images = torch.randn(2, 16, 3, device='cuda') + i
            pairs.append((replay_rgb(net, images), encode_rgb(net, images)))
        for actual, expected in pairs:
            torch.testing.assert_close(actual, expected)
