from types import SimpleNamespace

import numpy as np
import pytest
import torch
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
from torch import nn

from internnav.model.basemodel.internvla_n1.internvla_n1_arch import SinusoidalPositionalEncoding
from internnav.model.basemodel.internvla_n1.nextdit_crossattn_traj import NextDiTCrossAttn, NextDiTCrossAttnConfig
from internnav.model.basemodel.internvla_n1.planning_memory import PlanningMemory, PlanningMemoryAdapter
from scripts.train.train_irostraj_memory import (
    checkpoint_decoder,
    commit_plan,
    expert_deltas,
    flow_loss,
    optimize_step,
    plan_frames,
    prefill_queries,
)
from test_trajectory_latents import model


def test_expert_deltas_keep_dense_motion_rotate_scale_and_hold_endpoint():
    future = np.zeros((20, 3))
    future[:, 0] = 11
    future[:, 1] = -3 + 0.025 * np.minimum(np.arange(20), 17)
    future[:, 2] = np.pi / 2
    deltas = expert_deltas(future)
    assert deltas.shape == (32, 3)
    assert deltas.dtype == np.float32
    np.testing.assert_allclose(deltas[:, 0].sum(), 4 * 0.425)
    np.testing.assert_allclose(deltas[:4, 0], 4 * 3.3 / 32)
    np.testing.assert_allclose(deltas[:, 1:], 0, atol=1e-6)
    np.testing.assert_array_equal(deltas[5:], 0)


def test_expert_deltas_turn_wrap_and_stationary_trajectory():
    future = np.array([[0, 0, 0], [-1, 0.01, 0], [-2, 0, 0]])
    deltas = expert_deltas(future)
    assert deltas[0, 2] == pytest.approx(np.pi - np.arctan(0.01))
    assert 0.01 < deltas[9, 2] + deltas[10, 2] < 0.03
    np.testing.assert_array_equal(expert_deltas(np.repeat(future[:1], 12, axis=0)), 0)


def test_flow_loss_uses_scheduler_pairs_and_noise_minus_expert():
    observed = {}

    def dit(*, x, timestep, z_latents):
        observed.update(noisy=x, timestep=timestep, latents=z_latents)
        return x

    scheduler = FlowMatchEulerDiscreteScheduler(shift=2.)
    net = SimpleNamespace(
        noise_scheduler=scheduler, action_encoder=nn.Identity(), action_decoder=nn.Identity(),
        pos_encoding=lambda indices: 0, cond_projector=nn.Identity(), traj_dit=dit,
    )
    expert = torch.full((32, 3), 0.25)
    states, tokens = torch.ones(1, 4, 3), torch.zeros(1, 2, 3)
    loss = flow_loss(net, states, tokens, expert, noise_samples=4, generator=torch.Generator().manual_seed(5))
    generator = torch.Generator().manual_seed(5)
    indices = ((torch.arange(4) + torch.rand(4, generator=generator)) * 250).long()
    sigma = scheduler.sigmas[indices, None, None]
    noise = torch.randn(4, 32, 3, generator=generator)
    expected_noisy = (1 - sigma) * expert + sigma * noise
    torch.testing.assert_close(observed['noisy'], expected_noisy)
    torch.testing.assert_close(observed['timestep'], scheduler.timesteps[indices])
    torch.testing.assert_close(observed['latents'], torch.cat([tokens, states], dim=1).expand(4, -1, -1))
    torch.testing.assert_close(loss, ((expected_noisy - (noise - expert)) ** 2).mean())


def test_prefill_uses_original_queries_and_matches_native_inference(model):
    ids = torch.tensor([[122, 124, 124, 124, 124, 123, 3]])
    inputs = dict(input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=torch.randn(4, 24),
                  image_grid_thw=torch.tensor([[1, 2, 2]]))
    prefix = torch.randn(1, 3, 32)
    model.requires_grad_(False)
    _, expected = model.generate_with_latents(**inputs, plan_prefix=prefix, max_new_tokens=1)
    seen = []

    def record_inputs(module, args, kwargs):
        seen.append(kwargs['inputs_embeds'].detach())

    with model.get_model().register_forward_pre_hook(record_inputs, with_kwargs=True):
        actual = prefill_queries(model, inputs, prefix)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(seen[0][:, -4:], model.get_model().latent_queries)
    torch.testing.assert_close(seen[0][:, -7:-4], prefix)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_frozen_prefill_and_nextdit_train_both_compressors_across_updates(model, dtype):
    net = model.get_model()
    net.cond_projector = nn.Linear(32, 16)
    net.action_encoder = nn.Linear(3, 16)
    net.pos_encoding = SinusoidalPositionalEncoding(16)
    net.action_decoder = nn.Linear(16, 3)
    net.traj_dit = NextDiTCrossAttn(NextDiTCrossAttnConfig(
        dim=16, in_channels=16, n_layers=1, n_heads=2, n_kv_heads=2, multiple_of=16,
        latent_embedding_size=16, _gradient_checkpointing=False,
    ))
    net.noise_scheduler = FlowMatchEulerDiscreteScheduler()
    model.to(dtype=dtype).eval().requires_grad_(False)
    checkpoint_decoder(net.layers)
    adapter = PlanningMemoryAdapter(32, width=64)
    optimizer = torch.optim.AdamW(adapter.parameters())
    memory = PlanningMemory(adapter)
    image_tokens = torch.randn(1, 4, 16, dtype=dtype)
    inputs = {'input_ids': torch.tensor([[3, 4, 5]])}
    before = {name: tensor.detach().clone() for name, tensor in adapter.named_parameters()}
    memory.observe(0, (0, 0, 0))
    assert memory.prepare(0) == (None, None)
    commit_plan(memory, 0, None, prefill_queries(model, inputs, None))

    for frame in (1, 2, 3):
        memory.observe(frame, (frame * 0.2, 0, 0))
        prefix, path = memory.prepare(frame)
        states = prefill_queries(model, inputs, prefix)
        states.retain_grad()
        loss = flow_loss(net, states, image_tokens, np.zeros((32, 3), dtype=np.float32),
                         noise_samples=4, generator=torch.Generator().manual_seed(frame))
        optimize_step(adapter, optimizer, loss)
        assert states.grad is not None and states.grad.abs().sum() > 0
        assert loss.dtype == torch.float32
        for parameter in adapter.parameters():
            assert parameter.grad is not None and parameter.grad.abs().sum() > 0
        commit_plan(memory, frame, path, states)
        assert memory.latents[-1].requires_grad
        assert not any(token.requires_grad for token in (*memory.paths, *list(memory.latents)[:-1]))

    assert all(parameter.grad is None for parameter in model.parameters())
    assert all(not torch.equal(before[name], parameter) for name, parameter in adapter.named_parameters())


def test_frame_capture_is_causal_and_prompting_uses_plan_stride():
    memory = PlanningMemory(PlanningMemoryAdapter(8, width=4))
    observed, prompted = [], []

    class Agent:
        def step_no_infer(self, image, depth, pose):
            index = len(observed)
            observed.append(image)
            memory.observe(index, pose)

        def _prepare_s2_inputs(self, image, depth, pose, instruction, intrinsic, look_down):
            self.step_no_infer(image, depth, pose)
            self._s2_input_frames = [SimpleNamespace(frame_id=len(observed) - 1)]
            prompted.append((instruction, tuple(observed)))
            return None, None

    rgb = np.arange(14)
    poses = np.column_stack([rgb * 0.1, np.zeros((len(rgb), 2))])
    for index, frame, _, _, prefix, path in plan_frames(Agent(), memory, rgb, poses, 'Exact route text.', 6):
        assert index == frame
        assert observed == list(range(index + 1))
        if index:
            torch.testing.assert_close(path, memory.adapter.compact_path(poses[index - 6:index + 1]))
        commit_plan(memory, frame, path, torch.zeros(1, 4, 8))

    assert observed == list(rgb)
    assert prompted == [('Exact route text.', tuple(range(n))) for n in (1, 7, 13)]
