"""Fit the N1 planning memory on expert IROS trajectories with frozen async NextDiT."""

import argparse
import json
import math
import os
import random
import time
from functools import wraps
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from scipy.interpolate import CubicSpline
from torch.utils.checkpoint import checkpoint

from internnav.model.basemodel.internvla_n1.nextdit_graph import encode_rgb
from internnav.model.basemodel.internvla_n1.planning_memory import PlanningMemory, PlanningMemoryAdapter
from scripts.eval.record_irostraj import eligible, seed_at


TRAJECTORY_STEPS = 32


def expert_deltas(future_poses):
    """Express recorded future positions in the current frame's forward/left axes."""
    poses = np.asarray(future_poses, dtype=np.float64)
    c, s = np.cos(poses[0, 2]), np.sin(poses[0, 2])
    xy = (poses[:, :2] - poses[0, :2]) @ np.array([[c, -s], [s, c]])
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    # IROS can move less than 0.224 m between frames. Retain those movements and
    # remove duplicate arc positions before the N1 dataset's spline resampling.
    keep = np.r_[True, np.diff(arc) > 1e-9]
    arc, xy = arc[keep], xy[keep]
    if len(arc) > 3:
        dense_arc = np.linspace(0, arc[-1], max(50, 2 * len(arc)))
        xy = CubicSpline(arc, xy, axis=0)(dense_arc)
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]

    count = TRAJECTORY_STEPS + 1
    distances = np.linspace(0, count * 0.1, count)
    samples = np.column_stack([np.interp(distances, arc, axis) for axis in xy.T])
    delta_xy = np.diff(samples, axis=0)
    yaw = np.arctan2(delta_xy[:, 1], delta_xy[:, 0])
    delta_yaw = np.r_[yaw[0], (np.diff(yaw) + np.pi) % (2 * np.pi) - np.pi]
    # Matches the x/y scale and yaw convention of N1's xy_to_delta_xyt labels.
    return np.column_stack([4 * delta_xy, delta_yaw]).astype(np.float32)


def prefill_queries(model, inputs, prefix):
    """Differentiable version of the prefill used by generate_with_latents."""
    ids = model.planning_input_ids(inputs['input_ids'], prefix)
    prompt_mask = inputs.get('attention_mask')
    if prompt_mask is None:
        prompt_mask = torch.ones_like(inputs['input_ids'])
    suffix = prompt_mask.new_ones((ids.shape[0], ids.shape[1] - prompt_mask.shape[1]))
    attention_mask = torch.cat([prompt_mask, suffix], dim=1)
    grid = inputs.get('image_grid_thw')
    embeds = model._embed_decoder_inputs(ids, inputs.get('pixel_values'), grid, plan_prefix=prefix)
    positions, _ = model.get_rope_index(ids, grid, attention_mask=attention_mask)
    outputs = model.get_model()(
        inputs_embeds=embeds, position_ids=positions, attention_mask=attention_mask,
        use_cache=False, return_dict=True,
    )
    return outputs[0][:, -model.get_n_query():].clone()


def checkpoint_decoder(layers):
    """Recompute decoder layer activations on backward while leaving N1 in eval mode."""
    def wrap(forward):
        @wraps(forward)
        def recompute(*args, **kwargs):
            if torch.is_grad_enabled():
                return checkpoint(forward, *args, use_reentrant=False, **kwargs)
            return forward(*args, **kwargs)
        return recompute

    for layer in layers:
        layer.forward = wrap(layer.forward)


def flow_loss(net, states, image_tokens, expert, *, noise_samples, generator):
    """N1 flow-matching loss with one random time per uniform scheduler stratum."""
    device = states.device
    scheduler = net.noise_scheduler
    n_steps = scheduler.config.num_train_timesteps
    if not 1 <= noise_samples <= n_steps:
        raise ValueError(f'noise_samples must be in [1, {n_steps}]')
    strata = torch.arange(noise_samples, device=device, dtype=torch.float32)
    jitter = torch.rand(noise_samples, device=device, generator=generator)
    indices = ((strata + jitter) * (n_steps / noise_samples)).long().clamp(max=n_steps - 1)
    timesteps = scheduler.timesteps.to(device)[indices]
    sigmas = scheduler.sigmas.to(device=device, dtype=torch.float32)[indices, None, None]

    # Form corruption and regression targets in FP32, then cast just the model input.
    clean = torch.as_tensor(expert, device=device, dtype=torch.float32).expand(noise_samples, -1, -1)
    noise = torch.randn(clean.shape, device=device, dtype=clean.dtype, generator=generator)
    noisy = (1 - sigmas) * clean + sigmas * noise
    actions = net.action_encoder(noisy.to(states.dtype))
    positions = torch.arange(clean.shape[1], device=device).unsqueeze(0)
    actions.add_(net.pos_encoding(positions))
    latents = torch.cat([image_tokens, net.cond_projector(states)], dim=1).expand(noise_samples, -1, -1)
    velocity = net.action_decoder(net.traj_dit(x=actions, timestep=timesteps, z_latents=latents))
    return F.mse_loss(velocity.float(), noise - clean)


@torch.no_grad()
def plan_rgb_tokens(agent, image):
    # At a scheduled plan, its source image is the current image, as in record_irostraj.
    pair, _ = agent._s1_inputs.prepare(SimpleNamespace(rgb_memory=image), image, None, nextdit=True)
    model = agent.model
    net = model.get_model()
    pair = (pair.permute(0, 1, 4, 2, 3) - model._resnet_mean) / model._resnet_std
    dtype = next(net.rgb_model.parameters()).dtype
    return encode_rgb(net, pair.flatten(0, 1).to(dtype))[0]


def plan_frames(agent, memory, rgb, poses, instruction, stride):
    """Capture each RGB/pose exactly once and construct a prompt only at plan times."""
    for index, (image, pose) in enumerate(zip(rgb, poses, strict=True)):
        if index % stride:
            agent.step_no_infer(image, None, pose)
            continue
        inputs, _ = agent._prepare_s2_inputs(image, None, pose, instruction, None, False)
        frame_id = agent._s2_input_frames[-1].frame_id
        prefix, path = memory.prepare(frame_id)
        yield index, frame_id, image, inputs, prefix, path


def optimize_step(adapter, optimizer, loss):
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite CFM loss')
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return norm


def commit_plan(memory, frame_id, path, states):
    # Only the newly compressed latent remains attached for the following plan.
    # The states are from before the update; their compressor uses the current weights.
    memory.detach_history()
    memory.commit(frame_id, None if path is None else path.detach(), states.detach().float())


def train_route(agent, adapter, optimizer, row, folder, instruction, args, epoch, updates):
    agent.reset()
    memory = agent._planning_memory
    rgb = np.load(folder / 'rgb.npy', mmap_mode='r')
    with np.load(folder / 'state.npz') as data:
        poses, timestamps = data['poses'], data['timestamps']
    if poses.shape != (len(rgb), 3) or timestamps.shape != (len(rgb),) or not np.isfinite(poses).all():
        raise ValueError(f'Expected aligned RGB, finite planar poses and timestamps in {folder}')

    scene, route = row['scene_id'], row['route_id']
    device = agent.device
    generator = torch.Generator(device=device)
    step_count = 0
    loss_sum = 0.0
    for index, frame_id, image, inputs, prefix, path in plan_frames(
        agent, memory, rgb, poses, instruction, args.plan_stride,
    ):
        states = prefill_queries(agent.model, inputs, prefix)
        if prefix is not None and index + 1 < len(poses):
            target = expert_deltas(poses[index:])
            generator.manual_seed(seed_at(args.seed, scene, f'{route}:{epoch}', index))
            loss = flow_loss(
                agent.model.get_model(), states, plan_rgb_tokens(agent, image), target,
                noise_samples=args.noise_samples, generator=generator,
            )
            norm = optimize_step(adapter, optimizer, loss)
            loss_value = loss.item()
            loss_sum += loss_value
            step_count += 1
            updates += 1
            if updates == 1 or updates % args.log_every == 0:
                path_grad = adapter.path_mlp[0].weight.grad
                latent_grad = adapter.latent_projection.weight.grad
                print(json.dumps(dict(
                    epoch=epoch, update=updates, scene=scene, route=route, frame=index,
                    cfm=loss_value, grad_norm=norm.item(),
                    path_grad_norm=0 if path_grad is None else path_grad.norm().item(),
                    latent_grad_norm=0 if latent_grad is None else latent_grad.norm().item(),
                    cuda_peak_gib=(torch.cuda.max_memory_allocated(device) / 2**30 if device.type == 'cuda' else None),
                )), flush=True)
            del loss
        commit_plan(memory, frame_id, path, states)
        if args.max_updates is not None and updates >= args.max_updates:
            break
    return step_count, loss_sum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--routes', type=Path, required=True)
    parser.add_argument('--splits', type=Path, default=Path(__file__).parents[1] / 'eval/configs/iros_scene_split.json')
    parser.add_argument('--split', choices=['train'], default='train')
    parser.add_argument('--scenes', nargs='+')
    parser.add_argument('--limit-per-scene', type=int)
    parser.add_argument('--max-routes', type=int)
    parser.add_argument('--max-updates', type=int)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--width', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--plan-stride', type=int, default=6)
    parser.add_argument('--noise-samples', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--log-every', type=int, default=10)
    parser.add_argument('--vectorized-vision', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--checkpoint-decoder', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    settings = (args.limit_per_scene, args.max_routes, args.max_updates, args.epochs, args.width,
                args.plan_stride, args.noise_samples, args.log_every)
    if any(value is not None and value < 1 for value in settings) or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error('Expected positive limits, sizes, strides and learning rate')

    records = list(islice(
        eligible(args.routes, args.splits, args.split, limit=args.limit_per_scene, scenes=args.scenes),
        args.max_routes,
    ))
    if not records:
        parser.error('No eligible training routes')
    if args.output.exists():
        parser.error(f'Output already exists: {args.output}')

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    os.environ['INTERNVL_ATTN_IMPLEMENTATION'] = 'sdpa'
    os.environ['INTERNVL_VECTORIZED_VISION'] = str(int(args.vectorized_vision))
    os.environ['INTERNVL_QUERY_ORDER'] = 'prefill'
    os.environ['INTERNVL_SAVE_REALWORLD_DEBUG'] = '0'
    os.environ.pop('INTERNVL_PLANNING_MEMORY_ADAPTER', None)
    from internnav.agent.internvla_n1_agent_realworld import InternVLAN1AsyncAgent

    agent = InternVLAN1AsyncAgent(SimpleNamespace(model_path=args.model, device=args.device,
                                 resize_w=384, resize_h=384, num_history=5, plan_step_gap=4))
    model = agent.model.eval().requires_grad_(False)
    if model.get_n_query() != 4 or model.get_system1_type() != 'nextdit_async':
        parser.error('Expected a four-query async NextDiT checkpoint')
    if args.noise_samples > model.get_model().noise_scheduler.config.num_train_timesteps:
        parser.error('Too many noise samples for this scheduler')
    if args.checkpoint_decoder:
        checkpoint_decoder(model.get_model().layers)
    adapter = PlanningMemoryAdapter(model.config.hidden_size, args.width).to(agent.device, dtype=torch.float32)
    agent._planning_memory = PlanningMemory(adapter)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.lr)
    if agent.device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(agent.device)
    print(json.dumps(dict(
        split=args.split, scenes=sorted({row['scene_id'] for row, _, _ in records}), routes=len(records),
        seed=args.seed, plan_stride=args.plan_stride, noise_samples=args.noise_samples,
        width=args.width, lr=args.lr, backbone_dtype=str(model.get_model().latent_queries.dtype),
        checkpoint_decoder=args.checkpoint_decoder, vectorized_vision=args.vectorized_vision,
    )), flush=True)

    updates = 0
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(records)
        epoch_steps = 0
        epoch_loss = 0.0
        for row, folder, instruction in records:
            started = time.monotonic()
            count, loss = train_route(agent, adapter, optimizer, row, folder, instruction, args, epoch, updates)
            updates += count
            epoch_steps += count
            epoch_loss += loss
            print(json.dumps(dict(
                epoch=epoch, scene=row['scene_id'], route=row['route_id'], updates=count,
                mean_cfm=loss / count if count else None, elapsed_s=round(time.monotonic() - started, 2),
            )), flush=True)
            if args.max_updates is not None and updates >= args.max_updates:
                break
        if not epoch_steps:
            raise ValueError('No supervised memory reads; need routes with future observations after a second plan')
        print(json.dumps(dict(epoch=epoch, updates=epoch_steps, mean_cfm=epoch_loss / epoch_steps)), flush=True)
        if args.max_updates is not None and updates >= args.max_updates:
            break

    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_file({name: value.detach().cpu() for name, value in adapter.state_dict().items()}, str(args.output))
    print(f'Saved {args.output} after {updates} updates', flush=True)


if __name__ == '__main__':
    main()
