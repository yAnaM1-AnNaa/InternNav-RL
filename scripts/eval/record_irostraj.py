"""Causal N1 replay. Advance recorded sensors even if the policy would have stopped.

This instrument records *proposals* under a fixed expert observation sequence.
It never executes them. As in the async latent-only branch arrows also have
proposals; they must not be counted as native DualVLN controller trajectories.
"""
import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def eligible(routes, splits, split, *, limit=None, scenes=None):
    selected = json.loads(splits.read_text(encoding='utf8'))[split]
    if scenes and not set(scenes).issubset(selected):
        raise ValueError('Scenes outside selected split')
    for scene in sorted(selected):
        if scenes and scene not in scenes:
            continue
        source = routes / scene / 'manifest.jsonl'
        data = (json.loads(line) for line in source.read_text(encoding='utf8').splitlines())
        rows = [r for r in data if r['eligible']]
        # Stable within-scene sample that does not depend on model output, duration or progress.
        for row in sorted(rows, key=lambda r: hashlib.sha256(r['route_id'].encode()).digest())[:limit]:
            if scene != row['scene_id'] or not row['route_id'].isdecimal():
                raise ValueError('Bad manifest key')
            choices = {str(x['episode_id']): x['instruction'] for x in row['instructions']}
            episode = str(row['capture_episode_id'])
            if episode not in choices:
                raise ValueError(f"Missing instruction for {scene}/{row['route_id']}/{episode}")
            yield row, routes / scene / row['route_id'], choices[episode]


def seed_at(seed, scene, route, frame):
    value = json.dumps([seed, scene, route, frame]).encode('ascii')
    return int.from_bytes(hashlib.blake2b(value, digest_size=8).digest(), 'little')


def reply_kind(answer):
    text = answer.strip()
    if re.fullmatch(r'STOP[.!。！]?', text, re.I):
        return 'stop'
    if re.fullmatch(r'\d+\s+\d+', text):
        return 'pixel'
    if re.fullmatch(r'[↓←↑→\s]+', text):
        return 'arrow'
    return 'other'


def make_timing_list(records, target):
    from PIL import Image
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('w', encoding='utf8') as out:
        for row, folder, instruction in records:
            rgb = np.load(folder / 'rgb.npy', mmap_mode='r')
            with np.load(folder / 'state.npz') as data:
                poses, stamps = data['poses'], data['timestamps']
            item = dict(episode_id=str(row['capture_episode_id']), route_id=row['route_id'],
                        scene_id=row['scene_id'], goal=instruction, steps=[])
            dest = Path('camera') / row['scene_id'] / row['route_id']
            (target.parent / dest).mkdir(exist_ok=True, parents=True)
            for i, (im, pose, t) in enumerate(zip(rgb, poses, stamps, strict=True)):
                path = dest / f'{i:05}.png'
                Image.fromarray(im).save(target.parent / path)
                item['steps'].append(dict(time_s=float(t-stamps[0]), pose=pose.tolist(), image=path.as_posix()))
            out.write(json.dumps(item, allow_nan=False) + '\n')


def recording_runtime(model):
    # Whitelist experiment switches; never dump the process environment.
    runtime = {'model': str(model)}
    for key in ('ATTN_IMPLEMENTATION', 'S1_CUDA_GRAPH', 'S1_RGB_GRAPH', 'S1_FAST_PATH',
                'VECTORIZED_VISION', 'VISUAL_HISTORY_MODE', 'ENABLE_ANCHOR_PREFIX_CACHE',
                'MEMORY_ISOLATE', 'MEMORY_GAIN'):
        name = 'INTERNVL_' + key
        if name in os.environ:
            runtime[name] = os.environ[name]
    adapter = os.getenv('INTERNVL_PLANNING_MEMORY_ADAPTER')
    if adapter:
        runtime['memory_sha256'] = hashlib.sha256(Path(adapter).read_bytes()).hexdigest()
    return runtime


def run_route(agent, row, folder, instruction, args, order, out):
    import torch
    scene, route = row['scene_id'], row['route_id']
    agent.reset()
    agent.query_order = 'prefill' if order == 'prefill' else 'answer_first'
    agent.reuse_answer_cache = order == 'cached'
    rgb = np.load(folder / 'rgb.npy', mmap_mode='r')
    with np.load(folder / 'state.npz') as data:
        poses, stamps = data['poses'], data['timestamps']
    if len(rgb) != len(poses) or len(poses) != len(stamps):
        raise ValueError('Inconsistent replay')
    noise = torch.Generator(device=agent.device)
    deltas, frames, replies, sources, events = [], [], [], [], []
    begin = time.monotonic()
    for i, (im, pose) in enumerate(zip(rgb, poses, strict=True)):
        if i % args.plan_stride == 0:
            start = time.monotonic()
            s2 = (im, None, pose, instruction, None)
            _, states, _ = agent.step_s2(*s2)
            first = agent.llm_output
            if args.repeat_down and first.strip() == '↓':
                _, states, _ = agent.step_s2(*s2, look_down=True)
            answer = agent.llm_output
            source, plan = i, SimpleNamespace(rgb_memory=im)
            events.append(dict(index=i, first=first, answer=answer, kind=reply_kind(answer),
                               s2_wall_ms=(time.monotonic()-start)*1000, source_time=float(stamps[i])))
        else:
            agent.step_no_infer(im, None, pose)
        if states is None or i % args.sensor_stride or (args.pixels_only and reply_kind(answer) != 'pixel'):
            continue
        inputs, _ = agent._s1_inputs.prepare(plan, im, None, nextdit=True)
        noise.manual_seed(seed_at(args.seed, scene, route, i))
        with torch.no_grad():
            raw = agent.model.generate_traj(states, inputs, generator=noise, num_sample_trajs=32,
                                            trajectory_noise=agent.s1_noise, num_inference_steps=agent.s1_steps)
        raw = raw.float().cpu().numpy()
        if raw.shape != (32, 32, 3) or not np.isfinite(raw).all():
            raise ValueError(f'Bad trajectory at {scene}/{route}/{i}: {raw.shape}')
        deltas.append(raw)
        frames.append(i)
        replies.append(answer)
        sources.append(source)
    elapsed = time.monotonic()-begin
    result = dict(scene_id=scene, route_id=route, episode_id=str(row['capture_episode_id']), order=order,
                  plan_stride=args.plan_stride, sensor_stride=args.sensor_stride, seed=args.seed,
                  repeat_down=args.repeat_down, pixels_only=args.pixels_only, elapsed_s=elapsed,
                  frames=len(rgb), recorded=len(frames), events=events, archive_sha256=row['archive_sha256'],
                  euler_steps=agent.s1_steps, noise=agent.s1_noise.mode,
                  runtime=args.runtime)
    out.parent.mkdir(exist_ok=True, parents=True)
    if frames:
        idx = np.array(frames)
        np.savez_compressed(out.with_suffix('.npz'), **{k: result[k] for k in (
            'scene_id', 'route_id', 'episode_id', 'order', 'plan_stride', 'sensor_stride', 'seed')},
            poses=poses[idx], indices=idx, timestamps=stamps[idx], deltas=np.stack(deltas), expert_poses=poses,
            replies=np.array(replies), plan_sources=np.array(sources))
    tmp = out.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding='utf8')
    tmp.replace(out.with_suffix('.json'))
    print('RECORDED', scene, route, order, len(frames), len(rgb), round(elapsed, 2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model')
    parser.add_argument('--routes', type=Path, required=True)
    parser.add_argument('--splits', type=Path, default=Path(__file__).parent / 'configs/iros_scene_split.json')
    parser.add_argument('--split', choices=['dev', 'train', 'test'], required=True)
    parser.add_argument('--scenes', nargs='+')
    parser.add_argument('--limit-per-scene', type=int)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--timing-list', action='store_true', help='Export all RGB observations and exit')
    parser.add_argument('--orders', choices=['prefill', 'cached', 'recompute'], nargs='+', default=['prefill'])
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--sensor-stride', type=int, default=1)
    parser.add_argument('--plan-stride', type=int, default=6)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--repeat-down', action='store_true', help='Diagnostic only: repeat same RGB on ↓')
    parser.add_argument('--pixels-only', action='store_true')
    parser.add_argument('--resume', action='store_true', help='Skip complete route/order pairs with matching protocol')
    args = parser.parse_args()
    if min(args.sensor_stride, args.plan_stride, args.limit_per_scene or 1) < 1 or args.limit_per_scene == 0:
        parser.error('Expected positive strides and route limit')
    if args.plan_stride % args.sensor_stride:
        parser.error('Each plan source must be sampled')
    records = list(eligible(args.routes, args.splits, args.split, limit=args.limit_per_scene, scenes=args.scenes))
    if not records:
        parser.error('No eligible routes')
    if args.timing_list:
        make_timing_list(records, args.output)
        return
    if not args.model:
        parser.error('Provide a checkpoint')
    import torch
    from internnav.agent.internvla_n1_agent_realworld import InternVLAN1AsyncAgent
    args.runtime = recording_runtime(args.model)
    torch.manual_seed(args.seed)
    agent = InternVLAN1AsyncAgent(SimpleNamespace(model_path=args.model, device=args.device,
                                 resize_w=384, resize_h=384, num_history=5, plan_step_gap=4))
    if agent.model.get_system1_type() != 'nextdit_async' or agent._trajectory_selector is not None:
        raise ValueError('Expected raw async NextDiT with no selector installed')
    if agent._planning_memory is not None and any(order != 'prefill' for order in args.orders):
        raise ValueError('Learned memory requires prefill')
    for row, folder, instruction in records:
        for order in args.orders:
            out = args.output / order / (row['scene_id'] + '_' + row['route_id'])
            if out.with_suffix('.json').exists():
                old = json.loads(out.with_suffix('.json').read_text(encoding='utf8'))
                if (not args.resume or old.get('euler_steps', 10) != agent.s1_steps
                        or old.get('noise', 'independent') != agent.s1_noise.mode
                        or old['archive_sha256'] != row['archive_sha256'] or old['runtime'] != args.runtime
                        or old['order'] != order or old['episode_id'] != str(row['capture_episode_id'])
                        or any(old[k] != getattr(args, k) for k in (
                            'plan_stride', 'sensor_stride', 'seed', 'pixels_only', 'repeat_down'))
                        or (old['recorded'] and not out.with_suffix('.npz').exists())):
                    raise ValueError(f'Refusing to overwrite or mix protocols at {out}')
                continue
            run_route(agent, row, folder, instruction, args, order, out)


if __name__ == '__main__':
    main()
