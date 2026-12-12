"""Measure fixed-view replan dispersion and S1 latency on a real DualVLN checkpoint.

Each episode contributes its first camera view and goal. S2 runs once for that
view, then multiple noise seeds are replayed without moving the camera. This
probe measures stochastic variation at rest, not physical tracking or success.
"""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from internnav.agent.internvla_n1_agent_realworld import InternVLAN1AsyncAgent
from internnav.model.utils.trajectory_selection import TrajectorySelector
from scripts.eval.replay_trajectory_selection import replay


def _summary(times):
    return {'n': len(times), 'median_ms': float(np.median(times)), 'p95_ms': float(np.percentile(times, 95)),
            'calls_per_second': 1000 / np.mean(times)}


def _xy(deltas):
    return deltas[..., :2].astype(np.float64).cumsum(axis=1) / 4.


@torch.inference_mode()
def sample(model, latent, rgb, seed, fast, graph, args):
    generator = torch.Generator(device=latent.device).manual_seed(seed)
    torch.cuda.synchronize(latent.device)
    start = perf_counter()
    out = model.generate_traj(latent, rgb, num_sample_trajs=args.samples, num_inference_steps=args.steps,
                              fast_path=fast, cuda_graph=graph, generator=generator)
    torch.cuda.synchronize(latent.device)
    elapsed = (perf_counter() - start) * 1000
    if out is None or not torch.isfinite(out).all():
        raise RuntimeError('Expected finite NextDiT samples')
    return out.float().cpu().numpy(), elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--episodes', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('configs') /
                        'nextdit_trajectory_continuity.json')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--steps', type=int, default=10)
    parser.add_argument('--samples', type=int, default=32)
    parser.add_argument('--repeats', type=int, default=12)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--horizon-m', type=float, default=0.5)
    args = parser.parse_args()
    if (args.repeats < 2 or min(args.steps, args.samples) < 1 or args.horizon_m <= 0
            or torch.device(args.device).type != 'cuda'):
        parser.error('Use a CUDA device and positive sizes, with at least two repeats')
    os.environ.setdefault('INTERNVL_ATTN_IMPLEMENTATION', 'sdpa')
    torch.manual_seed(args.seed)
    selector = TrajectorySelector.from_file(args.config, 'cpu')
    if selector is None or selector.continuity is None or selector.risk is not None:
        parser.error('This stationary probe expects a continuity-only configuration')
    args.output.mkdir(parents=True, exist_ok=True)
    agent = InternVLAN1AsyncAgent(SimpleNamespace(model_path=str(args.model), device=args.device,
                                                resize_w=384, resize_h=384, num_history=5, plan_step_gap=4))
    if agent.model.get_system1_type() != 'nextdit_async':
        raise ValueError('Expected the DualVLN nextdit_async checkpoint')
    views = [json.loads(line) for line in args.episodes.read_text(encoding='utf-8').splitlines() if line.strip()]
    records, timings, differences, log = [], {}, [], []
    graph_error = {}
    for index, view in enumerate(views):
        agent.reset()
        image_path = args.episodes.parent / view['steps'][0]['image']
        with Image.open(image_path) as image:
            rgb = np.array(image.convert('RGB'))
        pose = np.zeros(3)
        # NextDiT async reads only RGB and the S2 latent. Leave depth and K absent.
        stop, latent, pixel = agent.step_s2(rgb, None, pose, view['goal'], None)
        log.append(dict(episode=index, answer=agent.llm_output, pixel=pixel, stopped=stop == [0]))
        if stop == [0]:
            continue
        if latent is None or latent.shape[1] != 4:
            raise ValueError('Missing the four trajectory query states')
        inputs, _ = agent._s1_inputs.prepare(SimpleNamespace(rgb_memory=rgb), rgb, None, nextdit=True)
        frames = []
        for fast, name in ((False, 'cfg'), (True, 'conditional_only')):
            replay_name = name + '_graph'
            timings.setdefault(name, [])
            timings.setdefault(replay_name, [])
            graph_error.setdefault(name, 0.)
            # Re-warm both variants after each graph key change. Graph capture
            # and first-use compilation are outside the steady-state sample.
            for graph in (False, True):
                for _ in range(3):
                    sample(agent.model, latent, inputs, args.seed, fast, graph, args)
            for repeat in range(args.repeats):
                pair = {}
                for graph in ((False, True) if repeat % 2 == 0 else (True, False)):
                    seed = args.seed + 1 + index * args.repeats + repeat
                    pair[graph], elapsed = sample(agent.model, latent, inputs, seed, fast, graph, args)
                    timings[replay_name if graph else name].append(elapsed)
                graph_error[name] = max(graph_error[name], float(np.abs(pair[False] - pair[True]).max()))
                if not fast:
                    frames.append(pair[False])
                else:
                    error = np.linalg.norm(_xy(pair[False]) - _xy(frames[repeat]), axis=-1)
                    differences.append(float(error.mean()))
        recording = args.output / f'view_{index:04d}.npz'
        np.savez_compressed(recording, deltas=np.stack(frames), poses=np.zeros((len(frames), 3)))
        records.append(recording)
    report = {
        'protocol': 'stationary_camera_first_view_per_goal', 'gpu': torch.cuda.get_device_name(args.device),
        'rgb_graph_in_replay_modes': os.getenv('INTERNVL_S1_RGB_GRAPH') == '1',
        'torch': str(torch.__version__), 'samples': args.samples, 'steps': args.steps, 'seed': args.seed,
        'repeats': args.repeats, 'views': log, 'warmups_per_mode': 3,
        'latency': {name: _summary(values) for name, values in timings.items()},
        'max_abs_graph_delta_error': graph_error,
        'paired_mean_trajectory_difference_m': float(np.mean(differences)) if differences else None,
        'selection': replay(records, selector, args.horizon_m) if records else None,
    }
    text = json.dumps(report, allow_nan=False, indent=2)
    (args.output / 'report.json').write_text(text + '\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
