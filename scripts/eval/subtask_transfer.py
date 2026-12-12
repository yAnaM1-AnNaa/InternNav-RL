"""Evaluate goal-planner instruction transfer to DualVLN on fixed RGB histories."""

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from internnav.model.utils.goal_planner import decision
from internnav.model.utils.trajectory_selection import _XY_SCALE
from scripts.eval.goal_diagnostics import read_routes
from scripts.eval.moving_replay import (
    SAMPLE_COUNT,
    STATION_COUNT,
    WAYPOINT_STEPS,
    _arc,
    _distance,
    _paired_comparisons,
    _sample,
    _world_path,
)
from scripts.eval.record_irostraj import reply_kind, seed_at


METHODS = ('direct', 'generated', 'expert_subtask', 'full_r2r')
HORIZONS_M = (0.5, 1.0)
STRATA = ('all', 'expert_next', 'first_action', 'after_early_done', 'terminal')
RUNTIME_FLAGS = (
    'INTERNVL_ATTN_IMPLEMENTATION',
    'INTERNVL_S1_FAST_PATH',
    'INTERNVL_S1_CUDA_GRAPH',
    'INTERNVL_S1_RGB_GRAPH',
    'INTERNVL_VECTORIZED_VISION',
    'INTERNVL_S1_EULER_STEPS',
    'INTERNVL_S1_NOISE',
    'INTERNVL_VISUAL_HISTORY_MODE',
    'INTERNVL_ENABLE_ANCHOR_PREFIX_CACHE',
)


@dataclass(frozen=True)
class Prediction:
    action: str
    instruction: str | None = None


@dataclass(frozen=True)
class DecisionFrame:
    step_index: int
    frame_index: int
    expected: str
    prediction: Prediction
    after_early_done: bool

    @property
    def expert_next(self):
        return self.expected.startswith('NEXT ')


def _route_key(route):
    return route.scene_id, route.route_id, route.episode_id


def _episode_order(episode_id):
    return (0, int(episode_id), episode_id) if episode_id.isdecimal() else (1, episode_id, '')


def select_routes(episodes, limit_per_scene):
    """Pick routes by a stable hash and select one annotation before reading predictions."""
    if type(limit_per_scene) is not int or limit_per_scene < 1:
        raise ValueError('Expected a positive route limit per scene')
    candidates = defaultdict(dict)
    seen = set()
    for route in read_routes(episodes):
        scene, route_id, episode_id = _route_key(route)
        if scene is None or not re.fullmatch(r'[A-Za-z0-9_]+', scene) or not route_id.isdecimal():
            raise ValueError(f'{episodes}:{route.line} must identify a captured IROS scene and route')
        if (scene, route_id, episode_id) in seen:
            raise ValueError(f'Duplicate episode {scene}/{route_id}/{episode_id}')
        seen.add((scene, route_id, episode_id))
        incumbent = candidates[scene].get(route_id)
        if incumbent is None or _episode_order(episode_id) < _episode_order(incumbent.episode_id):
            candidates[scene][route_id] = route
    selected = []
    for scene, routes in sorted(candidates.items()):
        ordered = sorted(routes, key=lambda value: (hashlib.sha256(value.encode('utf-8')).digest(), value))
        selected.extend(routes[key] for key in ordered[:limit_per_scene])
    return selected


def _adapter_match(label, requested):
    if not isinstance(label, str):
        return False
    if label == requested:
        return True
    label = label.removeprefix('adapter:').replace('\\', '/')
    requested = requested.removeprefix('adapter:').replace('\\', '/')
    return label == requested or ('/' not in requested and label.rsplit('/', 1)[-1] == requested)


def _frame_index(image):
    return int(Path(str(image).replace('\\', '/')).stem)


def read_predictions(path, adapter, routes):
    """Read one self-history stream, retaining only matching selected decisions."""
    expectations = {(*_route_key(route), example.step_index): example
                    for route in routes for example in route.examples}
    labels = set()
    predictions = {}
    with path.open(encoding='utf-8') as stream:
        for line, text in enumerate(stream, start=1):
            if not text.strip():
                continue
            try:
                row = json.loads(text)
                label = row.get('adapter')
                if row.get('mode') != 'self_history' or not _adapter_match(label, adapter):
                    continue
                labels.add(label)
                key = (str(row['scene_id']), str(row['route_id']), str(row['episode_id']), row['step_index'])
                example = expectations.get(key)
                if example is None:
                    continue
                if key in predictions:
                    raise ValueError(f'Duplicate self_history decision {key}')
                if (row.get('expected', example.target) != example.target
                        or row.get('goal', example.goal) != example.goal
                        or ('reference_image' in row and _frame_index(row['reference_image']) != _frame_index(example.image))):
                    raise ValueError(f'Prediction and chosen episode disagree at {key}')
                try:
                    answer = decision(row.get('generated'))
                except ValueError:
                    predictions[key] = Prediction('INVALID')
                else:
                    action, _, instruction = answer.partition(' ')
                    predictions[key] = Prediction(action, instruction or None)
            except (AttributeError, KeyError, TypeError, ValueError) as error:
                raise ValueError(f'{path}:{line}: {error}') from error
    if len(labels) != 1:
        raise ValueError(f'Expected one self_history adapter matching {adapter!r}, found {sorted(labels)}')
    return predictions, next(iter(labels))


def _decision_frames(route, predictions, frame_count):
    frames = []
    early_done = False
    for example in route.examples:
        try:
            index = _frame_index(example.image)
        except ValueError as error:
            raise ValueError(f'Expected a numeric raw frame stem for {example.image}') from error
        if not 0 <= index < frame_count or (frames and index < frames[-1].frame_index):
            raise ValueError(f'Invalid raw decision frame {index} at {_route_key(route)}')
        prediction = predictions.get((*_route_key(route), example.step_index), Prediction('MISSING_PREDICTION'))
        frame = DecisionFrame(example.step_index, index, example.target, prediction, early_done)
        frames.append(frame)
        early_done |= frame.expert_next and prediction.action == 'DONE'
    return frames


def _load_route(root, route, manifest_cache):
    scene, route_id, episode_id = _route_key(route)
    scene_dir = root / scene
    if scene not in manifest_cache:
        path = scene_dir / 'manifest.jsonl'
        entries = {}
        for text in path.read_text(encoding='utf-8').splitlines():
            if not text.strip():
                continue
            row = json.loads(text)
            key = str(row['route_id'])
            if row['scene_id'] != scene or key in entries:
                raise ValueError(f'Invalid or duplicate manifest route {scene}/{key}')
            entries[key] = row
        manifest_cache[scene] = entries
    manifest = manifest_cache[scene].get(route_id)
    if manifest is None or not manifest['eligible']:
        raise ValueError(f'No eligible recording for {scene}/{route_id}')
    instructions = [row['instruction'] for row in manifest['instructions'] if str(row['episode_id']) == episode_id]
    if len(instructions) != 1 or not isinstance(instructions[0], str) or not instructions[0].strip():
        raise ValueError(f'Expected one full R2R instruction for {scene}/{route_id}/{episode_id}')
    folder = scene_dir / route_id
    rgb = np.load(folder / 'rgb.npy', allow_pickle=False, mmap_mode='r')
    with np.load(folder / 'state.npz', allow_pickle=False) as state:
        poses = np.asarray(state['poses'], dtype=np.float64)
    if (rgb.ndim != 4 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8 or not len(rgb)
            or poses.shape != (len(rgb), 3) or not np.isfinite(poses).all()):
        raise ValueError(f'Expected aligned uint8 RGB and finite XY-yaw poses at {folder}')
    return rgb, poses, instructions[0].strip()


def _request(method, frame, goal, full_instruction):
    if method == 'direct':
        return goal, None
    if method == 'full_r2r':
        return full_instruction, None
    if method == 'expert_subtask':
        return (frame.expected[5:], None) if frame.expert_next else (None, 'NO_EXPERT_NEXT')
    if frame.prediction.action == 'NEXT':
        return frame.prediction.instruction, None
    return None, frame.prediction.action


def _infer_path(agent, rgb, instruction, generator, seed):
    # The current frame has already entered normal visual history through step_no_infer.
    visual = agent._visual_history
    visual.anchor = None
    action, latent, _ = agent.step_s2(rgb, None, None, instruction, None, frame=visual._recent[-1])
    reply = agent.llm_output
    kind = reply_kind(reply)
    if action == [0] or kind == 'stop':
        return None, 'S2_STOP', reply, kind
    if latent is None:
        return None, 'NO_LATENT', reply, kind
    inputs, _ = agent._s1_inputs.prepare(SimpleNamespace(rgb_memory=rgb), rgb, None, nextdit=True)
    generator.manual_seed(seed)
    agent.s1_noise.reset()
    raw = agent.model.generate_traj(latent, inputs, generator=generator, num_sample_trajs=SAMPLE_COUNT,
                                    trajectory_noise=agent.s1_noise, num_inference_steps=agent.s1_steps)
    if raw is None or tuple(raw.shape) != (SAMPLE_COUNT, WAYPOINT_STEPS, 3):
        return None, 'INVALID_TRAJECTORY', reply, kind
    xy = raw[..., :2].detach().float().cpu().numpy().astype(np.float64)
    if not np.isfinite(xy).all():
        return None, 'INVALID_TRAJECTORY', reply, kind
    path = np.pad((xy / _XY_SCALE).cumsum(axis=1).mean(axis=0), ((1, 0), (0, 0)))
    return path, 'TRAJECTORY', reply, kind


@torch.no_grad()
def _replay_method(agent, image_stream, frames, method, goal, full_instruction, seed, scene, route_id):
    """Keep reference poses and unobserved RGB outside the inference call."""
    agent.reset()
    agent.query_order = 'prefill'
    generator = torch.Generator(device=agent.device)
    outcomes = {}
    consumed = 0
    previously_stopped = False
    for frame in frames:
        for index in range(consumed, frame.frame_index + 1):
            agent.step_no_infer(np.asarray(image_stream[index]), None, None)
        consumed = frame.frame_index + 1
        instruction, skipped = _request(method, frame, goal, full_instruction)
        frame_seed = seed_at(seed, scene, route_id, frame.frame_index)
        if skipped is None:
            rgb = np.asarray(image_stream[frame.frame_index])
            path, status, reply, kind = _infer_path(agent, rgb, instruction, generator, frame_seed)
        else:
            path, status, reply, kind = None, skipped, None, None
        outcomes[frame.step_index] = {
            'instruction': instruction,
            'path': path,
            'status': status,
            's2_reply': reply,
            's2_reply_kind': kind,
            'after_s2_stop': previously_stopped,
        }
        previously_stopped |= frame.expert_next and status == 'S2_STOP'
    return outcomes


def _score_route(route, frames, poses, outcomes, seed):
    expert_xy = poses[:, :2]
    expert_arc = _arc(expert_xy)
    stations = {horizon: np.linspace(horizon / STATION_COUNT, horizon, STATION_COUNT) for horizon in HORIZONS_M}
    rows = []
    first = next((frame.step_index for frame in frames if frame.expert_next), None)
    for frame in frames:
        index = frame.frame_index
        expert = {str(horizon): _sample(expert_xy[index:], expert_arc[index:] - expert_arc[index], samples)
                  for horizon, samples in stations.items()}
        scores = {}
        for method, result in outcomes.items():
            output = result[frame.step_index]
            world = _world_path(output['path'], poses[index])
            distances = {}
            for horizon, samples in stations.items():
                predicted = None if world is None else _sample(world, _arc(world), samples)
                distances[str(horizon)] = _distance(expert[str(horizon)], predicted)
            scores[method] = {key: value for key, value in output.items() if key != 'path'}
            scores[method]['expert_station_error_m'] = distances
        rows.append({
            'step_index': frame.step_index,
            'frame_index': index,
            'frame_seed': seed_at(seed, route.scene_id, route.route_id, index),
            'expected_action': frame.expected.split(' ', 1)[0],
            'generated_action': frame.prediction.action,
            'first_action': frame.step_index == first,
            'after_early_done': frame.after_early_done,
            'expert_horizon': {key: reference is not None for key, reference in expert.items()},
            'methods': scores,
        })
    return rows


def _in_stratum(row, stratum):
    if stratum == 'all':
        return True
    if stratum == 'expert_next':
        return row['expected_action'] == 'NEXT'
    if stratum == 'terminal':
        return row['expected_action'] != 'NEXT'
    return row[stratum]


def _metric(grouped, horizon, methods, rng, replicates):
    scene_routes = defaultdict(list)
    available = dict.fromkeys(methods, 0)
    matched_frames = 0
    for scene, rows in grouped:
        values = [[row['methods'][method]['expert_station_error_m'][horizon] for method in methods]
                  for row in rows]
        for column, method in enumerate(methods):
            available[method] += sum(row[column] is not None for row in values)
        matched = [row for row in values if all(value is not None for value in row)]
        if matched:
            matched_frames += len(matched)
            scene_routes[scene].append(np.mean(matched, axis=0))
    scenes = np.asarray([np.mean(routes, axis=0) for routes in scene_routes.values()]).reshape(-1, len(methods))
    means = scenes.mean(axis=0).tolist() if len(scenes) else [None] * len(methods)
    return {
        'available_frames': available,
        'matched_frames': matched_frames,
        'matched_routes': sum(len(routes) for routes in scene_routes.values()),
        'matched_scenes': len(scenes),
        'scene_balanced_mean_m': dict(zip(methods, means)),
        'paired_differences_m': _paired_comparisons(scenes, rng, replicates, methods),
    }


def summarize(routes, bootstrap_replicates, seed):
    rng = np.random.default_rng(seed)
    report = {}
    for stratum in STRATA:
        grouped = [(route['scene_id'], [row for row in route['decisions'] if _in_stratum(row, stratum)])
                   for route in routes]
        rows = [row for _, group in grouped for row in group]
        coverage = {}
        for method in METHODS:
            results = [row['methods'][method] for row in rows]
            counts = Counter(result['status'] for result in results)
            coverage[method] = {
                'status_counts': dict(counts),
                'trajectory_rate': counts['TRAJECTORY'] / len(rows) if rows else None,
                's2_queries': sum(result['s2_reply'] is not None for result in results),
                'after_prior_s2_stop': sum(result['after_s2_stop'] for result in results),
            }
        metrics = {}
        for distance in HORIZONS_M:
            horizon = str(distance)
            metrics[horizon] = {
                'expert_horizon_frames': sum(row['expert_horizon'][horizon] for row in rows),
                'all_methods': _metric(grouped, horizon, METHODS, rng, bootstrap_replicates),
                'generated_pairs': {
                    method: _metric(grouped, horizon, (method, 'generated'), rng, bootstrap_replicates)
                    for method in METHODS if method != 'generated'
                },
            }
        report[stratum] = {
            'decisions': len(rows),
            'routes': sum(bool(group) for _, group in grouped),
            'generated_action_counts': dict(Counter(row['generated_action'] for row in rows)),
            'coverage': coverage,
            'expert_station_error_m': metrics,
        }
    return report


def evaluate(args, *, agent_factory=None):
    """Evaluate the specified diagnostic predictions with a raw NextDiT policy."""
    if type(args.seed) is not int or args.seed < 0 or type(args.bootstrap_replicates) is not int or args.bootstrap_replicates < 0:
        raise ValueError('Expected nonnegative seed and bootstrap replicate count')
    routes = select_routes(args.episodes, args.limit_per_scene)
    predictions, adapter = read_predictions(args.predictions, args.adapter, routes)
    if agent_factory is None:
        from internnav.agent.internvla_n1_agent_realworld import InternVLAN1AsyncAgent

        agent_factory = InternVLAN1AsyncAgent
    torch.manual_seed(args.seed)
    agent = agent_factory(SimpleNamespace(model_path=args.model, device=args.device,
                                          resize_w=384, resize_h=384, num_history=5, plan_step_gap=4))
    if (agent.model.get_system1_type() != 'nextdit_async' or agent._trajectory_selector is not None
            or agent._planning_memory is not None):
        raise ValueError('Expected raw async NextDiT with trajectory selection and learned planning memory disabled')
    manifest_cache = {}
    scored = []
    for route in routes:
        rgb, poses, full_instruction = _load_route(args.routes, route, manifest_cache)
        frames = _decision_frames(route, predictions, len(rgb))
        results = {
            method: _replay_method(agent, rgb, frames, method, route.examples[0].goal, full_instruction,
                                   args.seed, route.scene_id, route.route_id)
            for method in METHODS
        }
        scored.append({
            'scene_id': route.scene_id,
            'route_id': route.route_id,
            'episode_id': route.episode_id,
            'decisions': _score_route(route, frames, poses, results, args.seed),
        })
        print(f'Scored {route.scene_id}/{route.route_id}/{route.episode_id} ({len(frames)} decisions)',
              file=sys.stderr, flush=True)
    return {
        'model': args.model,
        'episodes': str(args.episodes),
        'predictions': str(args.predictions),
        'routes_root': str(args.routes),
        'adapter': adapter,
        'mode': 'self_history',
        'query_order': 'prefill',
        'limit_per_scene': args.limit_per_scene,
        'seed': args.seed,
        'bootstrap_replicates': args.bootstrap_replicates,
        'euler_steps': agent.s1_steps,
        'noise': agent.s1_noise.mode,
        'runtime': {key: os.environ[key] for key in RUNTIME_FLAGS if key in os.environ},
        'protocol': {
            'selection': 'Select physical routes by SHA-256 of the route ID within scene and use the smallest episode ID before reading predictions.',
            'history': 'Reset between method runs. Feed every original RGB through the query frame into visual history and clear the anchor before each query.',
            'generated': 'Pass only the parsed NEXT instruction. Diagnostic self-history uses outcomes from recorded expert attempts.',
            'early_done': 'Keep the expert clock fixed after a predicted DONE on an expert NEXT frame and report subsequent observations.',
            's2_stop': 'Record the reply and omit a trajectory on that frame. Continue replay at later decision frames.',
            'inputs': 'The navigator receives RGB and the selected text. Poses are used only for scoring.',
            'station_error': 'Mean world position gap to the recorded forward route at ten equal arc-length stations up to each horizon.',
            'aggregation': 'Compare the indicated methods on common valid decisions, average decisions within route and routes within scene, then bootstrap whole scenes.',
            'scope': 'Offline local trajectory proxy under recorded observations. No trajectories were executed.',
        },
        'scene_count': len({route['scene_id'] for route in scored}),
        'route_count': len(scored),
        'strata': summarize(scored, args.bootstrap_replicates, args.seed),
        'routes': scored,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, required=True, help='goal_diagnostics JSONL')
    parser.add_argument('--adapter', required=True, help='Diagnostic adapter label or checkpoint basename')
    parser.add_argument('--episodes', type=Path, required=True)
    parser.add_argument('--routes', type=Path, required=True, help='Root of raw IROS route RGB and poses')
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--limit-per-scene', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--bootstrap-replicates', type=int, default=2000)
    args = parser.parse_args()
    try:
        report = evaluate(args)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + '.tmp')
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        temporary.replace(args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
