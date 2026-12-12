"""Test completion decisions by changing only the visual input after an expert attempt."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.eval.goal_diagnostics import Route, attempts, generate_decisions, macro, paired_bootstrap, read_routes
from scripts.train.train_goal_lora import add_model_arguments


VIEWS = ('endpoint', 'failure', 'initial', 'gray')
MIN_DISPLACEMENT_M = 2.0


@dataclass(frozen=True)
class Intervention:
    route: Route
    images: tuple
    history: tuple
    displacement_m: float | None


@lru_cache(maxsize=64)
def load_positions(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as state:
        poses = state['poses']
    if poses.ndim != 2 or poses.shape[1] != 3 or not np.isfinite(poses).all():
        raise ValueError(f'{path} must contain finite (x, y, heading) poses')
    return poses[:, :2]


def planar_displacement(routes_root, route, start, endpoint):
    import numpy as np

    try:
        start_frame, end_frame = int(start.stem), int(endpoint.stem)
    except ValueError as cause:
        raise ValueError(f'Expected numeric IROS image stems, got {start.name} and {endpoint.name}') from cause
    path = routes_root / route.scene_id / route.route_id / 'state.npz'
    positions = load_positions(path)
    if not 0 <= start_frame < end_frame < len(positions):
        raise ValueError(f'Expected increasing frame indices within {path}, got {start_frame} and {end_frame}')
    return float(np.linalg.norm(positions[end_frame] - positions[start_frame]))


def read_interventions(episodes, routes_root=None):
    eligible, excluded = [], Counter()
    for route in read_routes(episodes):
        terminal = route.examples[-1]
        if route.scene_id is None:
            raise ValueError(f'{episodes}:{route.line}: expected an IROS scene ID')
        if terminal.target != 'DONE':
            excluded['terminal_not_done'] += 1
            continue
        if len(route.examples) < 2:
            excluded['missing_final_attempt'] += 1
            continue
        if route.outcomes[-2] != 'stop':
            excluded['last_attempt_without_stop'] += 1
            continue
        failure, endpoint = route.examples[-2].image, terminal.image
        displacement = planar_displacement(routes_root, route, failure, endpoint) if routes_root is not None else None
        history = tuple((item['step'], item['outcome']) for item in terminal.history)
        eligible.append(Intervention(route, (endpoint, failure, route.examples[0].image, None), history, displacement))
    return eligible, excluded


def predict(interventions, generate, batch_size):
    from internnav.model.utils.goal_planner import decision

    cache = {}
    for offset in range(0, len(interventions), batch_size):
        group = interventions[offset:offset + batch_size]
        requests = [(item, view, (item.route.examples[-1].goal, item.history, image))
                    for item in group for view, image in zip(VIEWS, item.images, strict=True)]
        missing = list(dict.fromkeys(prompt for _, _, prompt in requests if prompt not in cache))
        for start in range(0, len(missing), batch_size):
            chunk = missing[start:start + batch_size]
            cache.update(zip(chunk, generate(chunk), strict=True))
        for item, view, prompt in requests:
            route = item.route
            goal, history, image = prompt
            generated = cache[prompt]
            try:
                action = decision(generated).split(' ', 1)[0]
            except ValueError:
                action = 'INVALID'
            yield dict(
                episode_line=route.line, episode_id=route.episode_id, route_id=route.route_id, scene_id=route.scene_id,
                view=view, goal=goal, history=attempts(history),
                input_image='constant_rgb_128' if image is None else str(image),
                final_attempt_displacement_m=item.displacement_m,
                generated=generated, generated_action=action,
            )


def episode_metrics(actions):
    metrics = {}
    for view in VIEWS:
        action = actions[view]
        for name in ('DONE', 'NEXT', 'INVALID'):
            metrics[f'{view}_{name.lower()}_rate'] = int(action == name)
    endpoint_done = actions['endpoint'] == 'DONE'
    for control in VIEWS[1:]:
        metrics[f'{control}_pair_correct_rate'] = int(endpoint_done and actions[control] in ('NEXT', 'BLOCKED'))
        metrics[f'{control}_done_sensitivity'] = int(endpoint_done) - int(actions[control] == 'DONE')
    return metrics


def route_metrics(rows):
    episodes = defaultdict(dict)
    for row in rows:
        key = row['scene_id'], row['route_id'], row['episode_line']
        episodes[key][row['view']] = row['generated_action']
    scores = defaultdict(list)
    for (scene, route, _), actions in episodes.items():
        scores[scene, route].append(episode_metrics(actions))
    return {key: macro(values) for key, values in scores.items()}


def summarize(rows, replicates, seed):
    reference_adapter = next(iter(rows))
    per_adapter = {adapter: route_metrics(predictions) for adapter, predictions in rows.items()}
    names = episode_metrics(dict.fromkeys(VIEWS, 'INVALID'))
    conditions, comparisons = [], []
    for adapter, scores in per_adapter.items():
        counts = dict(episodes=len(rows[adapter]) // len(VIEWS), routes=len(scores),
                      scenes=len({scene for scene, _ in scores}))
        route_macro = macro(list(scores.values())) if scores else dict.fromkeys(names)
        sensitivities = {}
        for control in VIEWS[1:]:
            baseline = {key: {'done_rate': values[f'{control}_done_rate']} for key, values in scores.items()}
            endpoint = {key: {'done_rate': values['endpoint_done_rate']} for key, values in scores.items()}
            sensitivities[control] = (paired_bootstrap(baseline, endpoint, replicates, seed)['done_rate'] if scores else
                                      dict(delta=None, paired_routes=0, paired_scenes=0, ci95=None))
        conditions.append(dict(adapter=adapter, **counts, route_macro=route_macro, paired_done_sensitivity=sensitivities))
        if adapter != reference_adapter:
            baseline = per_adapter[reference_adapter]
            metrics = paired_bootstrap(baseline, scores, replicates, seed) if baseline else {
                name: dict(delta=None, paired_routes=0, paired_scenes=0, ci95=None) for name in names
            }
            comparisons.append(dict(baseline=reference_adapter, comparison=adapter, metrics=metrics))
    return dict(reference_adapter=reference_adapter, conditions=conditions, comparisons=comparisons)


def evaluate(args, summary_path):
    import torch
    from PIL import Image

    from internnav.model.utils.goal_lora import GoalLoRA, load_goal_model
    from internnav.model.utils.goal_planner import encode_goal, generate_decision

    interventions, excluded = read_interventions(args.episodes, args.routes)
    if not interventions:
        raise ValueError(f'No eligible endpoint and stopped-attempt pairs in {args.episodes}: {dict(excluded)}')
    model, processor = load_goal_model(args.model, backend=args.backend, device=args.device,
                                       attn_implementation=args.attn_implementation)
    if args.vectorized_vision:
        from internnav.model.basemodel.internvla_n1.vision_sdpa import install_vectorized_vision_sdpa

        install_vectorized_vision_sdpa(model)
    blank = Image.new('RGB', (384, 384), (128, 128, 128))

    @lru_cache(maxsize=64)
    def load_image(path):
        if path is None:
            return blank
        with Image.open(path) as image:
            return image.convert('RGB').resize((384, 384))

    def generate(prompts):
        if args.batch_size == 1:
            [(goal, history, path)] = prompts
            batch = encode_goal(processor, goal, attempts(history), load_image(path), model.device)
            return [generate_decision(model, processor, batch)]
        return generate_decisions(model, processor, prompts, load_image)

    rows = {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8') as output, torch.inference_mode():
        for path in args.adapter:
            name = f'adapter:{path}'
            print(f'evaluating {name} across {len(interventions)} episode pairs', file=sys.stderr, flush=True)
            adapter = GoalLoRA.load(model, path)
            rows[name] = []
            with GoalLoRA.activate(adapter):
                for row in predict(interventions, generate, args.batch_size):
                    output.write(json.dumps(dict(adapter=name, **row), ensure_ascii=False, allow_nan=False) + '\n')
                    rows[name].append(row)
            output.flush()
            del adapter

    results = {'all': summarize(rows, args.bootstrap_samples, args.seed)}
    if args.routes is not None:
        displaced = {name: [row for row in predictions if row['final_attempt_displacement_m'] >= MIN_DISPLACEMENT_M]
                     for name, predictions in rows.items()}
        results['displacement_ge_2m'] = summarize(displaced, args.bootstrap_samples, args.seed)

    summary = dict(
        model=args.model, episodes=str(args.episodes), predictions=str(args.output), backend=args.backend,
        routes_root=None if args.routes is None else str(args.routes),
        attn_implementation=args.attn_implementation, batch_size=args.batch_size,
        vectorized_vision=args.vectorized_vision, seed=args.seed, bootstrap_replicates=args.bootstrap_samples,
        eligible_episodes=len(interventions), excluded_episodes=dict(excluded),
        protocol={
            'prompt': 'Keep the goal and the last eight expert NEXT attempts fixed, including the final attempt with a '
                      'stop outcome in the IROS decisions manifest. Supply only the selected current image with each prompt.',
            'endpoint': 'The final recorded observation of a reference-DONE episode.',
            'failure': 'The final NEXT decision image, reused as if the final attempt had stopped at its starting point.',
            'initial': 'The first recorded decision image, which may coincide with the failure image.',
            'gray': 'A constant RGB image with value 128, preserving the visual input layout.',
            'pair_correct_rate': 'Endpoint DONE and a valid NEXT or BLOCKED response to the paired control image.',
            'done_sensitivity': 'Endpoint DONE rate minus the DONE rate for the paired control. failure_done_rate is '
                                'the proxy false-positive rate for the failed-attempt image.',
            'displacement': 'Euclidean x-y displacement in meters from the final NEXT image to the recorded endpoint. '
                            'Displacement is used only to filter the subset.',
            'route_macro': 'Average episodes within each scene and route, then give every route equal weight.',
            'bootstrap': 'Paired route differences with 95% percentile intervals from resampled whole scenes. '
                         'Intervals require at least two scenes and a positive replicate count.',
            'scope': 'Recorded endpoints and swapped images are proxy conditions for completion. This experiment '
                     'does not measure absolute success accuracy or execute the counterfactual actions.',
        },
        results=results,
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument('--episodes', type=Path, required=True, help='Held-out IROS decision JSONL')
    parser.add_argument('--routes', type=Path, help='IROS recordings for the displacement subset')
    parser.add_argument('--adapter', type=Path, action='append', required=True,
                        help='GoalLoRA checkpoint, repeat to compare against the first')
    parser.add_argument('--output', type=Path, required=True, help='Raw predictions JSONL')
    parser.add_argument('--summary', type=Path, help='Summary JSON, defaulting to summary.json beside the output')
    parser.add_argument('--batch-size', type=int, default=1, help='Maximum prompts per generation call')
    parser.add_argument('--vectorized-vision', action='store_true', help='Enable vectorized vision masks for SDPA')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--bootstrap-samples', type=int, default=2000)
    args = parser.parse_args()
    if args.bootstrap_samples < 0 or args.batch_size < 1:
        parser.error('Expected a positive batch size and a nonnegative bootstrap sample count')
    if args.vectorized_vision and args.attn_implementation != 'sdpa':
        parser.error('--vectorized-vision requires --attn-implementation sdpa')
    summary_path = args.summary or args.output.with_name('summary.json')
    paths = (args.episodes, args.output, summary_path, *args.adapter)
    if len({path.resolve() for path in paths}) != len(paths):
        parser.error('Episodes, predictions, summary, and adapters must use distinct paths')
    evaluate(args, summary_path)


if __name__ == '__main__':
    main()
