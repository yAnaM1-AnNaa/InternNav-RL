"""Compare goal planners on the same recorded decision frames with different histories."""
import argparse
import json
import random
import re
import sys
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import islice, zip_longest
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.eval.aggregate_navigation import mean, quantile
from scripts.train.train_goal_lora import add_model_arguments, examples


MODES = ('teacher', 'history_free', 'self_history', 'goal_swap', 'image_free')
WORD = re.compile(r'[^\W_]+')
DIRECTION = re.compile(r'\b(left|right|straight|forward|ahead)\b', re.IGNORECASE)


@dataclass(frozen=True)
class Route:
    line: int
    episode_id: str
    route_id: str
    scene_id: str | None
    examples: tuple
    outcomes: tuple


def read_routes(path):
    grouped = defaultdict(list)
    for example in examples(path):
        grouped[example.episode_line].append(example)
    if not grouped:
        raise ValueError('No evaluation routes')
    with path.open(encoding='utf-8') as stream:
        for line_no, line in enumerate(stream, start=1):
            if line_no not in grouped:
                continue
            episode = json.loads(line)
            episode_id = episode.get('episode_id')
            episode_id = str(line_no if episode_id is None else episode_id)
            route_id = episode.get('route_id')
            scene = episode.get('scene_id')
            yield Route(line_no, episode_id, episode_id if route_id is None else str(route_id),
                        str(scene) if scene is not None and str(scene).strip() else None,
                        tuple(grouped[line_no]), tuple(step.get('outcome') for step in episode['steps']))


def direction(text):
    match = DIRECTION.search(text)
    if match is None:
        return None
    value = match.group().lower()
    return 'straight' if value in ('forward', 'ahead') else value


def token_f1(expected, generated):
    reference = Counter(WORD.findall(expected.casefold()))
    output = Counter(WORD.findall(generated.casefold()))
    size = sum(reference.values()) + sum(output.values())
    return 2 * sum((reference & output).values()) / size if size else 0.0


def goal_swaps(routes, seed):
    goals = sorted({route.examples[0].goal for route in routes})
    if len(goals) < 2:
        raise ValueError('goal_swap requires at least two distinct goals')
    random.Random(seed).shuffle(goals)
    return dict(zip(goals, goals[1:] + goals[:1]))


def prompt_key(example, mode, self_history, swaps):
    history = example.history
    if mode == 'self_history':
        history = self_history[-8:]
    elif mode == 'history_free':
        history = []
    goal = swaps[example.goal] if mode == 'goal_swap' else example.goal
    image = None if mode == 'image_free' else example.image
    return goal, tuple((item['step'], item['outcome']) for item in history), image


def attempts(history):
    return [dict(step=text, outcome=outcome) for text, outcome in history]


def prediction(route, example, outcome, mode, prompt, raw_text, self_history):
    from internnav.model.utils.goal_planner import decision

    goal, history, image = prompt
    expected_action = example.target.split(' ', 1)[0]
    expected_direction = direction(example.target[5:]) if expected_action == 'NEXT' else None
    try:
        text = decision(raw_text)
        action = text.split(' ', 1)[0]
    except ValueError:
        text, action = None, 'INVALID'
    generated_next = text[5:] if action == 'NEXT' else ''
    if mode == 'self_history' and generated_next and expected_action == 'NEXT':
        # The recorded outcome becomes available only on the next expert frame.
        self_history.append(dict(step=generated_next, outcome=outcome))
        del self_history[:-8]
    return dict(
        mode=mode, episode_line=route.line, episode_id=route.episode_id,
        route_id=route.route_id, scene_id=route.scene_id, step_index=example.step_index,
        goal=example.goal, input_goal=goal, history=attempts(history), expert_outcome=outcome,
        reference_image=str(example.image), input_image='constant_rgb_128' if image is None else str(image),
        expected=example.target, expected_action=expected_action, expected_direction=expected_direction,
        generated=raw_text, generated_action=action, generated_direction=direction(generated_next),
        next_token_f1=token_f1(example.target[5:], generated_next) if expected_action == 'NEXT' else None,
    )


def predict(routes, modes, generate, swaps):
    @lru_cache(maxsize=256)
    def greedy(goal, history, image):
        return generate(goal, attempts(history), image)

    for route in routes:
        self_history = []
        for example, outcome in zip(route.examples, route.outcomes):
            for mode in modes:
                prompt = prompt_key(example, mode, self_history, swaps)
                yield prediction(route, example, outcome, mode, prompt, greedy(*prompt), self_history)


def predict_batched(routes, modes, generate_batch, swaps, batch_size):
    cache = OrderedDict()
    remaining_routes = iter(routes)
    while group := tuple(islice(remaining_routes, batch_size)):
        histories = [[] for _ in group]
        buffers = [[] for _ in group]
        frames = (zip(route.examples, route.outcomes) for route in group)
        for frame in zip_longest(*frames):
            active = [(index, *item) for index, item in enumerate(frame) if item is not None]
            pending = [
                (index, example, outcome, mode, prompt_key(example, mode, histories[index], swaps))
                for mode in modes for index, example, outcome in active
            ]

            results = {}
            missing = []
            for prompt in dict.fromkeys(item[-1] for item in pending):
                if prompt in cache:
                    cache.move_to_end(prompt)
                    results[prompt] = cache[prompt]
                else:
                    missing.append(prompt)
            for offset in range(0, len(missing), batch_size):
                chunk = missing[offset:offset + batch_size]
                for prompt, result in zip(chunk, generate_batch(chunk), strict=True):
                    results[prompt] = cache[prompt] = result
                    if len(cache) > 256:
                        cache.popitem(last=False)

            for index, example, outcome, mode, prompt in pending:
                buffers[index].append(prediction(
                    group[index], example, outcome, mode, prompt, results[prompt], histories[index],
                ))
        for rows in buffers:
            yield from rows


def generate_decisions(model, processor, prompts, load_image):
    import torch
    from torch.nn.utils.rnn import pad_sequence

    from internnav.model.utils.goal_planner import GOAL_MAX_NEW_TOKENS, encode_goal

    features = [encode_goal(processor, goal, attempts(history), load_image(image), 'cpu')
                for goal, history, image in prompts]
    batch = {
        'input_ids': pad_sequence([row['input_ids'][0] for row in features], batch_first=True,
                                  padding_value=processor.tokenizer.pad_token_id, padding_side='left'),
        'attention_mask': pad_sequence([row['attention_mask'][0] for row in features], batch_first=True,
                                       padding_side='left'),
        'pixel_values': torch.cat([row['pixel_values'] for row in features]),
        'image_grid_thw': torch.cat([row['image_grid_thw'] for row in features]),
    }
    batch = {name: tensor.to(model.device) for name, tensor in batch.items()}
    kwargs = {}
    if getattr(type(model.config), 'model_type', None) == 'internvla_n1':
        kwargs['suppress_tokens'] = [151667]

    # Transformers 4.51 Qwen calculates mRoPE from the original 2D mask and image grids
    # in its prefill forward. It applies the per-row offsets to cached decode positions.
    ids = model.generate(
        **batch, do_sample=False, max_new_tokens=GOAL_MAX_NEW_TOKENS,
        use_cache=True, return_dict_in_generate=False, **kwargs,
    )
    sequences = ids[:, batch['input_ids'].shape[1]:].tolist()
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
    for index, sequence in enumerate(sequences):
        # Generation pads an early-finished row until the last row finishes.
        end = next((i + 1 for i, token in enumerate(sequence) if token in eos_ids), len(sequence))
        sequences[index] = sequence[:end]
    return processor.tokenizer.batch_decode(sequences, skip_special_tokens=True)


def episode_metrics(rows):
    terminal = rows[-1]
    first_done = next((row['step_index'] for row in rows if row['generated_action'] == 'DONE'), None)
    done = sum(row['generated_action'] == 'DONE' for row in rows)
    true_done = terminal['generated_action'] == terminal['expected_action'] == 'DONE'
    has_done_reference = terminal['expected_action'] == 'DONE'
    directions = [(row['expected_direction'], row['generated_direction']) for row in rows
                  if row['expected_direction'] is not None]
    metrics = dict(
        valid_format_rate=mean([row['generated_action'] != 'INVALID' for row in rows]),
        action_accuracy=mean([row['generated_action'] == row['expected_action'] for row in rows]),
        done_precision=true_done / done if done else None,
        done_recall=int(true_done) if has_done_reference else None,
        early_stop_rate=int(first_done is not None and first_done < terminal['step_index']),
        first_done_at_endpoint_rate=int(first_done == terminal['step_index']) if has_done_reference else None,
        next_token_f1=mean([row['next_token_f1'] for row in rows if row['next_token_f1'] is not None]),
        next_direction_accuracy=mean([output == expected for expected, output in directions]),
    )
    for expected in ('left', 'right', 'straight'):
        metrics[f'next_{expected}_accuracy'] = mean([output == expected for reference, output in directions
                                                     if reference == expected])
    return metrics


def macro(values):
    return {name: mean([metrics[name] for metrics in values if metrics[name] is not None]) for name in values[0]}


def route_metrics(rows):
    episodes = defaultdict(list)
    for row in rows:
        episodes[row['episode_line']].append(row)
    routes = defaultdict(list)
    for episode in episodes.values():
        key = episode[0]['scene_id'], episode[0]['route_id']
        routes[key].append(episode_metrics(episode))
    return {key: macro(values) for key, values in routes.items()}


def paired_bootstrap(baseline, comparison, replicates, seed):
    """Sample whole scenes with replacement, keeping each route's paired difference together."""
    matched = [key for key in baseline if key in comparison]
    result = {}
    for metric in next(iter(baseline.values())):
        diffs = [(key[0], comparison[key][metric] - baseline[key][metric]) for key in matched
                 if comparison[key][metric] is not None and baseline[key][metric] is not None]
        clusters = defaultdict(list)
        for scene, value in diffs:
            if scene is not None:
                clusters[scene].append(value)
        interval = None
        if len(clusters) >= 2 and all(scene is not None for scene, _ in diffs) and replicates:
            rng = random.Random(seed)
            totals = [(sum(clusters[scene]), len(clusters[scene])) for scene in sorted(clusters)]
            samples = []
            for _ in range(replicates):
                draw = rng.choices(totals, k=len(totals))
                samples.append(sum(total for total, _ in draw) / sum(size for _, size in draw))
            samples.sort()
            interval = [quantile(samples, 0.025), quantile(samples, 0.975)]
        result[metric] = dict(delta=mean([value for _, value in diffs]), paired_routes=len(diffs),
                              paired_scenes=len(clusters), ci95=interval)
    return result


def summarize(rows, adapter_names, modes, replicates, seed):
    per_condition = {key: route_metrics(condition_rows) for key, condition_rows in rows.items()}
    conditions = []
    comparisons = []
    reference_adapter = 'base' if 'base' in adapter_names else adapter_names[0]
    reference_mode = 'teacher' if 'teacher' in modes else modes[0]
    for (adapter, mode), metrics in per_condition.items():
        condition_rows = rows[adapter, mode]
        conditions.append(dict(adapter=adapter, mode=mode, decisions=len(condition_rows), routes=len(metrics),
                               scenes=len({scene for scene, _ in metrics if scene is not None}),
                               generated_actions=dict(Counter(row['generated_action'] for row in condition_rows)),
                               route_macro=macro(list(metrics.values())),
                               routes_with_metric={name: sum(values[name] is not None for values in metrics.values())
                                                   for name in next(iter(metrics.values()))}))
        baselines = []
        if mode != reference_mode:
            baselines.append((adapter, reference_mode))
        if adapter != reference_adapter:
            baselines.append((reference_adapter, mode))
        for baseline in baselines:
            comparisons.append(dict(baseline=dict(adapter=baseline[0], mode=baseline[1]),
                                    comparison=dict(adapter=adapter, mode=mode),
                                    metrics=paired_bootstrap(per_condition[baseline], metrics, replicates, seed)))
    return dict(reference_adapter=reference_adapter, reference_mode=reference_mode,
                conditions=conditions, comparisons=comparisons)


def evaluate(args, summary_path):
    import torch
    from PIL import Image

    from internnav.model.utils.goal_lora import GoalLoRA, load_goal_model
    from internnav.model.utils.goal_planner import encode_goal, generate_decision

    routes = list(read_routes(args.episodes))
    swaps = goal_swaps(routes, args.seed) if 'goal_swap' in args.modes else {}
    model, processor = load_goal_model(args.model, backend=args.backend, device=args.device,
                                       attn_implementation=args.attn_implementation)
    if args.vectorized_vision:
        from internnav.model.basemodel.internvla_n1.vision_sdpa import install_vectorized_vision_sdpa

        install_vectorized_vision_sdpa(model)
    adapters = {'base': None} if args.base else {}
    adapters.update({f'adapter:{path}': path for path in args.adapter})
    blank = Image.new('RGB', (384, 384), (128, 128, 128))

    @lru_cache(maxsize=64)
    def load_image(path):
        if path is None:
            return blank
        with Image.open(path) as image:
            return image.convert('RGB').resize((384, 384))

    def generate(goal, history, path):
        batch = encode_goal(processor, goal, history, load_image(path), model.device)
        return generate_decision(model, processor, batch)

    def generate_batch(prompts):
        return generate_decisions(model, processor, prompts, load_image)

    rows = defaultdict(list)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8') as output, torch.inference_mode():
        for name, path in adapters.items():
            print(f'evaluating {name} across {len(routes)} episodes', file=sys.stderr, flush=True)
            adapter = None if path is None else GoalLoRA.load(model, path)
            with GoalLoRA.activate(adapter):
                predictions = (predict(routes, args.modes, generate, swaps) if args.batch_size == 1 else
                               predict_batched(routes, args.modes, generate_batch, swaps, args.batch_size))
                for row in predictions:
                    output.write(json.dumps(dict(adapter=name, **row), ensure_ascii=False, allow_nan=False) + '\n')
                    rows[name, row['mode']].append(row)
            output.flush()
            del adapter

    summary = dict(
        model=args.model, episodes=str(args.episodes), predictions=str(args.output), backend=args.backend,
        attn_implementation=args.attn_implementation, batch_size=args.batch_size,
        vectorized_vision=args.vectorized_vision, seed=args.seed, bootstrap_replicates=args.bootstrap_samples,
        modes=args.modes, adapter_paths={name: str(path) if path is not None else None for name, path in adapters.items()},
        protocol={
            'frames': 'All recorded expert frames, including frames after an early predicted DONE.',
            'self_history': 'Last eight valid predicted NEXT texts, with outcomes inherited from the corresponding expert attempts.',
            'image_free': 'Constant gray RGB image, retaining the same visual input layout.',
            'next_token_f1': 'Case-folded word multiset F1 on all reference NEXT frames, zero for invalid or other actions.',
            'next_direction_accuracy': 'Compare the first left/right/straight/forward/ahead cue on reference NEXT frames with a cue.',
            'early_stop_rate': 'First predicted DONE occurs before the final recorded frame.',
            'first_done_at_endpoint_rate': 'First predicted DONE is on the final frame of a reference-DONE episode.',
            'route_macro': 'Mean over routes with a defined metric; episodes sharing a route are averaged first.',
            'bootstrap': 'Comparison minus baseline by matched route. 95% percentile intervals resample whole scenes. '
                         'No interval is reported with missing scene IDs or fewer than two contributing scenes.',
        },
        **summarize(rows, list(adapters), args.modes, args.bootstrap_samples, args.seed),
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument('--episodes', type=Path, required=True, help='Held-out train_goal_lora JSONL format')
    parser.add_argument('--adapter', type=Path, action='append', default=[], help='GoalLoRA checkpoint, repeat to compare')
    parser.add_argument('--base', action='store_true', help='Include the unadapted base')
    parser.add_argument('--output', type=Path, required=True, help='Raw per-decision JSONL')
    parser.add_argument('--summary', type=Path, help='Summary JSON path (default: summary.json beside output)')
    parser.add_argument('--modes', choices=MODES, nargs='+', default=list(MODES[:3]))
    parser.add_argument('--batch-size', type=int, default=1, help='Maximum prompts per generation call')
    parser.add_argument('--vectorized-vision', action='store_true', help='Enable vectorized vision masks for SDPA')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--bootstrap-samples', type=int, default=2000)
    args = parser.parse_args()
    if not args.adapter and not args.base:
        parser.error('Provide at least one --adapter or --base')
    if len(set(args.modes)) != len(args.modes) or len({path.resolve() for path in args.adapter}) != len(args.adapter):
        parser.error('Specify each mode and adapter once')
    if args.bootstrap_samples < 0:
        parser.error('--bootstrap-samples must be nonnegative')
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    if args.vectorized_vision and args.attn_implementation != 'sdpa':
        parser.error('--vectorized-vision requires --attn-implementation sdpa')
    summary_path = args.summary or args.output.with_name('summary.json')
    paths = (args.episodes, args.output, summary_path, *args.adapter)
    if len({path.resolve() for path in paths}) != len(paths):
        parser.error('Episodes, predictions, summary, and adapters must use distinct paths')
    evaluate(args, summary_path)


if __name__ == '__main__':
    main()
