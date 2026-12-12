"""Rescore frozen goal-planner decisions against gray and optional previous image controls."""

import argparse
import json
import math
import sys
from collections import defaultdict
from functools import lru_cache
from itertools import groupby
from pathlib import Path, PurePosixPath

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.eval.goal_diagnostics import macro, paired_bootstrap
from scripts.train.train_goal_lora import add_model_arguments


SCORES = ('s_current', 's_gray', 's_delta')
POLICIES = ('original_done', 'gated_done')
STOP_OUTCOMES = ('correct', 'false_accept_before_endpoint', 'abstained_first_done', 'missed_no_done')


def adapter_filename(name):
    return PurePosixPath(str(name).removeprefix('adapter:').replace('\\', '/')).name


def read_predictions(path, adapters):
    names = [adapter_filename(adapter) for adapter in adapters]
    if len(set(names)) != len(names):
        raise ValueError('Adapter filenames must be unique to match prediction records')
    records = {name: [] for name in names}
    source_names = {}
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get('mode') != 'self_history':
                continue
            source = row['adapter']
            name = adapter_filename(source)
            if name in records:
                if source_names.setdefault(name, source) != source:
                    raise ValueError(f'Ambiguous adapter filename in predictions: {name}')
                records[name].append(row)
    for name, rows in records.items():
        if not rows:
            raise ValueError(f'No self_history predictions found for {name} in {path}')
        for steps in episode_rows(rows).values():
            if ([row['step_index'] for row in steps] != list(range(len(steps)))
                    or steps[-1]['expected_action'] not in ('DONE', 'BLOCKED')):
                raise ValueError(f'Expected all recorded steps through the terminal frame in {path} for {name}, '
                                 f'episode line {steps[-1]["episode_line"]}')
    return records


def score_tokens(tokenizer):
    done = tokenizer.encode('DONE', add_special_tokens=False)
    next_action = tokenizer.encode('NEXT', add_special_tokens=False)
    if not done or not next_action or done[0] == next_action[0]:
        raise ValueError('DONE and NEXT must have distinct first token IDs')
    return done[0], next_action[0]


def score_batch(model, processor, prompts, load_image, token_ids):
    import torch
    from torch.nn.utils.rnn import pad_sequence

    from internnav.model.utils.goal_planner import encode_goal

    features = [encode_goal(processor, goal, history, load_image(image), 'cpu')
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
    with torch.inference_mode():
        if getattr(type(model.config), 'model_type', None) == 'internvla_n1':
            logits = model(**batch, use_cache=False, return_dict=True, logits_to_keep=1).logits
        else:
            # Stock Qwen2.5-VL 4.51 applies its head to the whole prompt by default.
            hook = model.lm_head.register_forward_pre_hook(lambda module, args: (args[0][:, -1:, :],))
            try:
                logits = model(**batch, use_cache=False, return_dict=True).logits
            finally:
                hook.remove()
        if logits.shape[1] != 1:
            raise RuntimeError('Expected one logits position per prompt')
        done, next_action = token_ids
        scores = logits[:, 0, [done, next_action]].float()
        return (scores[:, 0] - scores[:, 1]).tolist()


def score_prompts(prompts, score, batch_size):
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start:start + batch_size]
        yield from (value for _, value in zip(chunk, score(chunk), strict=True))


def rescore(rows, score, batch_size, *, previous_view=False):
    from internnav.model.utils.goal_planner import decision

    images = {(row['scene_id'], row['route_id'], row['episode_line'], row['step_index']): row['reference_image']
              for row in rows} if previous_view else {}
    for offset in range(0, len(rows), batch_size):
        group = rows[offset:offset + batch_size]
        prompts = [(row['input_goal'], row['history'], image) for row in group
                   for image in (Path(row['reference_image']), None)]
        scores = list(score_prompts(prompts, score, batch_size))
        previous_images = [images.get((row['scene_id'], row['route_id'], row['episode_line'], row['step_index'] - 1))
                           for row in group]
        previous_prompts = [(row['input_goal'], row['history'], Path(image))
                            for row, image in zip(group, previous_images, strict=True) if image is not None]
        previous_scores = iter(list(score_prompts(previous_prompts, score, batch_size)))
        for row, current, gray, prior in zip(group, scores[::2], scores[1::2], previous_images, strict=True):
            if not math.isfinite(current) or not math.isfinite(gray):
                raise ValueError(f'Nonfinite evidence score on episode line {row["episode_line"]}, step {row["step_index"]}')
            try:
                original_done = decision(row['generated']) == 'DONE'
            except ValueError:
                original_done = False
            result = dict(row, s_current=current, s_gray=gray, s_delta=current - gray,
                          original_done=original_done, gated_done=original_done and current > gray)
            if previous_view:
                previous = None if prior is None else next(previous_scores)
                if previous is not None and not math.isfinite(previous):
                    raise ValueError(f'Nonfinite previous-view score on episode line {row["episode_line"]}, '
                                     f'step {row["step_index"]}')
                result.update(previous_image=prior, s_previous=previous,
                              s_step_delta=None if previous is None else current - previous,
                              step_gated_done=original_done and (previous is None or current > previous))
            yield result


def episode_rows(rows):
    episodes = defaultdict(list)
    for row in rows:
        episodes[row['scene_id'], row['route_id'], row['episode_line']].append(row)
    return {key: sorted(steps, key=lambda step: step['step_index']) for key, steps in episodes.items()}


def completion(episodes, policy):
    routes = defaultdict(list)
    for (scene, route, _), steps in episodes.items():
        if steps[-1]['expected_action'] != 'DONE':
            continue
        terminal = steps[-1]['step_index']
        first = next((row['step_index'] for row in steps if row[policy]), None)
        routes[scene, route].append(dict(
            first_done_at_endpoint_rate=int(first == terminal),
            early_done_rate=int(first is not None and first < terminal),
            missed_done_rate=int(first is None),
            endpoint_done_rate=int(steps[-1][policy]),
        ))
    return {key: macro(values) for key, values in routes.items()}


def stop_on_first_done(episodes, policy):
    routes = defaultdict(list)
    for (scene, route, _), steps in episodes.items():
        if steps[-1]['expected_action'] != 'DONE':
            continue
        first = next((row for row in steps if row['original_done']), None)
        if first is None:
            outcome = 'missed_no_done'
        elif not first[policy]:
            outcome = 'abstained_first_done'
        elif first['step_index'] == steps[-1]['step_index']:
            outcome = 'correct'
        else:
            outcome = 'false_accept_before_endpoint'
        routes[scene, route].append({name: int(name == outcome) for name in STOP_OUTCOMES})
    scores = {}
    for key, observations in routes.items():
        values = macro(observations)
        accepted = values['correct'] + values['false_accept_before_endpoint']
        values['accepted_precision'] = values['correct'] / accepted if accepted else None
        scores[key] = values
    return scores


def gate_agreement(episodes):
    """Compare the two gates when both score the first original DONE in a reference-DONE episode."""
    names = ('both_accept', 'gray_accept_only', 'previous_accept_only', 'both_reject')
    routes = {position: defaultdict(list) for position in ('before_endpoint', 'at_endpoint')}
    for (scene, route, _), steps in episodes.items():
        if steps[-1]['expected_action'] != 'DONE':
            continue
        first = next((row for row in steps if row['original_done']), None)
        if first is None or first['s_previous'] is None:
            continue
        position = 'at_endpoint' if first['step_index'] == steps[-1]['step_index'] else 'before_endpoint'
        gray, previous = first['gated_done'], first['step_gated_done']
        routes[position][scene, route].append(dict(
            both_accept=int(gray and previous), gray_accept_only=int(gray and not previous),
            previous_accept_only=int(previous and not gray), both_reject=int(not gray and not previous),
        ))
    return {
        position: dict(episodes=sum(len(values) for values in scores.values()), routes=len(scores),
                       route_macro=macro([macro(values) for values in scores.values()]) if scores else dict.fromkeys(names))
        for position, scores in routes.items()
    }


def auroc(rows, score):
    """Count positive/negative wins and half-credit for ties."""
    ordered = sorted(rows, key=lambda row: row[score])
    positives, negatives, wins = 0, 0, 0.0
    for _, tied in groupby(ordered, key=lambda row: row[score]):
        labels = [row['expected_action'] == 'DONE' for row in tied]
        positive = sum(labels)
        negative = len(labels) - positive
        wins += positive * (negatives + 0.5 * negative)
        positives += positive
        negatives += negative
    return wins / (positives * negatives) if positives and negatives else None


def terminal_detection(episodes, replicates, seed, *, exclude_first=False, previous_view=False):
    score_names = (*SCORES, 's_previous', 's_step_delta') if exclude_first and previous_view else SCORES
    frames, routes = [], defaultdict(list)
    for (scene, route, _), steps in episodes.items():
        selected = steps[1:] if exclude_first else steps
        frames.extend(selected)
        routes[scene, route].append({score: auroc(selected, score) for score in score_names})
    route_scores = {key: macro(values) for key, values in routes.items()}
    baseline = {key: {'auroc': values['s_current']} for key, values in route_scores.items()}
    comparisons = {}
    for score in score_names[1:]:
        comparison = {key: {'auroc': values[score]} for key, values in route_scores.items()}
        comparisons[score] = paired_bootstrap(baseline, comparison, replicates, seed)['auroc']
    result = dict(
        frames=len(frames), positive_frames=sum(row['expected_action'] == 'DONE' for row in frames),
        pooled_frame_auroc={score: auroc(frames, score) for score in score_names},
        route_macro_within_episode_auroc=macro(list(route_scores.values())),
        route_macro_differences_vs_current=comparisons,
    )
    if 's_step_delta' in score_names:
        gray = {key: {'auroc': values['s_delta']} for key, values in route_scores.items()}
        previous = {key: {'auroc': values['s_step_delta']} for key, values in route_scores.items()}
        result['route_macro_step_delta_vs_gray_delta'] = paired_bootstrap(gray, previous, replicates, seed)['auroc']
    return result


def summarize(records, replicates, seed, *, previous_view=False):
    policies = (*POLICIES, 'step_gated_done') if previous_view else POLICIES
    conditions, comparisons, per_adapter, per_adapter_stop = [], [], {}, {}
    for name, rows in records.items():
        episodes = episode_rows(rows)
        scores = {policy: completion(episodes, policy) for policy in policies}
        stop_scores = {policy: stop_on_first_done(episodes, policy) for policy in policies}
        per_adapter[name] = scores
        per_adapter_stop[name] = stop_scores
        if scores['original_done']:
            gating = paired_bootstrap(scores['original_done'], scores['gated_done'], replicates, seed)
        else:
            gating = None
        stops = {}
        stop_differences = []
        for i, (policy, values) in enumerate(stop_scores.items()):
            stops[policy] = dict(route_macro=macro(list(values.values())) if values else None,
                                 routes_with_accepted_precision=sum(row['accepted_precision'] is not None
                                                                    for row in values.values()))
            for baseline_policy in policies[:i]:
                baseline = stop_scores[baseline_policy]
                stop_differences.append(dict(
                    baseline=baseline_policy, comparison=policy,
                    metrics=paired_bootstrap(baseline, values, replicates, seed) if baseline else None,
                ))
        condition = dict(
            adapter=name, episodes=len(episodes), reference_done_episodes=sum(
                steps[-1]['expected_action'] == 'DONE' for steps in episodes.values()),
            reference_done_routes=len(scores['original_done']),
            completion={policy: macro(list(values.values())) if values else None for policy, values in scores.items()},
            completion_gating_difference=gating,
            stop_on_first_done=stops,
            stop_on_first_done_differences=stop_differences,
            terminal_detection={
                'all_frames': terminal_detection(episodes, replicates, seed),
                'excluding_first_frame': terminal_detection(episodes, replicates, seed,
                                                            exclude_first=True, previous_view=previous_view),
            },
        )
        if previous_view:
            condition['completion_step_gating_difference'] = (
                paired_bootstrap(scores['original_done'], scores['step_gated_done'], replicates, seed)
                if scores['original_done'] else None
            )
            condition['first_done_gate_agreement'] = gate_agreement(episodes)
        conditions.append(condition)
    reference = next(iter(per_adapter))
    baseline = per_adapter[reference]
    baseline_stop = per_adapter_stop[reference]
    for name, scores in per_adapter.items():
        if name != reference:
            comparisons.append(dict(
                baseline=reference, comparison=name,
                completion={policy: paired_bootstrap(baseline[policy], values, replicates, seed) if baseline[policy]
                            else None for policy, values in scores.items()},
                stop_on_first_done={
                    policy: paired_bootstrap(baseline_stop[policy], values, replicates, seed) if baseline_stop[policy] else None
                    for policy, values in per_adapter_stop[name].items()
                },
            ))
    return dict(reference_adapter=reference, conditions=conditions, comparisons=comparisons)


def evaluate(args, summary_path):
    import torch
    from PIL import Image

    from internnav.model.utils.goal_lora import GoalLoRA, load_goal_model

    inputs = read_predictions(args.predictions, args.adapter)
    model, processor = load_goal_model(args.model, backend=args.backend, device=args.device,
                                       attn_implementation=args.attn_implementation)
    if args.vectorized_vision:
        from internnav.model.basemodel.internvla_n1.vision_sdpa import install_vectorized_vision_sdpa

        install_vectorized_vision_sdpa(model)
    token_ids = score_tokens(processor.tokenizer)
    blank = Image.new('RGB', (384, 384), (128, 128, 128))

    @lru_cache(maxsize=64)
    def load_image(path):
        if path is None:
            return blank
        with Image.open(path) as image:
            return image.convert('RGB').resize((384, 384))

    def score(prompts):
        return score_batch(model, processor, prompts, load_image, token_ids)

    records = {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8') as output, torch.inference_mode():
        for path in args.adapter:
            name = adapter_filename(path)
            print(f'rescoring {name} across {len(inputs[name])} logged frames', file=sys.stderr, flush=True)
            adapter = GoalLoRA.load(model, path)
            records[name] = []
            with GoalLoRA.activate(adapter):
                for row in rescore(inputs[name], score, args.batch_size, previous_view=args.previous_view):
                    output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                    records[name].append(row)
            output.flush()
            del adapter

    summary = dict(
        model=args.model, backend=args.backend, predictions=str(args.predictions), scores=str(args.output),
        adapter_paths={adapter_filename(path): str(path) for path in args.adapter},
        attn_implementation=args.attn_implementation, batch_size=args.batch_size,
        vectorized_vision=args.vectorized_vision, previous_view=args.previous_view,
        first_token_ids=dict(DONE=token_ids[0], NEXT=token_ids[1]),
        seed=args.seed, bootstrap_replicates=args.bootstrap_samples,
        protocol={
            'history': 'Post-hoc rescoring of the original frozen self_history records, including steps after an early '
                       'DONE. The proposed gate does not rerun generation or produce a new closed-loop trace.',
            'scores': 'First-token DONE logit minus first-token NEXT logit on the real and gray (RGB 128) images. '
                      's_delta is s_current minus s_gray, with the logged goal and history fixed.',
            'gate': 'An exact valid original DONE remains DONE only when s_current is strictly greater than s_gray.',
            'previous_view': 'Score the preceding recorded decision image under the current prompt. The gate requires '
                             's_current greater than s_previous when an earlier frame exists. The first frame retains '
                             'the original decision and has no previous-view score or delta.',
            'completion': 'Replay first retained DONE timing and the endpoint DONE rate on episodes ending with '
                          'reference DONE. Replay may continue after rejection. Missed means no retained DONE.',
            'stop_on_first_done': 'On reference-DONE episodes, the first original DONE is the only candidate. '
                                  'A rejected candidate yields BLOCKED immediately and is counted as abstained. '
                                  'Accepted DONE is correct at the endpoint and a false accept before it. '
                                  'An episode without an original DONE counts as missed. These four outcomes partition '
                                  'each route. Accepted precision is correct divided by accepted within each route.',
            'first_done_gate_agreement': 'Compare gray and previous-view acceptance on first original DONE candidates '
                                         'with a previous score, reporting early and endpoint candidates separately.',
            'terminal_detection': 'Reference DONE frames are positives. Pooled AUROC compares all selected frames. '
                                  'Route-macro AUROC first ranks positive and negative frames within each episode. '
                                  'Previous-view AUROC uses the same frames as all scores in excluding_first_frame.',
            'aggregation': 'Average episodes within each route, then give routes equal weight. Paired contrasts '
                           'resample whole scenes for 95% percentile intervals.',
        },
        **summarize(records, args.bootstrap_samples, args.seed, previous_view=args.previous_view),
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument('--predictions', type=Path, required=True, help='Goal diagnostics self_history prediction JSONL')
    parser.add_argument('--adapter', type=Path, action='append', required=True, help='GoalLoRA checkpoint, repeat to compare')
    parser.add_argument('--output', type=Path, required=True, help='Per-frame score JSONL')
    parser.add_argument('--summary', type=Path, help='Summary JSON, defaulting to summary.json beside the output')
    parser.add_argument('--batch-size', type=int, default=12, help='Maximum prompts per forward call')
    parser.add_argument('--vectorized-vision', action='store_true', help='Enable vectorized vision masks for SDPA')
    parser.add_argument('--previous-view', action='store_true', help='Also score the preceding decision image per episode')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--bootstrap-samples', type=int, default=2000)
    args = parser.parse_args()
    if args.batch_size < 1 or args.bootstrap_samples < 0:
        parser.error('Expected a positive batch size and a nonnegative bootstrap sample count')
    if args.vectorized_vision and args.attn_implementation != 'sdpa':
        parser.error('--vectorized-vision requires --attn-implementation sdpa')
    summary_path = args.summary or args.output.with_name('summary.json')
    paths = (args.predictions, args.output, summary_path, *args.adapter)
    if len({path.resolve() for path in paths}) != len(paths):
        parser.error('Input predictions, scores, summary, and adapters must use distinct paths')
    evaluate(args, summary_path)


if __name__ == '__main__':
    main()
