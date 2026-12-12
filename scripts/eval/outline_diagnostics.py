"""Evaluate route outlines without conditioning on future observations or a reference step count."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence

from internnav.model.utils.goal_lora import GoalLoRA, load_goal_model
from internnav.model.utils.route_outline import OutlineLoRA, decode_outlines, encode_outline, parse_outline
from scripts.eval.goal_diagnostics import macro, paired_bootstrap
from scripts.eval.interactive_policy import split_sentences
from scripts.eval.route_fidelity import sequence_metrics
from scripts.eval.run_interactive import write_record
from scripts.train.train_goal_lora import add_model_arguments


def commands(text):
    try:
        steps = parse_outline(text)
    except ValueError:
        return ['INVALID']
    return ['NEXT ' + step for step in steps] + ['DONE']


def evaluate(rows, *, stepwise=None):
    groups = defaultdict(list)
    if stepwise is not None:
        for item in stepwise:
            if item['mode'] == 'self_history':
                groups[item['episode_line']].append(item)
    by_route = defaultdict(lambda: defaultdict(list))
    totals = defaultdict(int)
    seen = set()
    scenes = set()
    modes = None
    for row in rows:
        line, goal = row['line'], row['instruction']
        scene, route = row['scene'], row['route']
        if line in seen or not goal or not scene or not route:
            raise ValueError('Missing metadata or duplicate instruction')
        seen.add(line)
        scenes.add(scene)
        targets = row['reference']
        actions = {'sentence': ['NEXT ' + s for s in split_sentences(goal)] + ['DONE']}
        if stepwise is not None:
            episode = groups[line]
            if (not episode or [x['step_index'] for x in episode] != list(range(len(targets))) or
                    [x['expected'] for x in episode] != targets or
                    any((x['scene_id'], x['route_id'], x['input_goal']) != (scene, route, goal) for x in episode)):
                raise ValueError('Mismatched sequential predictions')
            actions['stepwise'] = [x['generated'] for x in episode]
        if 'rgb' not in row['answers'] or not set(row['answers']) <= {'rgb', 'gray'}:
            raise ValueError('Missing RGB output or unknown control')
        actions.update({k: commands(text) for k, text in row['answers'].items()})
        if modes is None:
            modes = set(actions)
        if modes != set(actions):
            raise ValueError('Inconsistent controls across rows')
        for name, predicted in actions.items():
            values = sequence_metrics(targets, predicted)
            by_route[name][scene, route].append(values)
            totals[name] += int(values['exact_route'])
    if not seen or (stepwise is not None and seen != groups.keys()):
        raise ValueError('Empty evaluation or extra predictions')
    means = {name: {key: macro(v) for key, v in items.items()} for name, items in by_route.items()}
    return dict(instructions=len(seen), routes=len(means['rgb']), scenes=len(scenes),
                exact_counts=dict(totals), route_macro={k: macro(list(v.values())) for k, v in means.items()},
                rgb_minus={k: paired_bootstrap(v, means['rgb'], 5000, 42) for k, v in means.items() if k != 'rgb'})


def prompts(path, processor, *, gray=False):
    for i, line in enumerate(path.read_text(encoding='utf8').splitlines(), 1):
        if not line.strip():
            continue
        source = json.loads(line)
        goal = source['goal']
        if gray:
            image = Image.new('RGB', (384, 384), (128,)*3)
        else:
            with Image.open(path.parent / source['steps'][0]['image']) as im:
                image = im.convert('RGB')
        yield i, encode_outline(processor, goal, image, 'cpu')


@torch.no_grad()
def decode(model, processor, rows):
    # Left padding keeps the last prompt token at the same column for greedy decoding.
    ids = [x['input_ids'][0] for x in rows]
    masks = [x['attention_mask'][0] for x in rows]
    batch = dict(
        input_ids=pad_sequence(ids, batch_first=True, padding_value=processor.tokenizer.pad_token_id,
                               padding_side='left'),
        attention_mask=pad_sequence(masks, batch_first=True, padding_side='left'),
        pixel_values=torch.cat([x['pixel_values'] for x in rows]),
        image_grid_thw=torch.cat([x['image_grid_thw'] for x in rows]),
    )
    return decode_outlines(model, processor, {k: x.to(model.device) for k, x in batch.items()})


def infer(args, model, processor, path):
    from itertools import islice
    output = {}
    for name in (['rgb', 'gray'] if args.gray else ['rgb']):
        inputs = prompts(path, processor, gray=name == 'gray')
        seen = 0
        while block := list(islice(inputs, args.batch_size)):
            texts = decode(model, processor, [row for i, row in block])
            for (i, _), text in zip(block, texts, strict=True):
                output.setdefault(i, {})[name] = text
            seen += len(block)
            if seen % (args.batch_size*5) == 0:
                print(path, name, seen, flush=True)
        print(path, name, 'complete', seen, flush=True)
    for i, line in enumerate(path.read_text(encoding='utf8').splitlines(), 1):
        if line.strip():
            row = json.loads(line)
            yield dict(line=i, scene=row['scene_id'], route=str(row['route_id']), instruction=row['goal'],
                       reference=[s['target'] for s in row['steps']], answers=output[i])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument('--adapter', type=Path, help='Outline checkpoint, omit to evaluate the unadapted base')
    parser.add_argument('--episodes', type=Path, nargs='+', required=True)
    parser.add_argument('--stepwise', type=Path, nargs='+', help='Matching self-history predictions for each split')
    parser.add_argument('--batch-size', type=int, default=12)
    parser.add_argument('--gray', action='store_true')
    parser.add_argument('--vectorized-vision', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size < 1 or (args.stepwise and len(args.stepwise) != len(args.episodes)):
        parser.error('Positive batch size and matching input files required')
    if args.vectorized_vision and args.attn_implementation != 'sdpa':
        parser.error('Vectorized vision requires SDPA')
    if any((args.output / str(i) / 'predictions.jsonl').exists() for i in range(len(args.episodes))):
        parser.error('Refusing to overwrite existing predictions')
    model, processor = load_goal_model(args.model, backend=args.backend, device=args.device,
                                       attn_implementation=args.attn_implementation)
    if args.vectorized_vision:
        from internnav.model.basemodel.internvla_n1.vision_sdpa import install_vectorized_vision_sdpa
        install_vectorized_vision_sdpa(model)
    adapter = OutlineLoRA.load(model, args.adapter) if args.adapter else None
    with GoalLoRA.activate(adapter):
        for i, path in enumerate(args.episodes):
            dest = args.output / str(i)
            dest.mkdir(exist_ok=True, parents=True)
            rows = list(infer(args, model, processor, path))
            body = ''.join(json.dumps(x, ensure_ascii=False)+'\n' for x in rows)
            (dest / 'predictions.jsonl').write_text(body, encoding='utf8')
            self_history = None
            if args.stepwise:
                self_history = map(json.loads, args.stepwise[i].read_text(encoding='utf8').splitlines())
            summary = evaluate(rows, stepwise=self_history)
            summary.update(data_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                           adapter_sha256=hashlib.sha256(args.adapter.read_bytes()).hexdigest() if args.adapter else None)
            write_record(dest / 'summary.json', summary)
            print(summary['exact_counts'], flush=True)


if __name__ == '__main__':
    main()
