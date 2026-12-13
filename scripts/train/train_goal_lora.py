"""Fit a goal-planning LoRA from image-grounded JSONL episodes."""
import argparse
import json
import random
import sys
from pathlib import Path
from typing import NamedTuple

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


class GoalExample(NamedTuple):
    goal: str
    history: list
    image: Path
    target: str
    episode_line: int
    step_index: int


def examples(path):
    from internnav.model.utils.goal_planner import decision

    with path.open(encoding='utf-8') as stream:
        for line_no, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                episode = json.loads(line)
                goal, steps = episode['goal'], episode['steps']
                if not isinstance(goal, str) or not goal.strip() or not isinstance(steps, list) or not steps:
                    raise ValueError('Expected a nonempty goal and a nonempty steps list')
                history = []
                episode_examples = []
                for index, row in enumerate(steps):
                    target = decision(row['target'])
                    if (index == len(steps) - 1) != (target in ('DONE', 'BLOCKED')):
                        raise ValueError('Each episode must end with exactly one DONE or BLOCKED observation')
                    image_path = path.parent / row['image']
                    episode_examples.append(GoalExample(goal.strip(), history[-8:], image_path, target, line_no, index))
                    if target.startswith('NEXT '):
                        outcome = row['outcome']
                        if outcome not in ('stop', 'step_timeout', 'blocked'):
                            raise ValueError('A NEXT attempt must have a stop, step_timeout or blocked outcome')
                        history.append({'step': target[5:], 'outcome': outcome})
            except (AttributeError, KeyError, TypeError, ValueError) as cause:
                raise ValueError(f'{path}:{line_no}: {cause}') from cause
            yield from episode_examples


def prepare_example(processor, example, device):
    import torch
    from PIL import Image

    from internnav.model.utils.goal_planner import GOAL_MAX_NEW_TOKENS, encode_goal

    ids = processor.tokenizer.encode(example.target, add_special_tokens=False)
    eos = processor.tokenizer.eos_token_id
    if eos is None:
        raise ValueError('The goal processor requires a tokenizer with an EOS token')
    ids.append(eos)
    if len(ids) > GOAL_MAX_NEW_TOKENS:
        raise ValueError(f'Episode line {example.episode_line} step {example.step_index + 1} exceeds the token budget')
    with Image.open(example.image) as image:
        batch = encode_goal(processor, example.goal, example.history, image, device)
    return batch, torch.tensor([ids], device=device)


def answer_logits(model, batch, ids):
    """Predict the answer tokens including EOS, excluding every prompt position except the last."""
    import torch

    # InternVLA uses labels to request its trajectory loss. Apply causal language CE to the answer ourselves.
    start = batch['input_ids'].size(1)
    inputs = torch.cat((batch['input_ids'], ids), dim=1)
    mask = batch.get('attention_mask')
    mask = torch.ones_like(inputs) if mask is None else torch.cat((mask, mask.new_ones(ids.shape)), dim=1)
    output = model(**dict(batch, input_ids=inputs, attention_mask=mask), use_cache=False, return_dict=True)
    return output.logits[:, start - 1 : -1]


def answer_loss(model, batch, ids, *, with_start=False):
    from torch.nn import functional as F

    logits = answer_logits(model, batch, ids)
    loss = F.cross_entropy(logits.float().flatten(0, 1), ids.flatten())
    return (loss, logits[:, 0]) if with_start else loss


def add_model_arguments(parser):
    parser.add_argument('--model', required=True, help='Hugging Face model ID or local checkpoint directory')
    parser.add_argument('--backend', choices=('internvla', 'qwen2.5-vl'), default='internvla')
    parser.add_argument('--attn-implementation', choices=('sdpa', 'eager', 'flash_attention_2'), default='sdpa')
    parser.add_argument('--device', default='cuda:0')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument('--episodes', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--outline', action='store_true', help='Learn the ordered subtask list from the start view')
    parser.add_argument('--source-spans', action='store_true',
                        help='Supervise an outline with segments copied from the complete instruction')
    parser.add_argument('--fgr-clauses', type=Path, help='Use matched original training clauses for an outline')
    parser.add_argument('--contrastive-routes', type=Path, help='IROS train poses for paired completion ranking')
    parser.add_argument('--splits', type=Path, default=Path(__file__).parents[1] / 'eval/configs/iros_scene_split.json')
    parser.add_argument('--min-displacement-m', type=float, default=2.)
    parser.add_argument('--contrast-weight', type=float, default=0.25)
    parser.add_argument('--rank', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--log-every', type=int, default=25, help='Log running loss every N updates (0 disables)')
    args = parser.parse_args()
    if args.source_spans and not args.outline:
        parser.error('--source-spans requires --outline')
    if args.fgr_clauses and (not args.outline or args.source_spans):
        parser.error('Use --fgr-clauses with --outline alone')
    if args.epochs < 1 or args.rank < 1 or not 0 < args.lr < float('inf') or args.log_every < 0:
        parser.error('Expected positive epochs, rank and learning rate, and a nonnegative log interval')

    import torch

    from internnav.model.utils.goal_lora import GoalLoRA, load_goal_model

    adapter_class = GoalLoRA
    loader, prepare = examples, prepare_example
    if args.outline:
        from functools import partial

        if args.contrastive_routes:
            parser.error('A fixed outline cannot supervise online completion')
        from internnav.model.utils.route_outline import OutlineLoRA
        from scripts.train.outline_examples import outline_examples, prepare_outline
        adapter_class = OutlineLoRA
        loader, prepare = partial(outline_examples, source_spans=args.source_spans), prepare_outline
        if args.fgr_clauses:
            from scripts.train.outline_examples import fgr_examples
            loader = partial(fgr_examples, clauses=args.fgr_clauses, splits=args.splits)
    data = list(loader(args.episodes))
    if not data:
        raise ValueError('No training samples')
    torch.manual_seed(args.seed)
    order = random.Random(args.seed)
    model, processor = load_goal_model(
        args.model, backend=args.backend, device=args.device, attn_implementation=args.attn_implementation
    )
    pairs = {}
    if args.contrastive_routes:
        from scripts.train.goal_completion import action_tokens, completion_penalty, stalled_images
        pairs = stalled_images(args.episodes, args.contrastive_routes, args.splits, args.min_displacement_m)
        if not pairs or not 0 < args.contrast_weight < float('inf'):
            parser.error('Paired training requires eligible terminal steps and a positive finite weight')
        tokens = action_tokens(processor.tokenizer)
        print(f'completion_pairs={len(pairs)} weight={args.contrast_weight} action_tokens={tokens}', flush=True)
    adapter = adapter_class(model, args.rank)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.lr)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        order.shuffle(data)
        total = ranking = 0.0
        for count, example in enumerate(data, start=1):
            batch, ids = prepare(processor, example, model.device)
            optimizer.zero_grad(set_to_none=True)
            with GoalLoRA.activate(adapter):
                negative = pairs.get((example.episode_line, example.step_index))
                if negative is None:
                    loss = answer_loss(model, batch, ids)
                    supervised = loss.detach()
                else:
                    loss, positive = answer_loss(model, batch, ids, with_start=True)
                    supervised = loss.detach()
                    penalty = completion_penalty(model, processor, example, negative, positive, tokens)
                    ranking += penalty.detach().item()
                    loss = loss + args.contrast_weight * penalty
                    del positive, penalty
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += supervised.item()
            if args.log_every and count % args.log_every == 0 and count < len(data):
                print(f'epoch={epoch} samples={count}/{len(data)} mean_answer_ce={total / count:.5f}', flush=True)
        if pairs:
            print(f'epoch={epoch} mean_completion_ranking_loss={ranking / len(pairs):.5f}', flush=True)
        adapter.save(args.output)
        print(f'epoch={epoch} samples={len(data)} mean_answer_ce={total / len(data):.5f}', flush=True)


if __name__ == '__main__':
    main()
