"""Train the N1 start-view adapter and measure answer-token NLL on a fixed development split."""
import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from internnav.model.utils.goal_lora import GoalLoRA, load_goal_model
from internnav.model.utils.route_outline import OutlineLoRA
from scripts.eval.predict_start_outlines import digest
from scripts.eval.run_interactive import write_record
from scripts.train.outline_examples import fgr_examples, prepare_outline
from scripts.train.train_goal_lora import add_model_arguments, answer_logits, answer_loss

SPLITS = Path(__file__).parents[1] / 'eval/configs/iros_scene_split.json'


def load_partition(path, part, clauses):
    audit = {}
    examples = list(fgr_examples(path, clauses=clauses, splits=SPLITS, partition_name=part, audit=audit))
    identities = {}
    keys = dict(scenes=set(), routes=set(), texts=set(), frames=set())
    images = {}
    for i, line in enumerate(path.read_bytes().splitlines(), 1):
        row = json.loads(line)
        scene, route = row['scene_id'], str(row['route_id'])
        frame = path.parent / row['steps'][0]['image']
        if not frame.resolve().is_relative_to(path.parent.resolve()):
            raise ValueError('Image outside partition directory')
        if frame not in images:
            images[frame] = digest(frame)
        keys['frames'].add(images[frame])
        keys['scenes'].add(scene)
        keys['routes'].add((scene, route))
        keys['texts'].add(' '.join(row['goal'].casefold().split()))
        identities[i] = dict(scene=scene, route=route, uid=scene+'/'+str(row['episode_id']), image=images[frame])
    if not examples or len(set(x['uid'] for x in identities.values())) != len(identities):
        raise ValueError('Empty or repeated training identifiers')
    image_hash = hashlib.sha256(''.join(row['image'] for row in identities.values()).encode()).hexdigest()
    audit.update(sha256=digest(path), ordered_images=image_hash, **{k: len(v) for k, v in keys.items()})
    return examples, identities, keys, audit


def disjoint(a, b):
    for key in ('scenes', 'routes', 'texts', 'frames'):
        shared = a[key] & b[key]
        if shared:
            raise ValueError(f'Leakage between partitions: {len(shared)} shared {key}')


def delimiter_indices(target, tokenizer, encoded):
    """Token covering the closing quote of each non-final clause. Includes punctuation when merged."""
    parsed = json.loads(target)
    if not isinstance(parsed, list) or json.dumps(parsed, ensure_ascii=False) != target:
        raise ValueError('Expected a canonical answer array')
    positions = []
    cursor = 1
    for step in parsed[:-1]:
        cursor += len(json.dumps(step, ensure_ascii=False))
        positions.append(cursor - 1)
        cursor += 2
    encoding = tokenizer(target, add_special_tokens=False, return_offsets_mapping=True)
    if list(encoding['input_ids']) != encoded[:-1] or tokenizer.eos_token_id != encoded[-1]:
        raise ValueError('Label encoding or EOS mismatch')
    ids = [i for i, (a, b) in enumerate(encoding['offset_mapping']) if any(a <= k < b for k in positions)]
    if len(ids) != len(positions):
        raise ValueError('Ambiguous segment token offsets')
    return ids


def aggregate(rows):
    if not rows or any(r['tokens'] <= 0 or not math.isfinite(r['nll']) for r in rows):
        raise ValueError('Expected finite, nonempty answer losses')
    tokens = sum(r['tokens'] for r in rows)
    count = sum(r.get('separators', 0) for r in rows)
    return dict(samples=len(rows), tokens=tokens, token_ce=math.fsum(r['nll'] for r in rows) / tokens,
                example_ce=math.fsum(r['nll']/r['tokens'] for r in rows) / len(rows),
                delimiter_ce=math.fsum(r['delimiter_nll'] for r in rows) / count if count else None,
                delimiters=count,
                token_accuracy=sum(r['correct'] for r in rows)/tokens if 'correct' in rows[0] else None,
                eos_ce=math.fsum(r['eos_nll'] for r in rows)/len(rows) if 'eos_nll' in rows[0] else None)


@torch.no_grad()
def evaluate(model, processor, adapter, samples, identities):
    rows = []
    with GoalLoRA.activate(adapter):
        for ex in samples:
            batch, labels = prepare_outline(processor, ex, model.device)
            pos = delimiter_indices(ex.target, processor.tokenizer, labels[0].tolist())
            pred = answer_logits(model, batch, labels)[0].float()
            nll = F.cross_entropy(pred, labels[0], reduction='none').double()
            row = dict(identities[ex.episode_line], line=ex.episode_line, tokens=labels.numel(),
                       correct=int((pred.argmax(-1) == labels[0]).sum()), nll=nll.sum().item(),
                       eos_nll=nll[-1].item(), separators=len(pos), delimiter_nll=nll[pos].sum().item())
            rows.append(row)
    return dict(summary=aggregate(rows), examples=rows)


def checkpoint_metrics(folder, name, model, processor, adapter, splits):
    summary = {}
    for split, (samples, identities) in splits.items():
        result = evaluate(model, processor, adapter, samples, identities)
        write_record(folder / f'{name}_{split}.json', result)
        summary[split] = result['summary']
        print('SCORE', name, split, 'tokens', result['summary']['tokens'],
              'CE', round(result['summary']['token_ce'], 6), 'delimiter',
              round(result['summary']['delimiter_ce'] or 0., 5), flush=True)
    return summary


def train_epoch(model, processor, adapter, optimizer, data, indices, identities, log_every=100):
    rows = []
    for j, idx in enumerate(indices, 1):
        ex = data[idx]
        batch, labels = prepare_outline(processor, ex, model.device)
        optimizer.zero_grad(set_to_none=True)
        with GoalLoRA.activate(adapter):
            loss = answer_loss(model, batch, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Non-finite CE at update {j}')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        rows.append(dict(identities[ex.episode_line], step=j, line=ex.episode_line, tokens=labels.numel(),
                         nll=loss.item()*labels.numel(), ce=loss.item(), grad_norm=norm.item(),
                         lr=optimizer.param_groups[0]['lr']))
        if log_every and j % log_every == 0:
            print('UPDATE', j, len(indices), 'recent CE', round(aggregate(rows[-log_every:])['token_ce'], 6),
                  'grad norm', round(norm.item(), 4), flush=True)
    return dict(summary=aggregate(rows), updates=rows)


def select_epoch(records):
    if not records or not all(math.isfinite(r['dev']['token_ce']) for r in records):
        raise ValueError('Missing or nonfinite validation loss')
    return min(records, key=lambda r: (r['dev']['token_ce'], r['epoch']))['epoch']


def snapshot(path, state):
    tmp = path.with_suffix('.new')
    torch.save(state, tmp)
    os.replace(tmp, path)


def probe_subset(examples, identities, size=64):
    def key(ex):
        return hashlib.sha256(('loss-v1/'+identities[ex.episode_line]['uid']).encode()).digest()
    return sorted(examples, key=key)[:size]


def run(args):
    if args.epochs < 2 or args.rank < 1 or not 0 < args.lr < float('inf'):
        raise ValueError('Need at least two epochs, positive rank and finite learning rate')
    train, train_ids, a, train_meta = load_partition(args.train, 'train', args.clauses)
    dev, dev_ids, b, dev_meta = load_partition(args.dev, 'dev', args.clauses)
    disjoint(a, b)
    probe = probe_subset(train, train_ids)
    splits = dict(train_probe=(probe, train_ids), dev=(dev, dev_ids))
    out = args.output
    config = dict(version=1, train=train_meta, dev=dev_meta, seed=args.seed, rank=args.rank,
                  lr=args.lr, clauses=digest(args.clauses), reference=digest(args.reference),
                  model=str(args.model), backend=args.backend, attention=args.attn_implementation,
                  torch=str(torch.__version__), probe_lines=[e.episode_line for e in probe])
    print('AUDIT', json.dumps(config, sort_keys=True), flush=True)
    if args.audit_only:
        return
    meta = out / 'config.json'
    if meta.exists():
        if not args.resume or json.loads(meta.read_bytes()) != config:
            raise ValueError('Existing training configuration does not match or --resume absent')
    elif out.exists() and any(out.iterdir()):
        raise ValueError('Unexpected training directory contents')
    else:
        write_record(meta, config)
    torch.manual_seed(args.seed)
    order = random.Random(args.seed)
    model, processor = load_goal_model(args.model, backend=args.backend, device=args.device,
                                       attn_implementation=args.attn_implementation)
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError('Backbone must be frozen')
    adapter = OutlineLoRA(model, args.rank)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.lr)
    checkpoint = out / 'resume.pt'
    if checkpoint.exists():
        saved = torch.load(checkpoint, weights_only=True, map_location='cpu')
        if saved['config'] != digest(meta):
            raise ValueError('Training state/config mismatch')
        results = saved['results']
        for r in results['epochs']:
            if digest(out / r['file']) != r['sha256']:
                raise ValueError('Checkpoint changed since interruption')
        adapter.load_state_dict(saved['adapter'])
        optimizer.load_state_dict(saved['optimizer'])
        order.setstate(saved['order'])
        torch.set_rng_state(saved['torch_rng'])
        if saved['cuda_rng'] is not None:
            torch.cuda.set_rng_state(saved['cuda_rng'], device=model.device)
        indices = saved['indices']
        print('RESUMED', len(results['epochs']), flush=True)
    else:
        indices = list(range(len(train)))
        reference = OutlineLoRA.load(model, args.reference)
        results = dict(base=checkpoint_metrics(out, 'base', model, processor, None, splits),
                       reference=checkpoint_metrics(out, 'reference', model, processor, reference, splits),
                       epochs=[], trainable=sum(p.numel() for p in adapter.parameters()))
        write_record(out / 'metrics.json', results)
    for epoch in range(len(results['epochs'])+1, args.epochs+1):
        print('EPOCH', epoch, flush=True)
        started = time.monotonic()
        order.shuffle(indices)
        steps = train_epoch(model, processor, adapter, optimizer, train, indices, train_ids)
        write_record(out / f'epoch{epoch}_updates.json', steps)
        file = out / f'epoch{epoch}.pt'
        adapter.save(file)
        metrics = checkpoint_metrics(out, f'epoch{epoch}', model, processor, adapter, splits)
        results['epochs'].append(dict(epoch=epoch, file=file.name, sha256=digest(file),
                                      online=steps['summary'], seconds=time.monotonic()-started, **metrics))
        results['selected'] = select_epoch(results['epochs'])
        results['primary'] = 2
        snapshot(checkpoint, dict(config=digest(meta), results=results, indices=indices, order=order.getstate(),
                                  torch_rng=torch.get_rng_state(), adapter=adapter.state_dict(),
                                  cuda_rng=torch.cuda.get_rng_state(model.device) if model.device.type == 'cuda' else None,
                                  optimizer=optimizer.state_dict()))
        write_record(out / 'metrics.json', results)
        print('EPOCH_DONE', epoch, steps['summary']['example_ce'], 'selected', results['selected'], flush=True)
    if len(results['epochs']) != args.epochs:
        raise ValueError('A longer run already exists')
    write_record(out / 'metrics.json', results)
    print('DONE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    for key in ('train', 'dev', 'clauses', 'reference', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--rank', type=int, default=8)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--resume', action='store_true')
    run(parser.parse_args())
