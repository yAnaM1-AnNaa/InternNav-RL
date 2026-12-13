"""Scale source-preserving outline supervision using one constant, explicitly gray image."""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from internnav.model.utils.goal_lora import GoalLoRA, load_goal_model
from internnav.model.utils.route_outline import OutlineLoRA, encode_outline
from scripts.eval.predict_start_outlines import digest
from scripts.eval.run_interactive import write_record
from scripts.train.fit_clause_lora import aggregate, select_epoch, snapshot
from scripts.train.prepare_language_outlines import gray_frame, tokenizer_identity
from scripts.train.train_goal_lora import answer_logits


def load_corpus(path, model):
    info = json.loads((path/'config.json').read_bytes())
    if (info['processor'] != tokenizer_identity(model) or info['image'] != 'gray128_384'
            or info['version'] != 1 or set(info['splits']) != {'train', 'dev'}):
        raise ValueError('Wrong corpus or model processor')
    sets = {}
    scenes = set()
    for name in ('train', 'dev'):
        meta = info['splits'][name]
        source = path/(name+'.json')
        rows = json.loads(source.read_bytes())
        here = {r['uid'].split('/')[0] for r in rows}
        if (digest(source) != meta['sha256'] or not rows or len(rows) != meta['encoded']
                or len(rows) != len({r['uid'] for r in rows}) or scenes & here):
            raise ValueError('Changed, empty or overlapping corpus')
        sets[name] = rows
        scenes.update(here)
    return sets


def pack(rows, pad_id, device):
    """One teacher-forced sequence per row, right padding. Predict EOS as the last target."""
    if not rows or any(not r['prompt'] or not r['target'] for r in rows):
        raise ValueError('Empty prompt, answer or batch')
    inputs = [torch.tensor(r['prompt']+r['target'], dtype=torch.long) for r in rows]
    ids = pad_sequence(inputs, batch_first=True, padding_value=pad_id)
    lengths = torch.tensor([len(x) for x in inputs])
    valid = torch.arange(ids.shape[1])[None, :] < lengths[:, None]
    # Mark each *predictor*, from the final prompt token to the penultimate sequence token.
    predictors = torch.zeros_like(ids, dtype=torch.bool)
    for i, row in enumerate(rows):
        start = len(row['prompt'])-1
        predictors[i, start:start+len(row['target'])] = True
    labels = ids[:, 1:][predictors[:, :-1]]
    return tuple(x.to(device) for x in (ids, valid.long(), predictors, labels))


@torch.no_grad()
def gray_features(model, template):
    """The only trainable parameters are language projections. Cache the constant image once."""
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError('Expected a frozen backbone in evaluation mode')
    grid = template['image_grid_thw']
    features = model.visual(template['pixel_values'].to(dtype=model.visual.dtype), grid_thw=grid)
    if features.ndim != 2 or grid.shape != (1, 3):
        raise ValueError('Expected one encoded image')
    return grid, features


def predict(model, rows, pad_id, image):
    ids, valid, keep, labels = pack(rows, pad_id, model.device)
    grid, visual = image
    vision_mask = ids == model.config.image_token_id
    if not (vision_mask.sum(-1) == len(visual)).all():
        raise ValueError('Image token mismatch')
    # Mirror N1 image insertion and 3-D rotary coordinates. Only apply the language
    # head at supervised positions so long prompts never allocate vocabulary logits.
    embeddings = model.model.embed_tokens(ids)
    embeddings = embeddings.masked_scatter(vision_mask.unsqueeze(-1),
                                           visual.to(embeddings).repeat(len(rows), 1))
    position, _ = model.get_rope_index(ids, grid.repeat(len(rows), 1), None, None, valid)
    output = model.model(input_ids=None, position_ids=position, attention_mask=valid, inputs_embeds=embeddings,
                         use_cache=False, return_dict=True)
    logits = model.lm_head(output[0][keep])
    return logits, labels


@torch.no_grad()
def verify_causal(model, processor, rows, image):
    """Compare a padded group with ordinary single-example N1 forwards before any update."""
    logits, labels = predict(model, rows, processor.tokenizer.pad_token_id, image)
    packed = F.cross_entropy(logits.float(), labels, reduction='none')
    offset, errors = 0, []
    for row in rows:
        template = encode_outline(processor, row['goal'], gray_frame(), model.device)
        ids = torch.tensor([row['target']], device=model.device)
        if (row['prompt'] != template['input_ids'][0].tolist() or
                not torch.equal(labels[offset:offset+ids.numel()], ids[0])):
            raise ValueError('Single and packed model inputs differ')
        ordinary = answer_logits(model, template, ids)[0]
        loss = F.cross_entropy(ordinary.float(), ids[0], reduction='none')
        errors.append((packed[offset:offset+ids.numel()]-loss).abs().mean().item())
        offset += ids.numel()
    if len(packed) != offset or any(not math.isfinite(e) or e > .10 for e in errors):
        raise ValueError(f'Inconsistent batched CE compared with independent forwards: {errors}')
    return dict(rows=len(rows), tokens=offset, mean_absolute_token_ce_error_by_example=errors)


@torch.no_grad()
def evaluate(model, adapter, tokenizer, image, rows, batch_size):
    result = []
    with GoalLoRA.activate(adapter):
        for j in range(0, len(rows), batch_size):
            group = rows[j:j+batch_size]
            logits, labels = predict(model, group, tokenizer.pad_token_id, image)
            loss = F.cross_entropy(logits.float(), labels, reduction='none').double().cpu()
            ok = (logits.argmax(-1) == labels).cpu()
            offset = 0
            for row in group:
                n = len(row['target'])
                nll = loss[offset:offset+n]
                sep = row['separators']
                result.append(dict(uid=row['uid'], tokens=n, nll=nll.sum().item(), eos_nll=nll[-1].item(),
                                   correct=int(ok[offset:offset+n].sum()), separators=len(sep),
                                   delimiter_nll=nll[sep].sum().item()))
                offset += n
    return dict(summary=aggregate(result), examples=result)


def lr_scale(step, total):
    if not 1 <= step <= total:
        raise ValueError('Invalid step index')
    warm = max(1, int(total*.03))
    if step <= warm:
        return step/warm
    return .1 + .9*.5*(1.+math.cos(math.pi*(step-warm)/(total-warm)))


def train_epoch(model, adapter, optimizer, rows, order, epoch, pad_id, image, args):
    log = []
    updates = math.ceil(len(rows)/args.batch_size)
    for j in range(0, len(rows), args.batch_size):
        group = [rows[k] for k in order[j:j+args.batch_size]]
        step = updates*(epoch-1)+len(log)+1
        lr = lr_scale(step, updates*args.epochs)*args.lr
        optimizer.param_groups[0]['lr'] = lr
        optimizer.zero_grad(set_to_none=True)
        with GoalLoRA.activate(adapter):
            scores, labels = predict(model, group, pad_id, image)
            loss = F.cross_entropy(scores.float(), labels)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite update')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        log.append(dict(step=step, uids=[r['uid'] for r in group], tokens=labels.numel(), lr=lr,
                        nll=loss.item()*labels.numel(), ce=loss.item(), grad_norm=norm.item()))
        if len(log) == 1 or len(log) % 100 == 0:
            last = log[-100:]
            print('UPDATE', epoch, len(log), updates, round(sum(r['nll'] for r in last) /
                  sum(r['tokens'] for r in last), 6), flush=True)
    return dict(token_ce=sum(r['nll'] for r in log)/sum(r['tokens'] for r in log),
                tokens=sum(r['tokens'] for r in log), updates=log)


def train(args):
    if args.epochs < 1 or not 0 < args.lr < 1 or args.rank < 1 or args.batch_size < 1:
        raise ValueError('Invalid training configuration')
    data = load_corpus(args.data, args.model)
    train_rows, dev = data['train'], data['dev']
    probe = random.Random(42).sample(train_rows, min(256, len(train_rows)))
    torch.manual_seed(args.seed)
    order_rng = random.Random(args.seed)
    out = args.output
    optimizer_spec = dict(name='AdamW', lr=args.lr, weight_decay=.01, clip=1., schedule='linear3_cosine10')
    config = dict(version=1, model=str(args.model), seed=args.seed, epochs=args.epochs, rank=args.rank,
                  optimizer=optimizer_spec, torch=str(torch.__version__), batch_size=args.batch_size,
                  corpus=digest(args.data/'config.json'), script=digest(Path(__file__)),
                  train=len(train_rows), dev=len(dev), probe=[r['uid'] for r in probe])
    meta = out/'config.json'
    if meta.exists():
        if not args.resume or json.loads(meta.read_bytes()) != config:
            raise ValueError('Output exists or inputs changed')
    elif out.exists() and any(out.iterdir()):
        raise ValueError('Unknown existing files')
    else:
        write_record(meta, config)
    model, processor = load_goal_model(args.model, device=args.device, attn_implementation='sdpa')
    template = encode_outline(processor, train_rows[0]['goal'], gray_frame(), model.device)
    image = gray_features(model, template)
    adapter = OutlineLoRA(model, args.rank)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.lr)

    def score(name, current):
        values = {}
        for label, rows in [('dev', dev), ('train_probe', probe)]:
            result = evaluate(model, current, processor.tokenizer, image, rows, args.batch_size)
            write_record(out / f'{name}_{label}.json', result)
            values[label] = info = result['summary']
            print('SCORE', name, label, info['tokens'], round(info['token_ce'], 6),
                  round(info['delimiter_ce'], 6), flush=True)
        return values

    checkpoint = out/'resume.pt'
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if state['config'] != digest(meta):
            raise ValueError('Invalid training state')
        results = state['results']
        for row in results['epochs']:
            if digest(out/row['file']) != row['sha256']:
                raise ValueError('Checkpoint weight changed')
        adapter.load_state_dict(state['adapter'])
        optimizer.load_state_dict(state['optimizer'])
        order_rng.setstate(state['rng'])
        order = state['order']
        print('RESUMED', len(results['epochs']), flush=True)
    else:
        order = list(range(len(train_rows)))
        checks = verify_causal(model, processor, dev[:args.batch_size], image)
        print('REFERENCE_CHECK', checks, flush=True)
        results = dict(base=score('base', None), trainable=sum(p.numel() for p in adapter.parameters()),
                       checks=checks, epochs=[])
        write_record(out/'metrics.json', results)
    for epoch in range(len(results['epochs'])+1, args.epochs+1):
        started = time.monotonic()
        order_rng.shuffle(order)
        log = train_epoch(model, adapter, optimizer, train_rows, order, epoch, processor.tokenizer.pad_token_id,
                          image, args)
        write_record(out/f'epoch{epoch}_updates.json', log)
        file = out/f'epoch{epoch}.pt'
        adapter.save(file)
        metrics = score(f'epoch{epoch}', adapter)
        results['epochs'].append(dict(epoch=epoch, file=file.name, sha256=digest(file),
                                      online=dict(tokens=log['tokens'], token_ce=log['token_ce']),
                                      seconds=time.monotonic()-started, **metrics))
        results['selected'] = select_epoch(results['epochs'])
        snapshot(checkpoint, dict(config=digest(meta), results=results, adapter=adapter.state_dict(),
                                  optimizer=optimizer.state_dict(), rng=order_rng.getstate(), order=order))
        write_record(out/'metrics.json', results)
        print('EPOCH_DONE', epoch, log['token_ce'], 'selected', results['selected'], flush=True)
    write_record(out/'metrics.json', results)
    print('DONE', len(results['epochs']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'data', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--rank', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--resume', action='store_true')
    train(parser.parse_args())
