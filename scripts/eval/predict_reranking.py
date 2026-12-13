"""Score fixed text proposals under a gray visual placeholder without reading any boundary labels."""
import argparse
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from internnav.model.utils.goal_lora import GoalLoRA, load_goal_model
from internnav.model.utils.route_outline import encode_outline, OutlineLoRA
from scripts.eval.predict_start_outlines import digest
from scripts.eval.route_panel import write_once
from scripts.eval.run_interactive import write_record
from scripts.train.fit_language_outlines import gray_features, predict, verify_causal
from scripts.train.prepare_language_outlines import gray_frame, tokenizer_identity


def flatten(rows):
    samples = []
    for row in rows:
        for j, c in enumerate(row['candidates']):
            ids = c['target']
            if ids is None:
                continue
            samples.append(dict(uid=row['uid'], rank=j, goal=row['goal'], prompt=row['prompt'], target=ids))
    if not samples or len({(r['uid'], r['rank']) for r in samples}) != len(samples):
        raise ValueError('Need distinct, nonempty candidate identities')
    return sorted(samples, key=lambda x: len(x['prompt'])+len(x['target']))


@torch.no_grad()
def evaluate_batch(model, rows, pad, image):
    logits, labels = predict(model, rows, pad, image)
    values = F.cross_entropy(logits.float(), labels, reduction='none').double().cpu()
    if not torch.isfinite(values).all():
        raise ValueError('Nonfinite proposal loss')
    lengths = [len(r['target']) for r in rows]
    losses = [float(group.sum()) for group in torch.split(values, lengths)]
    return [dict(uid=r['uid'], rank=r['rank'], tokens=n, nll=total)
            for r, n, total in zip(rows, lengths, losses, strict=True)]


def score(args):
    path = args.root/'ranking'
    manifest = json.loads((path/'manifest.json').read_bytes())
    if tokenizer_identity(args.model) != manifest['tokenizer']:
        raise ValueError('Different tokenizer')
    if not args.tag.isidentifier() or not args.tag.isascii() or not 1 <= args.batch <= 32:
        raise ValueError('Use a plain adapter name and batch in 1..32')
    out = path/args.tag
    config = dict(weights=digest(args.adapter), manifest=digest(path/'manifest.json'), model=str(args.model),
                  batch=args.batch, script=digest(Path(__file__)), placeholder='gray128_384')
    write_once(out/'config.json', config)
    model, processor = load_goal_model(args.model, device='cuda:0', attn_implementation='sdpa')
    template = encode_outline(processor, 'Walk forward.', gray_frame(), model.device)
    image = gray_features(model, template)
    adapter = OutlineLoRA.load(model, args.adapter)
    with GoalLoRA.activate(adapter):
        for panel in ('dev', 'held'):
            source = path/(panel+'.json')
            if digest(source) != manifest['samples'][panel]['sha256']:
                raise ValueError('Candidate files changed')
            items = flatten(json.loads(source.read_bytes()))
            check = verify_causal(model, processor, [items[j] for j in (0, len(items)//2, -1)], image)
            print('REFERENCE', panel, check, flush=True)
            dest = out/(panel+'.json')
            previous = json.loads(dest.read_bytes()) if dest.exists() else {}
            scores = previous.get('scores', [])
            if len(scores) > len(items):
                raise ValueError('Extra proposal rows')
            for r, item in zip(scores, items):
                if ((r['uid'], r['rank'], r['tokens']) != (item['uid'], item['rank'], len(item['target']))
                        or not math.isfinite(r['nll']) or r['nll'] < 0):
                    raise ValueError('Invalid partial candidate score')
            start = time.monotonic()
            earlier = previous.get('elapsed_s', 0.)
            for i in range(len(scores), len(items), args.batch):
                sub = items[i:i+args.batch]
                scores.extend(evaluate_batch(model, sub, processor.tokenizer.pad_token_id, image))
                if len(scores) == len(items) or (i//args.batch+1) % 50 == 0:
                    elapsed = earlier+time.monotonic()-start
                    print('RANK', panel, len(scores), len(items), round(elapsed, 2), flush=True)
                    write_record(dest, dict(scores=scores, elapsed_s=elapsed, check=check,
                                            config=digest(out/'config.json')))
            print('SCORED', panel, len(scores), sum(x['tokens'] for x in scores), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'root', 'adapter'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--tag', required=True)
    parser.add_argument('--batch', type=int, default=8)
    score(parser.parse_args())
