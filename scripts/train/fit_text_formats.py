"""Train matched clean and format-augmented BiGRUs with one input per instruction and epoch."""
import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import random
import string
import time

import torch

from internnav.model.utils.context_boundaries import ContextSegmenter, GapTagger
from internnav.model.utils.instruction_spans import WORD, words
from scripts.eval.predict_start_outlines import digest
from scripts.eval.predict_text_panels import FIXED
from scripts.eval.route_panel import write_once
from scripts.eval.run_interactive import write_record
from scripts.train.fit_context_boundaries import (
    batch_loss, bundle, dataset, fingerprint, metrics, tune, validation,
)
from scripts.train.fit_fgr_boundaries import registered_corpus
from scripts.train.fit_step_progress import SEEDS

FORMATS = ('clean', 'lower', 'unmarked', 'plain')
LOWER = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)
UNMARK = str.maketrans({c: ' ' for c in '.,;!?'})
ASSIGN = ('clean',)*4+('lower', 'unmarked', 'plain', 'plain')
ARMS = ('control', 'augment')


def transform(text, mode):
    if mode not in FORMATS:
        raise ValueError('Unknown formatting condition')
    result = text.translate(LOWER) if mode in ('lower', 'plain') else text
    if mode in ('unmarked', 'plain'):
        result = result.translate(UNMARK)
    if WORD.findall(text.casefold()) != WORD.findall(result.casefold()) or words(text) != words(result):
        raise ValueError('Changed the original tokens')
    return result


def variant(key, seed, epoch):
    payload = ('format-v1/'+str(seed)+'/'+str(epoch)+'/'+'/'.join(key)).encode()
    return ASSIGN[sha256(payload).digest()[0] % len(ASSIGN)]


def encodings(samples, tables, modes):
    data = {}
    for mode in modes:
        changed = [dict(row, goal=transform(row['goal'], mode)) for row in samples]
        data[mode] = dataset(changed, tables)
        for original, alternate in zip(data['clean'], data[mode], strict=True):
            if not torch.equal(original[1], alternate[1]):
                raise ValueError('Changed training targets')
    return data


def fit(out, mode, seed, initial, keys, training, dev, labels, cfg):
    name = mode+'_'+str(seed)
    dest, weights = out/(name+'.json'), out/(name+'.pt')
    identity = digest(out/'config.json')
    if dest.exists():
        record = json.loads(dest.read_bytes())
        if record['config'] != identity or digest(weights) != record['weight']['sha256']:
            raise ValueError('Stale completion')
        return record

    torch.manual_seed(seed)
    rng = random.Random(seed)
    net = GapTagger(initial.tables, 'context')
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg['lr'])
    n = len(keys)
    order, history, best = list(range(n)), [], None
    for epoch in range(1, cfg['epochs']+1):
        started = time.monotonic()
        use = [variant(k, seed, epoch) if mode == 'augment' else 'clean' for k in keys]
        rng.shuffle(order)
        net.train()
        total = seen = 0
        peak = 0.
        for i in range(0, n, cfg['batch']):
            batch = [training[use[j]][j] for j in order[i:i+cfg['batch']]]
            optimizer.zero_grad(set_to_none=True)
            loss, gaps, _ = batch_loss(net, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError('Invalid training loss')
            (loss/gaps).backward()
            grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            peak = max(peak, grad.item())
            total += loss.item()
            seen += gaps
        clean, p = validation(net, dev['clean'])
        plain, q = validation(net, dev['plain'])
        mean = .5*(clean+plain)
        if not best or mean < best['mean']:
            best = dict(epoch=epoch, params=deepcopy(net.state_dict()), predictions=p+q, mean=mean)
        record = dict(epoch=epoch, train_bce=total/seen, gaps=seen, grad_peak=peak, usage=dict(Counter(use)),
                      order=fingerprint(order), clean_bce=clean, plain_bce=plain, dev_bce=mean,
                      correct_clean=metrics(labels, p, .4)['correct'], correct_plain=metrics(labels, q, .4)['correct'],
                      seconds=time.monotonic()-started)
        history.append(record)
        write_record(out/(name+'_epochs.json'), history)
        print('FORMAT', name, epoch, round(total/seen, 6), round(clean, 6), round(plain, 6), flush=True)
    choice = tune(labels*2, best['predictions'])
    pack = bundle(weights, initial.tables, 'context', choice['chosen']['threshold'], [best['params']])
    check = ContextSegmenter.load(weights)
    _, prob = validation(check.models[0], dev['clean']+dev['plain'])
    error = max(abs(x-y) for a, b in zip(prob, best['predictions'], strict=True)
                for x, y in zip(a, b, strict=True))
    if error > 1.e-5:
        raise ValueError('Output changed on reload')
    report = dict(seed=seed, config=identity, mode=mode, history=history, selected=best['epoch'], dev_bce=best['mean'],
                  development=choice, weight=pack, max_reload_error=error)
    write_record(dest, report)
    return report


def train(args):
    src = args.root/'context'
    run = json.loads((src/'config.json').read_bytes())
    rows, dev_rows = registered_corpus(args)
    if digest(src/'context.pt') != FIXED['context'] or fingerprint([rows, dev_rows]) != run['fingerprint']:
        raise ValueError('Wrong initial model or training split')
    torch.set_num_threads(run['threads'])
    initial = ContextSegmenter.load(src/'context.pt')
    if list(SEEDS) != run['seeds'] or fingerprint(initial.tables) != run['vocabulary']:
        raise ValueError('Changed vocabulary or seeds')
    cfg = dict(epochs=run['epochs'], lr=run['lr'], batch=run['batch'], seeds=run['seeds'], source=FIXED['context'],
               corpus=run['fingerprint'], script=digest(Path(__file__)), torch=str(torch.__version__),
               threads=torch.get_num_threads())
    out = args.root/'format'
    write_once(out/'config.json', cfg)
    keys = [row['key'] for row in rows]
    training = encodings(rows, initial.tables, FORMATS)
    dev = encodings(dev_rows, initial.tables, ('clean', 'plain'))
    texts = [transform(r['goal'], mode) for mode in ('clean', 'plain') for r in dev_rows]
    labels = [r['splits'] for r in dev_rows]
    print('DATA', len(keys), len(labels), run['vocabulary'], flush=True)
    runs = {name: [] for name in ARMS}
    for seed in SEEDS:
        for name in ARMS:
            runs[name].append(fit(out, name, seed, initial, keys, training, dev, labels, cfg))
        x, y = (runs[name][-1] for name in ARMS)
        prev = json.loads((src/f'context_{seed}.json').read_bytes())
        error = max(abs(r['clean_bce']-old['dev_bce']) for r, old in zip(x['history'], prev['history'], strict=True))
        if any(a['order'] != b['order'] or a['gaps'] != b['gaps']
               for a, b in zip(x['history'], y['history'], strict=True)):
            raise ValueError('Unbalanced training procedure')
        x['max_difference_to_original_dev_bce'] = error
        print('CONTROL', seed, error, flush=True)
    result = dict(config=digest(out/'config.json'), models={})
    for name in ARMS:
        nets = [ContextSegmenter.load(out/r['weight']['file']).models[0] for r in runs[name]]
        group = ContextSegmenter(nets, initial.tables, .5)
        probs = [p for i in range(0, len(texts), 128) for p in group.scores(texts[i:i+128])]
        selected = tune(labels*2, probs)
        pack = bundle(out/(name+'.pt'), initial.tables, 'context', selected['chosen']['threshold'],
                      [m.state_dict() for m in nets])
        verify = ContextSegmenter.load(out/pack['file'])
        if [v for i in range(0, len(texts), 128) for v in verify.scores(texts[i:i+128])] != probs:
            raise ValueError('Reloaded ensemble mismatch')
        result['models'][name] = dict(weight=pack, development=selected, runs=runs[name])
        print('GROUP', name, selected['chosen'], flush=True)
    write_record(out/'summary.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'train', 'dev', 'starts', 'manifest'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--exclude', type=Path, nargs='+', required=True)
    train(parser.parse_args())
