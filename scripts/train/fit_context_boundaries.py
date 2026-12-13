"""Train gap classifiers on the same filtered FGR2R training split as the lexical control.

Selection sees development labels only. Exported bundles need no frozen VLM, image,
training corpus, or adapter. Loss is mean nats per valid internal gap.
"""

import argparse
import copy
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.nn.functional import binary_cross_entropy_with_logits

from internnav.model.utils.context_boundaries import (
    FORMAT, ContextSegmenter, GapTagger, build_vocab, decode, encode, padded,
)
from scripts.eval.predict_start_outlines import digest
from scripts.eval.run_interactive import write_record
from scripts.train.fit_fgr_boundaries import metadata, registered_corpus

THRESHOLDS = tuple(x/100 for x in range(15, 86, 5))


def targets(count, cuts):
    if count < 1 or any(type(i) is not int or not 0 < i < count for i in cuts) or sorted(set(cuts)) != cuts:
        raise ValueError('Expected ordered internal gaps')
    y = torch.zeros(count-1)
    if cuts:
        y[[i-1 for i in cuts]] = 1.
    return y


def dataset(rows, tables):
    result = []
    for row in rows:
        encoded = encode(row['goal'], tables)
        result.append((encoded, targets(len(encoded[0]), row['splits'])))
    return result


def batch_loss(model, rows):
    inputs, labels = zip(*rows, strict=True)
    x = padded(inputs)
    y = pad_sequence(labels, batch_first=True, padding_value=-1.)
    mask = y != -1
    if not mask.any():
        raise ValueError('Batch without candidates')
    logits = model(*x)
    loss = binary_cross_entropy_with_logits(logits[mask], y[mask], reduction='sum')
    return loss, int(mask.sum()), logits


def metrics(expected, probs, threshold, limit=5):
    if not expected:
        raise ValueError('Empty evaluation')
    rows = correct = hits = predicted = labels = 0
    f1 = 0.
    for target, values in zip(expected, probs, strict=True):
        cuts = decode(values, threshold, limit=limit)
        both = len(set(cuts).intersection(target))
        rows += 1
        correct += int(cuts == target)
        hits += both
        predicted += len(cuts)
        labels += len(target)
        size = len(cuts)+len(target)
        f1 += 2*both/size if size else 1.
    return dict(threshold=threshold, n=rows, correct=correct, complete=correct/rows, boundary_f1=f1/rows,
                matched=hits, positives=labels, predicted=predicted,
                precision=hits/predicted if predicted else None, recall=hits/labels if labels else None)


def tune(expected, probs):
    candidates = [metrics(expected, probs, t) for t in THRESHOLDS]
    best = max(candidates, key=lambda m: (m['correct'], m['boundary_f1'],
                                        -abs(round(m['threshold']*100)-50), -m['threshold']))
    return dict(chosen=best, grid=candidates)


def calibration(expected, probs):
    """Evaluate probability quality before applying the bound of five internal cuts."""
    total = 0
    brier = nll = 0.
    for cuts, values in zip(expected, probs, strict=True):
        targets(len(values)+1, cuts)
        for i, p in enumerate(values, 1):
            if not 0 <= p <= 1:
                raise ValueError('Nonfinite or mis-scaled score')
            y = int(i in cuts)
            nll -= math.log(max(p if y else 1.-p, 1e-15))
            brier += (p-y)**2
            total += 1
    if not total:
        raise ValueError('Missing valid candidate gaps')
    return dict(gaps=total, bce_clipped=nll/total, brier=brier/total)


@torch.inference_mode()
def validation(net, data, size=128):
    net.eval()
    nll = count = 0
    probs = []
    for j in range(0, len(data), size):
        batch = data[j:j+size]
        loss, gaps, logits = batch_loss(net, batch)
        nll += float(loss)
        count += gaps
        probs.extend(p[:len(row[1])].tolist() for p, row in zip(logits.sigmoid(), batch, strict=True))
    if not count or not math.isfinite(nll):
        raise ValueError('Missing or nonfinite development loss')
    return nll/count, probs


def fingerprint(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def bundle(path, tables, kind, threshold, weights):
    record = dict(format=FORMAT, tables=tables, kind=kind, threshold=threshold, states=weights)
    tmp = path.with_suffix('.tmp')
    torch.save(record, tmp)
    os.replace(tmp, path)
    return dict(file=path.name, sha256=digest(path))


def fit(out, kind, seed, tables, train, dev, labels, args):
    """A finished seed is reusable only for the exact matching training run."""
    name = f'{kind}_{seed}'
    model_file = out/(name+'.pt')
    end = out/(name+'.json')
    if end.exists():
        state = json.loads(end.read_bytes())
        if state['weight']['sha256'] != digest(model_file) or state['config'] != digest(out/'config.json'):
            raise ValueError('Changed seed results')
        return state
    torch.manual_seed(seed)
    rng = random.Random(seed)
    net = GapTagger(tables, kind)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr)
    param_count = sum(v.numel() for v in net.parameters())
    order = list(range(len(train)))
    best = None
    history = []
    for epoch in range(1, args.epochs+1):
        started = time.monotonic()
        rng.shuffle(order)
        net.train()
        nll = count = 0
        peak = 0.
        for j in range(0, len(order), args.batch_size):
            opt.zero_grad(set_to_none=True)
            loss, gaps, _ = batch_loss(net, [train[i] for i in order[j:j+args.batch_size]])
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite gap loss')
            (loss/gaps).backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            nll += loss.item()
            count += gaps
            peak = max(peak, norm.item())
        dev_loss, probs = validation(net, dev)
        scores = metrics(labels, probs, .5)
        row = dict(epoch=epoch, online_bce=nll/count, gaps=count, peak_grad=peak,
                   dev_bce=dev_loss, dev_at_half=scores, seconds=time.monotonic()-started)
        history.append(row)
        if best is None or dev_loss < best['dev_bce']:
            best = dict(epoch=epoch, dev_bce=dev_loss, state=copy.deepcopy(net.state_dict()), scores=probs)
        write_record(out/(name+'_epochs.json'), history)
        print('DEV', name, epoch, round(nll/count, 6), round(dev_loss, 6), scores['correct'],
              round(row['seconds'], 2), flush=True)
    threshold = tune(labels, best['scores'])
    weight = bundle(model_file, tables, kind, threshold['chosen']['threshold'], [best['state']])
    result = dict(kind=kind, seed=seed, config=digest(out/'config.json'), parameters=param_count,
                  selected=best['epoch'], dev_bce=best['dev_bce'], development=threshold,
                  weight=weight, history=history)
    write_record(end, result)
    return result


def train_models(training, validation_rows, args):
    if (not training or not validation_rows or args.epochs < 1 or args.batch_size < 1 or
            not 0 < args.lr < 1 or not args.seeds or len(set(args.seeds)) != len(args.seeds) or
            not args.models or set(args.models)-{'context', 'local'} or len(set(args.models)) != len(args.models)):
        raise ValueError('Invalid tagging controls')
    out = args.output
    tables = build_vocab(row['goal'] for row in training)
    train = dataset(training, tables)
    dev = dataset(validation_rows, tables)
    labels = [r['splits'] for r in validation_rows]
    config = dict(format=FORMAT, train=metadata(training), dev=metadata(validation_rows),
                  fingerprint=fingerprint([training, validation_rows]), vocabulary=fingerprint(tables),
                  seeds=args.seeds, models=args.models, epochs=args.epochs, batch=args.batch_size,
                  lr=args.lr, torch=str(torch.__version__), threads=torch.get_num_threads(),
                  code=dict(trainer=digest(Path(__file__)),
                            model=digest(Path(__file__).resolve().parents[2] /
                                         'internnav/model/utils/context_boundaries.py')))
    header = out/'config.json'
    if header.exists():
        if not args.resume or json.loads(header.read_bytes()) != config:
            raise ValueError('Run directory exists or inputs changed')
    elif out.exists() and any(out.iterdir()):
        raise ValueError('Unidentified existing files')
    else:
        write_record(header, config)
    print('CORPUS', len(train), len(dev), config['fingerprint'], flush=True)
    result = dict(config=digest(header), models={})
    for kind in args.models:
        runs = [fit(out, kind, seed, tables, train, dev, labels, args) for seed in args.seeds]
        states = [torch.load(out / r['weight']['file'], map_location='cpu',
                             weights_only=True)['states'][0] for r in runs]
        nets = []
        for state in states:
            model = GapTagger(tables, kind)
            model.load_state_dict(state, strict=True)
            nets.append(model.eval())
        tagger = ContextSegmenter(nets, tables, .5)
        texts = [r['goal'] for r in validation_rows]
        probs = [p for i in range(0, len(texts), 128) for p in tagger.scores(texts[i:i+128])]
        dev_scores = tune(labels, probs)
        t = dev_scores['chosen']['threshold']
        pack = bundle(out/(kind+'.pt'), tables, kind, t, states)
        loaded = ContextSegmenter.load(out / pack['file'])
        verify = [p for i in range(0, len(texts), 128) for p in loaded.scores(texts[i:i+128])]
        if probs != verify or t != loaded.threshold:
            raise ValueError('Reloaded tagger changed validation outputs')
        result['models'][kind] = dict(weight=pack, development=dev_scores, scores=calibration(labels, probs),
                                      runs=[{k: r[k] for k in ('seed', 'selected', 'dev_bce', 'weight')}
                                            for r in runs])
        write_record(out/(kind+'_dev.json'), dict(weight=pack, predictions=probs))
        print('ENSEMBLE', kind, dev_scores['chosen'], flush=True)
    write_record(out/'summary.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('train', 'dev', 'starts', 'manifest', 'output'):
        parser.add_argument('--'+key, required=True, type=Path)
    parser.add_argument('--exclude', type=Path, required=True, nargs=2)
    parser.add_argument('--models', nargs='+', choices=('context', 'local'), default=['context', 'local'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 314, 2026])
    parser.add_argument('--epochs', type=int, default=16)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=.003)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    training, dev = registered_corpus(args)
    train_models(training, dev, args)


if __name__ == '__main__':
    main()
