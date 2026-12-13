"""Learn conditional gap probabilities from the fixed text split, then lock exact MAP decoding."""
import copy
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.nn.functional import binary_cross_entropy_with_logits

from internnav.model.utils.context_boundaries import build_vocab, padded
from internnav.model.utils.previous_cut import (
    FORMAT, METHODS, PreviousSegmenter, PreviousTagger, joint_loss, marginals, paths, teacher,
)
from scripts.eval.predict_start_outlines import digest
from scripts.eval.route_panel import write_once
from scripts.eval.run_interactive import write_record
from scripts.train.fit_context_boundaries import THRESHOLDS, calibration, dataset, fingerprint, tune
from scripts.train.fit_encoder_stack import options
from scripts.train.fit_fgr_boundaries import registered_corpus
from scripts.train.fit_wordpiece_boundaries import DATA_ID

SEEDS = (42, 314, 2026)
BATCH, EPOCHS, LR = 128, 16, .003


def choose(labels, predictions):
    grid = []
    for q in THRESHOLDS:
        decoded = [result.choose(q) for result in predictions]
        exact = sum(a == b for a, b in zip(labels, decoded, strict=True))
        f1 = [2*len(set(a) & set(b))/(len(a)+len(b)) if a or b else 1. for a, b in zip(labels, decoded)]
        grid.append(dict(threshold=q, n=len(labels), correct=exact, boundary_f1=float(np.mean(f1))))
    best = max(grid, key=lambda x: (x['correct'], x['boundary_f1'],
                                    -abs(round(100*x['threshold'])-50), -x['threshold']))
    return dict(chosen=best, grid=grid)


def loss(model, rows):
    inputs, labels = zip(*rows, strict=True)
    y = pad_sequence(labels, batch_first=True, padding_value=-1.)
    mask = y >= 0.
    z = teacher(model(*padded(inputs)), y)
    return binary_cross_entropy_with_logits(z[mask], y[mask], reduction='sum'), int(mask.sum())


@torch.inference_mode()
def evaluate(model, records):
    model.eval()
    terms = [loss(model, records[i:i+BATCH]) for i in range(0, len(records), BATCH)]
    result = sum(float(t) for t, _ in terms)/sum(n for _, n in terms)
    if not math.isfinite(result):
        raise ValueError('Validation loss is not finite')
    return result


def save(file, value):
    tmp = file.with_suffix('.tmp')
    torch.save(value, tmp)
    os.replace(tmp, file)
    return digest(file)


def learn(out, tables, method, seed, train, probe, dev):
    name = f'{method}_{seed}'
    header = digest(out/'config.json')
    weights, details = out/(name+'.pt'), out/(name+'.json')
    if details.exists():
        result = json.loads(details.read_bytes())
        if result['weight'] != digest(weights) or result['config'] != header:
            raise ValueError('Training result changed')
        return result
    rng = random.Random(seed)
    torch.manual_seed(seed)
    net = PreviousTagger(tables, method)
    opt = torch.optim.AdamW(net.parameters(), lr=LR)
    order = list(range(len(train)))
    epochs, best = [], None
    for epoch in range(1, EPOCHS+1):
        begin = time.monotonic()
        net.train()
        rng.shuffle(order)
        running = peak = 0.
        count = 0
        for j in range(0, len(train), BATCH):
            opt.zero_grad(set_to_none=True)
            nll, gaps = loss(net, [train[i] for i in order[j:j+BATCH]])
            if gaps <= 0 or not torch.isfinite(nll):
                raise ValueError('Missing or nonfinite training data')
            (nll/gaps).backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            peak = max(peak, float(norm))
            opt.step()
            running += nll.item()
            count += gaps
        dev_nll = evaluate(net, dev)
        probe_nll = evaluate(net, probe)
        if best is None or best['dev_nll'] > dev_nll:
            best = dict(epoch=epoch, dev_nll=dev_nll, state=copy.deepcopy(net.state_dict()))
        epochs.append(dict(epoch=epoch, online_nll=running/count, probe_nll=probe_nll,
                           dev_nll=dev_nll, gaps=count, grad=peak, seconds=time.monotonic()-begin))
        write_record(out/(name+'_epochs.json'), epochs)
        print('EPOCH', name, epoch, *(round(t, 6) for t in (running/count, probe_nll, dev_nll)),
              round(epochs[-1]['seconds'], 3), flush=True)
    net.load_state_dict(best['state'])
    if not math.isclose(evaluate(net, dev), best['dev_nll'], abs_tol=1.e-7):
        raise RuntimeError('Reloading changed the validation score')
    result = dict(config=header, seed=seed, method=method, parameters=sum(p.numel() for p in net.parameters()),
                  selected=best['epoch'], dev_nll=best['dev_nll'], history=epochs, weight=save(weights, best['state']))
    write_record(details, result)
    return result


def conditional(model, texts):
    return [p for i in range(0, len(texts), BATCH) for p in model.conditional(texts[i:i+BATCH])]


def freeze(dest, method, tables, dev, records):
    states = [torch.load(dest/f"{method}_{r['seed']}.pt", weights_only=True, map_location='cpu') for r in records]
    nets = []
    for state in states:
        model = PreviousTagger(tables, method)
        model.load_state_dict(state)
        nets.append(model)
    texts, labels = [r['goal'] for r in dev], [r['splits'] for r in dev]
    raw = conditional(PreviousSegmenter(tables, nets, .5), texts)
    marg = [marginals(q) for q in raw]
    dev_score = choose(labels, [paths(q) for q in raw])
    marg_score = tune(labels, marg)
    gaps = sum(map(len, raw))
    nll = sum(joint_loss(q, ref) for q, ref in zip(raw, labels, strict=True))/gaps
    path = dest/f'{method}.pt'
    threshold = dev_score['chosen']['threshold']
    weight = save(path, dict(format=FORMAT, method=method, tables=tables, states=states, threshold=threshold))
    verify = conditional(PreviousSegmenter.load(path), texts)
    if any(not np.array_equal(x, y) for x, y in zip(raw, verify, strict=True)):
        raise ValueError('Cannot reproduce exported probabilities')
    print('FROZEN', method, threshold, dev_score['chosen']['correct'], round(nll, 7), weight, flush=True)
    return dict(weight=weight, nll=nll, gaps=gaps, marginal=calibration(labels, marg), decoder=dev_score,
                independent=marg_score, seeds=[{k: r[k] for k in ('seed', 'weight', 'dev_nll', 'selected')}
                                               for r in records])


def train_all(args):
    training, development = registered_corpus(args)
    if fingerprint([training, development]) != DATA_ID:
        raise ValueError('Mismatch with context control')
    out = args.root/'previous'
    tables = build_vocab(r['goal'] for r in training)
    ref = json.loads((args.root/'context/config.json').read_bytes())
    src = Path(__file__).resolve().parents[2]
    code = {m: digest(src/'internnav/model/utils'/(m+'.py')) for m in ('context_boundaries', 'previous_cut')}
    if ref['vocabulary'] != fingerprint(tables) or ref['code']['model'] != code['context_boundaries']:
        raise ValueError('Different lexical encoding')
    train, dev = dataset(training, tables), dataset(development, tables)
    probe = sorted(range(len(train)), key=lambda i: fingerprint(training[i]['key']))[:512]
    config = dict(fingerprint=DATA_ID, vocabulary=ref['vocabulary'], mode=list(METHODS), seeds=list(SEEDS),
                  batch=BATCH, epochs=EPOCHS, lr=LR, probe=probe, torch=str(torch.__version__),
                  threads=torch.get_num_threads(), trainer=digest(Path(__file__)), code=code)
    write_once(out/'config.json', config)
    summary = dict(config=digest(out/'config.json'), models={})
    for method in METHODS:
        rows = [learn(out, tables, method, seed, train, [train[i] for i in probe], dev) for seed in SEEDS]
        summary['models'][method] = freeze(out, method, tables, development, rows)
        write_record(out/'summary.json', summary)


if __name__ == '__main__':
    torch.set_num_threads(2)
    train_all(options())
