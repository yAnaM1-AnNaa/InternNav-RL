"""Adapt the text-only clause tagger to boundaries tied to recorded robot actions."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import random
import time

import torch

from internnav.model.utils.context_boundaries import ContextSegmenter, GapTagger
from scripts.eval.predict_start_outlines import digest
from scripts.eval.predict_text_panels import FIXED
from scripts.eval.route_boundaries import check_splits, load
from scripts.eval.route_panel import write_once
from scripts.eval.run_interactive import write_record
from scripts.train.fit_context_boundaries import (
    batch_loss, bundle, calibration, dataset, fingerprint, metrics, tune, validation,
)
from scripts.train.fit_fgr_boundaries import metadata
from scripts.train.fit_step_progress import FILES, SEEDS, manifest

LEARNING_RATES = {'scratch': .003, 'adapt': .0005}
EPOCHS = 24
BATCH = 32


def check_inputs(*groups):
    check_splits(*groups)
    texts = set()
    for rows in groups:
        keys = {' '.join(r['goal'].casefold().split()) for r in rows}
        if texts.intersection(keys):
            raise ValueError('Cross-split instruction overlap')
        texts |= keys
        for item in rows:
            cuts = item['splits']
            if None in cuts or cuts != sorted(set(cuts)):
                raise ValueError('Ambiguous source-word alignment')


def fit_seed(out, mode, seed, initial, train, dev, labels, probe):
    name = f'{mode}_{seed}'
    dest = out/(name+'.json')
    target = out/(name+'.pt')
    identity = digest(out/'config.json')
    if dest.exists():
        state = json.loads(dest.read_bytes())
        if state['config'] != identity or state['weight']['sha256'] != digest(target):
            raise ValueError('Stale training result')
        return state

    torch.manual_seed(seed)
    net = GapTagger(initial.tables, 'context')
    if mode == 'adapt':
        net.load_state_dict(initial.models[SEEDS.index(seed)].state_dict(), strict=True)
    opt = torch.optim.AdamW(net.parameters(), lr=LEARNING_RATES[mode], weight_decay=.01)
    rng = random.Random(seed)
    order = list(range(len(train)))
    best, history = None, []
    for epoch in range(EPOCHS+1):
        start = time.monotonic()
        nll = n = peak = 0
        if epoch:
            rng.shuffle(order)
            net.train()
            for j in range(0, len(order), BATCH):
                opt.zero_grad(set_to_none=True)
                loss, gaps, _ = batch_loss(net, [train[i] for i in order[j:j+BATCH]])
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite training objective')
                (loss/gaps).backward()
                grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                peak = max(peak, grad.item())
                opt.step()
                nll += loss.item()
                n += gaps
        probe_loss, _ = validation(net, probe)
        dev_loss, scores = validation(net, dev)
        values = metrics(labels, scores, .5)
        entry = dict(epoch=epoch, online_bce=nll/n if n else None, train_probe=probe_loss, dev_bce=dev_loss,
                     gaps=n, grad_peak=peak, at_half=values, seconds=time.monotonic()-start)
        history.append(entry)
        if (epoch or mode == 'adapt') and (best is None or dev_loss < best['loss']):
            best = dict(epoch=epoch, loss=dev_loss, params=deepcopy(net.state_dict()), scores=scores)
        write_record(out/(name+'_epochs.json'), history)
        if not epoch % 4:
            print('DEV', name, epoch, round(probe_loss, 6), round(dev_loss, 6), values['correct'], flush=True)

    chosen = tune(labels, best['scores'])
    pack = bundle(target, initial.tables, 'context', chosen['chosen']['threshold'], [best['params']])
    state = dict(seed=seed, mode=mode, config=identity, history=history, selected=best['epoch'],
                 dev_bce=best['loss'], development=chosen, weight=pack)
    write_record(dest, state)
    return state


def export(out, name, tagger, texts, labels):
    predicted = tagger.scores(texts)
    dev = tune(labels, predicted)
    t = dev['chosen']['threshold']
    pack = bundle(out/(name+'.pt'), tagger.tables, 'context', t, [net.state_dict() for net in tagger.models])
    check = ContextSegmenter.load(out/pack['file'])
    if check.scores(texts) != predicted or check.threshold != t:
        raise ValueError('Different predictions after reload')
    return dict(development=dev, calibration=calibration(labels, predicted), weight=pack)


def train(data, root):
    source = root/'context/context.pt'
    setup = json.loads((root/'context/config.json').read_bytes())
    if digest(source) != FIXED['context'] or setup['seeds'] != list(SEEDS):
        raise ValueError('Unexpected language source')
    out = root/'alignment'
    base = ContextSegmenter.load(source)
    if len(base.models) != len(SEEDS) or setup['vocabulary'] != fingerprint(base.tables):
        raise ValueError('Missing initial parameters')
    training, dev = [load(manifest(data, name)) for name in ('train', 'dev')]
    check_inputs(training, dev)
    train_data, dev_data = [dataset(rows, base.tables) for rows in (training, dev)]
    labels, texts = [r['splits'] for r in dev], [r['goal'] for r in dev]
    subset = sorted(range(len(training)), key=lambda i: fingerprint(['probe-v1', *training[i]['key']]))[:128]
    probe = [train_data[i] for i in subset]
    cfg = dict(source=FIXED['context'], train=metadata(training), dev=metadata(dev),
               files={name: FILES[name][1] for name in ('train', 'dev')}, probe_indices=subset,
               lr=LEARNING_RATES, batch=BATCH, epochs=EPOCHS, seeds=list(SEEDS),
               code=digest(Path(__file__)), torch=str(torch.__version__), threads=torch.get_num_threads())
    write_once(out/'config.json', cfg)
    result = dict(config=digest(out/'config.json'), models={})
    models = result['models']
    raw_scores = base.scores(texts)
    models['context'] = dict(chosen=metrics(labels, raw_scores, base.threshold),
                             calibration=calibration(labels, raw_scores), weight=dict(sha256=cfg['source']))
    models['adjust'] = export(out, 'adjust', base, texts, labels)
    for mode in LEARNING_RATES:
        runs = [fit_seed(out, mode, seed, base, train_data, dev_data, labels, probe) for seed in SEEDS]
        nets = [ContextSegmenter.load(out/r['weight']['file']).models[0] for r in runs]
        models[mode] = export(out, mode, ContextSegmenter(nets, base.tables, .5), texts, labels)
        models[mode]['runs'] = [{k: r[k] for k in ('seed', 'weight', 'selected', 'dev_bce')} for r in runs]
    write_record(out/'summary.json', result)
    for name, row in models.items():
        c = row['chosen'] if name == 'context' else row['development']['chosen']
        print('FINAL', name, c['threshold'], c['correct'], c['n'], row['calibration']['bce_clipped'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ('data', 'root'):
        parser.add_argument('--'+opt, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    train(args.data, args.root)
