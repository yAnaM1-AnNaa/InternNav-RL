"""Fit small action-boundary updates to the frozen text segmenters, with a readout control."""
import argparse
from copy import deepcopy
import hashlib
import math
from pathlib import Path
import random
import time

import torch
from torch import nn
from torch.nn.utils import parametrize

from internnav.model.utils.action_boundaries import BoundaryModes, FORMAT, LAYERS, RANK, SCALARS, SCALE, merge
from internnav.model.utils.context_boundaries import ContextSegmenter, GapTagger
from scripts.eval.predict_start_outlines import digest
from scripts.eval.predict_text_panels import FIXED
from scripts.eval.route_boundaries import load
from scripts.eval.route_panel import write_once
from scripts.eval.run_interactive import write_record
from scripts.eval.score_route_panel import load as read_json
from scripts.train.fit_context_boundaries import batch_loss, dataset, fingerprint, metrics, tune, validation
from scripts.train.fit_route_boundaries import BATCH, EPOCHS, SEEDS, check_inputs, export, manifest, metadata

RATE = .002


class Update(nn.Module):
    def __init__(self, weight):
        super().__init__()
        outputs, inputs = weight.shape
        self.A = nn.Parameter(torch.randn(inputs, RANK)/math.sqrt(inputs))
        self.B = nn.Parameter(torch.zeros(RANK, outputs))

    def forward(self, weight):
        return weight + (self.A @ self.B).T*SCALE


def install(net, mode):
    net.requires_grad_(False)
    if mode == 'readout':
        net.output.requires_grad_(True)
    elif mode == 'action':
        for key in LAYERS:
            name, field = key.rsplit('.', 1)
            parent = net.get_submodule(name)
            parametrize.register_parametrization(parent, field, Update(parent.get_parameter(field)))
        net.output[3].requires_grad_(True)
    else:
        raise ValueError('Unknown adaptation type')
    return {k: p for k, p in net.named_parameters() if p.requires_grad}


def frozen_digest(net):
    h = hashlib.sha256()
    for name, p in net.named_parameters():
        if not p.requires_grad:
            h.update(name.encode())
            h.update(p.detach().numpy().tobytes())
    return h.hexdigest()


def snapshot(net, mode):
    def value(k):
        return net.get_parameter(k).detach().clone()
    if mode == 'readout':
        return deepcopy(net.state_dict())
    updates = {k: value(k) for k in SCALARS}
    for key in LAYERS:
        name, field = key.rsplit('.', 1)
        updates[key] = {u: value(f'{name}.parametrizations.{field}.0.{u}') for u in ('A', 'B')}
    return updates


def fit(folder, mode, seed, base, training, dev, labels, probe):
    torch.manual_seed(seed)
    initial = base.models[SEEDS.index(seed)]
    net = GapTagger(base.tables, 'context')
    net.load_state_dict(initial.state_dict(), strict=True)
    with torch.random.fork_rng(devices=[]):
        trainable = install(net, mode)
    n = sum(p.numel() for p in trainable.values())
    if n != (5193 if mode == 'action' else 8321):
        raise ValueError('Unexpected trainable parameter count')
    frozen = frozen_digest(net)
    optimizer = torch.optim.AdamW(trainable.values(), lr=RATE, weight_decay=.01)
    rng = random.Random(seed)
    order, history, grads = list(range(len(training))), [], {}
    stem = f'{mode}_{seed}'
    best, step = None, 0
    for epoch in range(EPOCHS+1):
        start = time.monotonic()
        online = count = peak = 0
        if epoch:
            rng.shuffle(order)
            net.train()
            for i in range(0, len(training), BATCH):
                step += 1
                optimizer.zero_grad(set_to_none=True)
                loss, size, _ = batch_loss(net, [training[k] for k in order[i:i+BATCH]])
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite training loss')
                (loss/size).backward()
                if len(grads) < len(trainable):
                    for name, p in trainable.items():
                        if name not in grads and p.grad is not None and torch.count_nonzero(p.grad):
                            grads[name] = step
                norm = nn.utils.clip_grad_norm_(trainable.values(), 1., error_if_nonfinite=True)
                optimizer.step()
                peak = max(peak, float(norm))
                online += loss.item()
                count += size
        probe_loss, _ = validation(net, probe)
        dev_loss, probs = validation(net, dev)
        if not epoch and validation(initial, dev)[1] != probs:
            raise ValueError('Nonzero update before training')
        history.append(dict(epoch=epoch, online_bce=online/count if count else None, train_probe=probe_loss,
                            dev_bce=dev_loss, gaps=count, grad_peak=peak, seconds=time.monotonic()-start,
                            at_half=metrics(labels, probs, .5)))
        if best is None or dev_loss < best['loss']:
            best = dict(epoch=epoch, loss=dev_loss, params=snapshot(net, mode), scores=probs)
        write_record(folder/(stem+'_epochs.json'), history)
        if epoch % 6 == 0:
            print('DEV', stem, epoch, round(dev_loss, 6), flush=True)
    if set(grads) != set(trainable) or frozen != frozen_digest(net):
        raise ValueError('Gradient absent or a frozen parameter changed')
    if mode == 'action':
        restored = merge(initial, best['params'])
    else:
        restored = deepcopy(initial)
        restored.load_state_dict(best['params'], strict=True)
    if validation(restored, dev)[1] != best['scores']:
        raise ValueError('Merging changed held-out probabilities')
    th = tune(labels, best['scores'])['chosen']['threshold']
    info = dict(seed=seed, mode=mode, config=digest(folder/'config.json'), history=history,
                first_gradient=grads, frozen=frozen, selected=best['epoch'], dev_bce=best['loss'],
                threshold=th, parameters=n)
    write_record(folder/(stem+'.json'), info)
    print('SELECT', stem, best['epoch'], round(best['loss'], 6), n, flush=True)
    return restored, best['params'], {k: info[k] for k in ('seed', 'selected', 'dev_bce', 'threshold', 'parameters')}


def train(root, data):
    src = root/'context/context.pt'
    prior = read_json(root/'alignment/config.json')
    if digest(src) != FIXED['context'] or prior['seeds'] != list(SEEDS):
        raise ValueError('Changed base or seed order')
    base = ContextSegmenter.load(src)
    train_rows, dev_rows = [load(manifest(data, tag)) for tag in ('train', 'dev')]
    check_inputs(train_rows, dev_rows)
    if metadata(train_rows) != prior['train'] or metadata(dev_rows) != prior['dev']:
        raise ValueError('Different training split')
    train_data, dev = [dataset(group, base.tables) for group in (train_rows, dev_rows)]
    texts, labels = [r['goal'] for r in dev_rows], [r['splits'] for r in dev_rows]
    subset = sorted(range(len(train_rows)), key=lambda i: fingerprint(['probe-v1', *train_rows[i]['key']]))[:128]
    if subset != prior['probe_indices'] or prior['epochs'] != EPOCHS or prior['batch'] != BATCH:
        raise ValueError('Different comparison controls')
    probe = [train_data[i] for i in subset]
    folder = root/'action_lora'
    write_once(folder/'config.json', dict(code=digest(Path(__file__)), torch=str(torch.__version__), rate=RATE,
                                         batch=BATCH, seeds=list(SEEDS), rank=RANK, scale=SCALE,
                                         epochs=EPOCHS, source=digest(src),
                                         original=digest(root/'alignment/config.json'), probe=subset))
    result = dict(config=digest(folder/'config.json'), models={})
    for mode in ('readout', 'action'):
        nets, updates, runs = zip(*(fit(folder, mode, s, base, train_data, dev, labels, probe) for s in SEEDS),
                                  strict=True)
        segmenter = ContextSegmenter(nets, base.tables, .5)
        item = export(folder, mode, segmenter, texts, labels)
        item['runs'] = list(runs)
        if mode == 'action':
            target = folder/'action_delta.pt'
            torch.save(dict(format=FORMAT, base=digest(src), rank=RANK, scale=SCALE, updates=updates,
                            threshold=item['development']['chosen']['threshold']), target)
            check = BoundaryModes.load(src, target)
            if check.action.scores(texts) != segmenter.scores(texts) or check.clause.scores(texts) != base.scores(texts):
                raise ValueError('Adapter round trip failed')
            item['adapter'] = dict(file=target.name, sha256=digest(target), bytes=target.stat().st_size)
        result['models'][mode] = item
        print('GROUP', mode, item['development']['chosen'], item.get('adapter'), flush=True)
    write_record(folder/'summary.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'root'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    train(args.root, args.data)
