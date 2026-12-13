"""Learn causal step-localization scores from teacher recordings, separated by scene."""
import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from internnav.model.utils.instruction_spans import project
from internnav.model.utils.step_progress import FEATURES, FORMAT, ProgressScorer, design, trajectory
from scripts.eval.predict_start_outlines import digest
from scripts.eval.route_progress import estimate, grouped, samples
from scripts.eval.run_interactive import write_record
from scripts.train.fit_context_boundaries import fingerprint

SEEDS = (42, 314, 2026)
FILES = {
    'train': ('g2/train', 'f34d0c26553bd4a4bac5430e49fb068dd92dc29f726a161d8b0fdf8243666d62'),
    'dev': ('g2/dev', '12febf2e845028a0161ca89b666e8728172d4a49af36bf94909f3f4123c802a7'),
    'g2': ('g2/test', '3e21c8355b889ae0f0cf38215887c2a04b2fb181f0dbc16f4333a3d520959cd6'),
    'g3': ('g3/test', '8248cbbdb2355ce86df3729d2dffebe1c441e8c9b57ccf08a7721c98e32e16e9'),
}


@dataclass(frozen=True)
class LabeledRoute:
    key: tuple
    uid: str
    instruction: str
    steps: list
    poses: np.ndarray
    history: np.ndarray
    target: torch.Tensor
    cuts: list


def manifest(folder, name):
    rel, sha = FILES[name]
    path = folder/(rel+'.full.jsonl')
    if digest(path) != sha:
        raise ValueError('Unexpected split '+name)
    return path


def read(folder, name):
    path = manifest(folder, name)
    records = [r for group in grouped(path).values() for r in group]
    rows, hash_values = [], {}
    for (key, steps, travel, ids), item in zip(samples(path, folder/'r2'), records, strict=True):
        scene, route = key
        source = folder/'r2'/scene/route/'state.npz'
        if key != (item['scene_id'], str(item['route_id'])):
            raise ValueError('Wrong route label')
        if (scene, route) not in hash_values:
            hash_values[key] = digest(source)
        with np.load(source, allow_pickle=False) as values:
            poses = values['poses'][:ids[-1]].astype(np.float64)
        history = trajectory(poses)
        if not np.allclose(travel[:ids[-1]], history[:, 0], atol=1.e-5, rtol=1.e-5):
            raise ValueError('Different travel distances')
        target = torch.from_numpy(np.repeat(np.arange(len(steps)), np.diff(ids)))
        cuts = project(item['goal'], steps)
        if None in cuts or cuts != sorted(set(cuts)) or len(cuts)+1 != len(steps):
            raise ValueError('Nonmonotonic reference')
        uid = '/'.join([scene, route, str(item['episode_id'])])
        rows.append(LabeledRoute(key, uid, item['goal'], steps, poses, history, target, [0, *cuts]))
    if len({r.uid for r in rows}) != len(rows):
        raise ValueError('Duplicate recording')
    identity = dict(scenes=sorted({r.key[0] for r in rows}), routes=len(hash_values), instructions=len(rows),
                    frames=sum(len(r.target) for r in rows), manifest=digest(path),
                    tracks=fingerprint(sorted(hash_values.items())), ids=fingerprint([r.uid for r in rows]))
    return rows, identity


def check_disjoint(*splits):
    scenes, texts = set(), set()
    for data in splits:
        new = {row.key[0] for row in data}
        sources = {' '.join(row.instruction.casefold().split()) for row in data}
        if scenes & new or texts & sources:
            raise ValueError('Overlapping scene or instruction')
        scenes.update(new)
        texts.update(sources)


def transform(data, lengths, mode):
    counts = Counter(r.key for r in data)
    return [(r.key, design(r.steps, r.history, lengths, mode), r.target, 1./counts[r.key]) for r in data]


def collate(rows):
    x, y, masks, weights = [], [], [], []
    for key, values, target, w in rows:
        n, k, _ = values.shape
        if n != len(target) or not 1 <= k <= 6 or (target < 0).any() or (target >= k).any():
            raise ValueError('Inconsistent progress sequence')
        x.append(F.pad(values, (0, 0, 0, 6-k)))
        masks.append((torch.arange(6) >= k).expand(n, -1))
        y.append(target)
        weights.append(torch.full((n,), w/n))
    return tuple(torch.cat(a) for a in [x, y, masks, weights])


def forward(net, rows):
    x, y, mask, weights = collate(rows)
    logits = net(x).masked_fill(mask, -torch.inf)
    losses = F.cross_entropy(logits, y, reduction='none')
    return (losses*weights).sum(), ((logits.argmax(1) == y)*weights).sum(), weights.sum()


@torch.no_grad()
def evaluate(net, rows):
    net.eval()
    sums = np.sum([[float(v) for v in forward(net, rows[i:i+16])] for i in range(0, len(rows), 16)], axis=0)
    return dict(ce=float(sums[0]/sums[2]), accuracy=float(sums[1]/sums[2]))


def fit(train, dev, mode, seed):
    torch.manual_seed(seed)
    net = ProgressScorer(mode)
    opt = torch.optim.AdamW(net.parameters(), lr=.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 40, eta_min=.0003)
    order = list(range(len(train)))
    best, history = None, []
    for epoch in range(1, 41):
        random.Random(seed*1000+epoch).shuffle(order)
        net.train()
        loss_sum = weight = peak = 0.
        for offset in range(0, len(order), 16):
            batch = [train[i] for i in order[offset:offset+16]]
            opt.zero_grad(set_to_none=True)
            loss, _, n = forward(net, batch)
            (loss/n).backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            peak = max(peak, float(norm))
            opt.step()
            loss_sum += float(loss.detach())
            weight += float(n)
        validation = evaluate(net, dev)
        fixed = evaluate(net, train)
        history.append(dict(epoch=epoch, online=loss_sum/weight, train=fixed, dev=validation,
                            peak_gradient=peak, lr=opt.param_groups[0]['lr']))
        if best is None or validation['ce'] < best['dev_ce']:
            best = dict(state=deepcopy(net.state_dict()), epoch=epoch, dev_ce=validation['ce'])
        scheduler.step()
    print('BEST', mode, seed, best['epoch'], round(best['dev_ce'], 5),
          round(history[best['epoch']-1]['dev']['accuracy'], 5), flush=True)
    return best['state'], dict(seed=seed, epoch=best['epoch'], dev_ce=best['dev_ce'], history=history)


def run(folder, archive, output):
    (train, a), (dev, b) = (read(folder, name) for name in ('train', 'dev'))
    check_disjoint(train, dev)
    model = estimate(samples(manifest(folder, 'train'), folder/'r2'))
    if model != json.loads((archive/'progress.json').read_bytes())['training']:
        raise ValueError('Original distance baseline has changed')
    output.mkdir(exist_ok=True, parents=True)
    summary = dict(train=a, dev=b, prior=model, methods={}, torch=str(torch.__version__))
    for mode in FEATURES:
        tr, va = [transform(rows, model['distances'], mode) for rows in (train, dev)]
        states, runs = zip(*(fit(tr, va, mode, seed) for seed in SEEDS), strict=True)
        path = output/(mode+'.pt')
        torch.save(dict(mode=mode, format=FORMAT, seeds=list(SEEDS), lengths=model['distances'],
                        states=list(states), train=a, dev=b), path)
        summary['methods'][mode] = dict(runs=runs, sha256=digest(path), bytes=path.stat().st_size)
        write_record(output/(mode+'_epochs.json'), summary['methods'][mode])
    write_record(output/'training.json', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('data', 'archive', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.data, args.archive, args.output)
