"""Compare independent and forward-only step posteriors at the same training budget."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from internnav.model.utils.temporal_progress import FORMAT, MODES, TemporalProgress, TemporalTracker, choose
from scripts.eval.predict_start_outlines import digest
from scripts.eval.route_panel import write_once
from scripts.eval.run_interactive import write_record
from scripts.train.fit_step_progress import SEEDS, check_disjoint, read, transform

BASELINE = '8040e699f8af04855feb89f9fc90d1263725c42a1a892e9dba32a3782fd6ed25'


def pack(rows):
    lengths = [v.size(0) for _, v, _, _ in rows]
    counts = torch.tensor([v.size(1) for _, v, _, _ in rows])
    if (min(lengths) < 1 or counts.min() < 1 or counts.max() > 6):
        raise ValueError('Invalid lengths')
    frame_shape = (len(rows), max(lengths))
    x = torch.zeros(*frame_shape, int(counts.max()), rows[0][1].size(-1))
    y = torch.zeros(*frame_shape, dtype=torch.long)
    weights = torch.zeros(*frame_shape)
    for i, (_, design, target, weight) in enumerate(rows):
        n, k = design.shape[:2]
        if len(target) != n or target.min() < 0 or target.max() >= k or weight <= 0.:
            raise ValueError('Invalid step supervision')
        x[i, :n, :k] = design
        y[i, :n] = target
        weights[i, :n] = weight/n
    return x, counts, y, weights


def forward(net, batch):
    x, counts, y, weights = batch
    p, _ = net(x, counts)
    cls = choose(p, median=net.mode == 'chain')
    losses = -p.gather(-1, y[..., None]).squeeze(-1).clamp_min(1.e-12).log()
    return (losses*weights).sum(), ((cls == y)*weights).sum(), weights.sum()


def evaluation_batches(data):
    rows = sorted(data, key=lambda row: len(row[2]))
    return [pack(rows[i:i+16]) for i in range(0, len(rows), 16)]


@torch.inference_mode()
def evaluate(net, batches):
    net.eval()
    total = np.array([[float(v) for v in forward(net, batch)] for batch in batches]).sum(0)
    if not np.isfinite(total).all() or total[2] <= 0:
        raise ValueError('Invalid evaluation')
    return dict(ce=float(total[0]/total[2]), accuracy=float(total[1]/total[2]))


def fit(mode, seed, train, fixed, dev, out, identity):
    tag = f'{mode}_{seed}'
    final, model_path = out/(tag+'.json'), out/(tag+'.pt')
    if final.exists():
        saved = json.loads(final.read_bytes())
        if saved['identity'] != identity or saved['sha256'] != digest(model_path):
            raise ValueError('Training parameters changed')
        return torch.load(model_path, map_location='cpu', weights_only=True), saved
    torch.manual_seed(seed)
    net = TemporalProgress(mode)
    opt = torch.optim.AdamW(net.parameters(), lr=.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 40, eta_min=.0003)
    order = list(range(len(train)))
    best, history = None, []
    for epoch in range(1, 41):
        start = time.monotonic()
        random.Random(seed*1000+epoch).shuffle(order)
        net.train()
        loss_sum = weight = peak = 0.
        for i in range(0, len(order), 16):
            opt.zero_grad(set_to_none=True)
            loss, _, n = forward(net, pack([train[j] for j in order[i:i+16]]))
            (loss/n).backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            peak = max(peak, float(norm))
            loss_sum += float(loss.detach())
            weight += float(n)
        valid = evaluate(net, dev)
        probe = evaluate(net, fixed)
        elapsed = time.monotonic()-start
        history.append(dict(epoch=epoch, online=loss_sum/weight, train=probe, dev=valid,
                            peak_gradient=peak, lr=opt.param_groups[0]['lr'], seconds=elapsed))
        if best is None or valid['ce'] < best['dev_ce']:
            best = dict(state=deepcopy(net.state_dict()), epoch=epoch, dev_ce=valid['ce'])
        write_record(out/(tag+'_epochs.json'), history)
        scheduler.step()
        print('EPOCH', tag, epoch, round(probe['ce'], 6), round(valid['ce'], 6),
              round(valid['accuracy'], 5), round(elapsed, 2), flush=True)
    temp = model_path.with_suffix('.partial')
    torch.save(best['state'], temp)
    temp.replace(model_path)
    stored = torch.load(model_path, map_location='cpu', weights_only=True)
    net.load_state_dict(stored)
    if evaluate(net, dev) != history[best['epoch']-1]['dev']:
        raise ValueError('Saving changed development loss')
    result = dict(seed=seed, epoch=best['epoch'], dev_ce=best['dev_ce'], history=history,
                  identity=identity, parameters=sum(v.numel() for v in net.parameters()), sha256=digest(model_path))
    write_record(final, result)
    print('BEST', tag, best['epoch'], round(best['dev_ce'], 6), flush=True)
    return stored, result


def run(folder, root, modes):
    (train, a), (dev, b) = (read(folder, name) for name in ('train', 'dev'))
    check_disjoint(train, dev)
    saved = json.loads((root/'progress/training.json').read_bytes())
    if (a != saved['train'] or b != saved['dev'] or digest(root/'progress/history.pt') != BASELINE or
            any(r.target[0] != 0 or (r.target.diff() > 1).any() or (r.target.diff() < 0).any() or
                (np.diff(r.poses, axis=0) == 0.).all(1).any() for r in train+dev)):
        raise ValueError('Incompatible training data')
    lengths = saved['prior']['distances']
    tr, va = [transform(rows, lengths, 'history') for rows in (train, dev)]
    fixed, validation = evaluation_batches(tr), evaluation_batches(va)
    out = root/'temporal'
    src = Path(__file__).resolve()
    module = src.parents[2]/'internnav/model/utils/temporal_progress.py'
    write_once(out/'config.json', dict(train=a, dev=b, lengths=lengths, seeds=list(SEEDS), torch=str(torch.__version__),
                                      source=digest(src), module=digest(module), baseline=BASELINE))
    identity = digest(out/'config.json')
    for mode in modes:
        states, runs = zip(*(fit(mode, seed, tr, fixed, validation, out, identity) for seed in SEEDS), strict=True)
        file = out/(mode+'.pt')
        torch.save(dict(mode=mode, format=FORMAT, seeds=list(SEEDS), lengths=lengths, states=list(states),
                        identity=identity), file)
        ensemble = TemporalTracker.load(file)
        if any(evaluate(net, validation)['ce'] != r['dev_ce'] for net, r in zip(ensemble.models, runs, strict=True)):
            raise ValueError('Loaded models disagree with selected epochs')
        write_record(out/(mode+'.json'), dict(identity=identity, runs=runs, sha256=digest(file),
                                              bytes=file.stat().st_size))
        print('DONE', mode, digest(file), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('data', 'root'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--modes', choices=MODES, nargs='+', default=list(MODES))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.data, args.root, args.modes)
