"""Check temporal tracking on real odometry, including repeated and coarser observations."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from internnav.model.utils.instruction_spans import words
from internnav.model.utils.step_progress import StepTracker, design, trajectory
from internnav.model.utils.tagged_outline import ContextOutline
from internnav.model.utils.temporal_progress import MODES, TemporalTracker, choose
from scripts.eval.predict_start_outlines import digest
from scripts.eval.run_interactive import write_record
from scripts.eval.score_step_progress import automatic, suffix_metrics
from scripts.train.fit_step_progress import check_disjoint, read
from scripts.train.fit_temporal_progress import BASELINE

ALIGNMENT = 'a90d6294aac9907abd0622c268a7394156cdc6857a6b36899b34fc69b3a864c3'
METHODS = ('history', 'hold', 'recurrent', 'chain', 'chain_map')
CONDITIONS = ('reference', 'automatic')
LEVELS = ('full', 'even', 'thin')


def load(path):
    return json.loads(path.read_bytes())


def restore(root):
    folder = root/'temporal'
    files = dict(history=root/'progress/history.pt', tagger=root/'alignment/adapt.pt')
    if digest(files['history']) != BASELINE or digest(files['tagger']) != ALIGNMENT:
        raise ValueError('Changed comparison models')
    models = dict(history=StepTracker.load(files['history']))
    for name in MODES:
        info = load(folder/(name+'.json'))
        files[name] = folder/(name+'.pt')
        if info['identity'] != digest(folder/'config.json') or digest(files[name]) != info['sha256']:
            raise ValueError('Estimator identity changed')
        models[name] = TemporalTracker.load(files[name])
        if models[name].lengths != models['history'].lengths:
            raise ValueError('Changed odometry prior')
    return models, ContextOutline(files['tagger']), {k: digest(p) for k, p in files.items()}


def summarize_steps(tracker, values, steps, poses, check):
    data = []
    tracker.reset(steps)
    for pose in poses:
        result = tracker.update(pose)
        data.append(result['probabilities'])
        if result != tracker.update(pose):
            raise ValueError('An unchanged pose advanced the tracker')
    online = np.array(data)
    largest = float(np.max(np.abs(online-values)))
    check['frames'] += len(values)
    check['max_error'] = max(check['max_error'], largest)
    for median in ([False, True] if tracker.mode == 'chain' else [False]):
        a = choose(torch.Tensor(online), median=median)
        b = choose(torch.Tensor(values), median=median)
        check['different_choices'] += int((a != b).sum())
    if largest > 2.e-5:
        raise ValueError('Offline estimates do not reproduce online inference')
    return online


@torch.inference_mode()
def infer(models, steps, poses, verify=None):
    changed = np.r_[True, (np.diff(poses, axis=0) != 0).any(1)]
    index = torch.from_numpy(np.cumsum(changed)-1)
    x = design(steps, trajectory(poses[changed]), models['history'].lengths, 'history')
    counts = torch.tensor([len(steps)])
    probabilities = {'history': models['history'].probabilities(x).index_select(0, index).numpy()}
    for m in MODES:
        tracker = models[m]
        values = torch.stack([net(x[None], counts)[0][0] for net in tracker.models]).mean(0)
        values = values.index_select(0, index).numpy()
        if not (np.isfinite(values).all() and values.min() >= -1.e-6 and
                np.allclose(values.sum(1), 1., atol=2.e-5)):
            raise ValueError('Invalid step distribution')
        if verify is not None:
            values = summarize_steps(tracker, values, steps, poses, verify[m])
        probabilities[m] = values
    chosen = {m: q.argmax(1) for m, q in probabilities.items()}
    chosen['hold'] = np.maximum.accumulate(chosen['history'])
    chosen['chain_map'] = chosen['chain']
    chosen['chain'] = choose(torch.Tensor(probabilities['chain']), median=True).numpy()
    if (np.diff(chosen['chain']) < 0).any():
        raise ValueError('Median moved backwards')
    return chosen, probabilities


def evaluate_predictions(row, starts, result, reference, indices):
    guesses, probabilities = result
    n = len(words(row.instruction))
    targets = row.target.numpy()[indices]
    expected = np.asarray(row.cuts)[targets]
    metrics = {}
    for name, chosen in guesses.items():
        selected = chosen[indices] if len(chosen) == len(row.target) else chosen
        estimates = np.asarray(starts)[selected]
        scores = suffix_metrics(n, expected, estimates)
        scores['jump'] = np.diff(selected, prepend=selected[0]) > 1
        if reference:
            key = {'hold': 'history', 'chain_map': 'chain'}.get(name, name)
            q = probabilities[key]
            q = q[indices] if len(q) == len(row.target) else q
            scores['ce'] = -np.log(np.clip(q[np.arange(len(targets)), targets], 1.e-12, 1.))
        metrics[name] = {k: float(np.mean(v)) for k, v in scores.items()}
    return metrics


def estimate(row, models, tagger, checks):
    auto, cuts, rejected = automatic(tagger, row.instruction)
    entry = dict(scene=row.key[0], route=row.key[1], uid=row.uid, frames=len(row.poses), rejected=rejected)
    frame_ids = np.arange(len(row.poses))
    even = frame_ids[::2]
    for condition, steps, starts in [('reference', row.steps, row.cuts), ('automatic', auto, cuts)]:
        full = infer(models, steps, row.poses, checks)
        thin = infer(models, steps, row.poses[::2])
        record = {}
        for level, data, indices in [('full', full, frame_ids), ('even', full, even), ('thin', thin, even)]:
            record[level] = evaluate_predictions(row, starts, data, condition == 'reference', indices)
        entry[condition] = record
    return entry


def report(rows, condition, draws=5000):
    groups = defaultdict(list)
    for r in rows:
        groups[(r['scene'], r['route'])].append(r[condition])
    scenes = sorted({s for s, _ in groups})
    scene_id = {s: i for i, s in enumerate(scenes)}
    samples = np.random.default_rng(42).integers(len(scenes), size=(draws, len(scenes)))
    sizes = np.zeros(len(scenes))
    fields = list(rows[0][condition]['full']['history'])
    total = np.zeros((len(scenes), len(LEVELS), len(METHODS), len(fields)))
    for (scene, route), items in groups.items():
        block = np.array([[[[v[level][m][k] for k in fields] for m in METHODS] for level in LEVELS]
                          for v in items])
        sizes[scene_id[scene]] += 1
        total[scene_id[scene]] += block.mean(0)
    mean = total.sum(0)/len(groups)
    estimates = total[samples].sum(1)/sizes[samples].sum(1)[:, None, None, None]

    def diff(level1, method1, level2, method2):
        a, b = LEVELS.index(level1), LEVELS.index(level2)
        i, j = METHODS.index(method1), METHODS.index(method2)
        value = mean[a, i]-mean[b, j]
        ci = np.quantile(estimates[:, a, i]-estimates[:, b, j], [.025, .975], axis=0).T
        return {k: dict(delta=float(value[t]), ci95=ci[t].tolist()) for t, k in enumerate(fields)}

    means = {s: {m: dict(zip(fields, mean[i, j].tolist(), strict=True)) for j, m in enumerate(METHODS)}
             for i, s in enumerate(LEVELS)}
    return dict(instructions=len(rows), routes=len(groups), scenes=len(scenes), means=means,
                delta={m: diff('full', m, 'full', 'history') for m in METHODS[1:]},
                thinning={m: diff('thin', m, 'even', m) for m in METHODS},
                bootstrap=dict(seed=42, unit='scene', draws=draws))


def evaluate(root, folder, panel, check_stream):
    cfg = load(root/'temporal/config.json')
    (train, a), (dev, b), (test, meta) = [read(folder, k) for k in ('train', 'dev', panel)]
    check_disjoint(train, dev, test)
    if a != cfg['train'] or b != cfg['dev']:
        raise ValueError('Data drift')
    nets, tagger, hashes = restore(root)
    online = {key: dict(frames=0, max_error=0., different_choices=0) for key in MODES} if check_stream else None
    rows = []
    for i, row in enumerate(test, 1):
        rows.append(estimate(row, nets, tagger, online))
        if not i % 40:
            print('CHECK', panel, i, len(test), flush=True)
    scores = {k: report(rows, k) for k in CONDITIONS}
    original = load(root/'progress/online'/panel/'summary.json')
    aligned = load(root/'alignment'/panel/'summary.json')
    prior = dict(reference=original['scores']['reference']['all']['means']['history']['correct'],
                 automatic=aligned['localization']['means']['adapt']['correct'])
    for name, result in scores.items():
        values = result['means']['full']
        if abs(values['history']['correct']-prior[name]) > 1.e-10:
            raise ValueError(f'{panel} {name} baseline drifted {prior[name]} {values["history"]["correct"]}')
        print('RESULT', panel, name, {k: round(v['correct'], 6) for k, v in values.items()}, flush=True)
    dest = root/'temporal'/('stream' if online else 'batch')/panel
    write_record(dest/'values.json', rows)
    write_record(dest/'summary.json', dict(panel=panel, identity=meta, weights=hashes, runtime=online,
                                          results=scores, values=digest(dest/'values.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('data', 'root'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--check-stream', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for name in ('g2', 'g3'):
        evaluate(args.root, args.data, name, args.check_stream)
