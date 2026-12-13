"""Interpolate two frozen lateral regressors using scene-held-out loss and trajectory errors."""
import argparse
from pathlib import Path

import numpy as np
import torch

from internnav.model.utils.lateral_correction import LateralCorrector
from scripts.eval import odometry_sensitivity as stress
from scripts.eval.replay_command_filter import aggregate
from scripts.eval.route_panel import write_once
from scripts.eval.run_interactive import fingerprint, write_record
from scripts.eval.score_route_panel import load
from scripts.train.fit_lateral_correction import BASES, assess, panel_data, reduce_rows

GRID = {f'mix{i:02d}': i/16 for i in range(17)}
ENDPOINTS = ('mix00', 'mix16')
GEOMETRY = ('expert50', 'expert100', 'prefix50', 'prefix100')


def interpolate(shape, motion, alpha):
    if (not 0 <= alpha <= 1 or shape['features'] != 'shape' or motion['features'] != 'motion'):
        raise ValueError('Expected a convex combination of shape and motion weights')
    w = LateralCorrector(motion).weights
    extended = np.zeros_like(w)
    extended[:4] = LateralCorrector(shape).weights
    combined = (1.-alpha)*extended + alpha*w
    return dict(features='motion', weights=combined.tolist(), motion_share=alpha)


def metrics(report, labels):
    return {name: {'rmse': float(np.sqrt(report['losses'][name]['mse_m2'])),
                   'mae': report['losses'][name]['mae_m'],
                   **{k: report['summary'][k]['means'][name] for k in GEOMETRY}} for name in labels}


def choose(values):
    keys = list(values[ENDPOINTS[0]])
    if not keys or set(values) != set(GRID) or any(set(v) != set(keys) for v in values.values()):
        raise ValueError('Grid or metrics missing')
    rows = np.array([[values[k][m] for m in keys] for k in GRID], dtype=float)
    if not np.isfinite(rows).all() or (rows < 0).any():
        raise ValueError('Invalid errors')
    start, end = rows[[0, -1]]
    low = np.minimum(start, end)
    width = np.abs(start-end)
    keep = width >= 1.e-5
    if not np.any(keep):
        raise ValueError('No distinguishable endpoints')
    normalized = (rows[:, keep]-low[keep])/width[keep]
    scores = {k: dict(worst=float(v.max()), mean=float(v.mean())) for k, v in zip(GRID, normalized, strict=True)}
    choice = min(GRID, key=lambda k: (scores[k]['worst'], scores[k]['mean'], GRID[k]))
    return dict(selected=choice, alpha=GRID[choice], scores=scores,
                used=[k for k, b in zip(keys, keep, strict=True) if b])


def calibrate(data, prior, folder):
    rows = []
    folds = prior['folds']
    if len(folds) != 4 or len(data) != 12 or set(folds) != {s for s, _ in data}:
        raise ValueError('Unexpected calibration split')
    for scene, fold in folds.items():
        if set(fold['train_scenes']) != set(folds)-{scene}:
            raise ValueError('Validation scene in fold')
        shape, motion = [fold['models'][prior['chosen'][k]] for k in ('shape', 'motion')]
        bank = {k: interpolate(shape, motion, a) for k, a in GRID.items()}
        for (s, route), seq in data.items():
            if s == scene:
                rows.append(dict(scene=s, route=route, **assess(seq, bank)))
        print('FOLD', scene, len(rows), flush=True)
    result = reduce_rows(rows, [*BASES, *GRID])
    values = metrics(result, GRID)
    selection = choose(values)
    models = prior['models']
    deployed = interpolate(models['shape'], models['motion'], selection['alpha'])
    write_once(folder/'balanced.json', deployed)
    selection.update(model=fingerprint(folder/'balanced.json'), original=stress.ORIGINAL,
                     scenes=sorted(folds), metrics=values)
    write_once(folder/'selection.json', selection)
    write_record(folder/'folds.json', result)
    print('CHOSEN', selection['selected'], selection['scores'][selection['selected']], flush=True)


def verify_panel(data, prior, folder, panel, source):
    info = load(folder/'selection.json')
    path = folder/'balanced.json'
    if (info['model'] != fingerprint(path) or info['original'] != stress.ORIGINAL
            or choose(info['metrics'])['alpha'] != info['alpha'] or set(info['scenes']) & {s for s, _ in data}):
        raise ValueError('Wrong selected model or split')
    shape, motion = (prior['models'][k] for k in ('shape', 'motion'))
    balanced = load(path)
    if balanced != interpolate(shape, motion, info['alpha']):
        raise ValueError('Invalid calibration coefficients')
    bank = dict(shape=shape, motion=motion, balanced=balanced)
    names = ['center']+[case+'_'+model for case in stress.CASES for model in bank]
    # Pad the shape coefficients for the common 21-element vector in the stress scorer.
    full = dict(bank, shape=interpolate(shape, motion, 0.))
    raw, noisy = [], []
    for key, seq in data.items():
        raw.append(dict(scene=key[0], route=key[1], **assess(seq, bank, verify=True)))
        noisy.append(stress.assess(key, seq, full, names))
        if len(raw) % 10 == 0:
            print('CHECKED', panel, len(raw), len(data), flush=True)
    result = reduce_rows(raw, [*BASES, *bank])
    detail = aggregate(noisy, names)
    if detail['counts']['checks'] != detail['counts']['frames']*sum(map(len, stress.CASES.values()))*len(bank):
        raise ValueError('Missing action or deployment checks')
    write_record(folder/(panel+'_stress_rows.json'), noisy)
    detail.update(names=names, values=fingerprint(folder/(panel+'_stress_rows.json')))
    result.update(stress=detail, panel=panel, model=info['model'], source=fingerprint(source),
                  bootstrap=dict(unit='scene', draws=5000, seed=42))
    write_record(folder/(panel+'.json'), result)
    print('PANEL', panel, detail['counts']['checks'], metrics(result, ['center', *bank]), flush=True)


def run(root, records, panel):
    old = root/'motion/lateral/dev.json'
    if fingerprint(old) != stress.ORIGINAL:
        raise ValueError('Changed folds')
    archive = root/'motion/filter'
    data = panel_data(records, archive, panel)
    folder = root/'motion/balanced'
    if panel == 'dev':
        calibrate(data, load(old), folder)
    else:
        verify_panel(data, load(old), folder, panel, archive/(panel+'.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--recordings', type=Path, required=True)
    parser.add_argument('--panel', choices=('dev', *stress.PANELS), required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.root, args.recordings, args.panel)
