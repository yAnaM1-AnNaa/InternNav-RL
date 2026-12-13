"""Develop nonnegative combinations of gap logits without any test references or predictions."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
import torch

from scripts.eval.predict_start_outlines import digest
from scripts.eval.predict_text_panels import check, load_model
from scripts.eval.route_panel import write_once
from scripts.train.fit_context_boundaries import calibration, fingerprint, targets, tune
from scripts.train.fit_fgr_boundaries import registered_corpus
from scripts.train.fit_wordpiece_boundaries import DATA_ID

BASES = ('context', 'lora', 'full')
COMBINATIONS = ('scale', 'equal', 'stack')


def features(probs):
    lengths = [len(p) for p in probs[BASES[0]]]
    columns = []
    for key in BASES:
        if [len(p) for p in probs[key]] != lengths:
            raise ValueError('Different gap correspondence')
        x = np.concatenate([np.asarray(q, dtype=float) for q in probs[key]])
        if x.ndim != 1 or not ((x >= 0) & (x <= 1)).all():
            raise ValueError('Invalid probability')
        columns.append(logit(np.clip(x, 1.e-6, 1.-1.e-6)))
    return np.column_stack(columns), np.cumsum(lengths)


def parameters(x, y, kind):
    if (kind not in COMBINATIONS or x.ndim != 2 or x.shape != (len(y), len(BASES)) or not len(y)
            or y.shape != (len(y),) or not np.isin(y, [0, 1]).all() or not np.isfinite(x).all()):
        raise ValueError('Invalid stacking inputs')
    count = 1 if kind == 'scale' else len(BASES)
    a = np.column_stack((x[:, :count], np.ones(len(y))))
    initial = np.array([1./count]*count+[0.])

    def objective(theta):
        z, error = a @ theta, theta-initial
        val = np.sum(np.logaddexp(0., z)-y*z)+.5*(error @ error)
        return val, a.T @ (expit(z)-y)+error

    if kind != 'equal':
        fit = minimize(objective, initial, method='L-BFGS-B', jac=True,
                       bounds=[(0, None)]*count+[(None, None)], options={'ftol': 1.e-14})
        if not fit.success or not np.isfinite(fit.x).all():
            raise RuntimeError(fit.message)
        values = fit.x
    else:
        values = initial
    coefs = values[:-1].tolist()+[0.]*(len(BASES)-count)
    return dict(weights=coefs, intercept=float(values[-1]))


def combine(x, ends, params):
    weights = np.array(params['weights'])
    if (weights.shape != (len(BASES),) or not (weights >= 0).all() or not np.isfinite(weights).all()
            or not np.isfinite(params['intercept']) or ends[-1] != len(x) or (np.diff(ends) < 0).any()):
        raise ValueError('Bad stacked model or lengths')
    p = expit(x @ weights+params['intercept'])
    return [arr.tolist() for arr in np.split(p, ends[:-1])]


def fit(args):
    train, dev = registered_corpus(args)
    if fingerprint([train, dev]) != DATA_ID or len(dev) != 402:
        raise ValueError('Changed training or development assignment')
    texts = [r['goal'] for r in dev]
    labels = [r['splits'] for r in dev]
    inputs = [dict(uid=str(i), instruction=t) for i, t in enumerate(texts)]
    sources, probs = {}, {}
    torch.set_num_threads(2)
    for key in BASES:
        sources[key], predict = load_model(args.root, args.archive, key)
        size = 128 if key == 'context' else 64
        probs[key] = [r for i in range(0, len(texts), size) for r in predict(texts[i:i+size])]
        check(inputs, probs[key])
        print('BASE', key, calibration(labels, probs[key]), flush=True)
    x, ends = features(probs)
    if int(ends[-1]) != 8763:
        raise ValueError('Changed development gap count')
    y = np.concatenate([targets(len(p)+1, ref).numpy() for p, ref in zip(probs['context'], labels, strict=True)])
    folder = args.root/'combination'
    write_once(folder/'dev_inputs.json', dict(sources=sources, probabilities=probs, labels=labels))
    card = dict(data=DATA_ID, inputs=digest(folder/'dev_inputs.json'), bases=list(BASES),
                sources=sources, models={})
    for name in COMBINATIONS:
        params = parameters(x, y, name)
        scores = combine(x, ends, params)
        decision = tune(labels, scores)
        loss = calibration(labels, scores)
        card['models'][name] = dict(params=params, development=decision, loss=loss)
        print('COMBINATION', name, decision['chosen']['correct'], decision['chosen']['threshold'], params, loss)
    write_once(folder/'card.json', card)
    print('FROZEN', digest(folder/'card.json'))


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'archive', 'manifest', 'starts', 'train', 'dev'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--exclude', type=Path, nargs=2, required=True)
    return parser.parse_args()


if __name__ == '__main__':
    fit(options())
