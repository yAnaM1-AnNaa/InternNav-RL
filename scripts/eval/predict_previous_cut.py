"""Save exact text-only segmentations and triangular tables before reading test references."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from internnav.model.utils.context_boundaries import decode
from internnav.model.utils.previous_cut import METHODS, PreviousSegmenter, marginals, paths
from scripts.eval.predict_start_outlines import digest
from scripts.eval.route_panel import write_once
from scripts.eval.score_outline_confidence import PANELS
from scripts.train.fit_previous_cut import conditional


def compress(matrix):
    return matrix[np.tril_indices(len(matrix))]


def extract(stored, n):
    if len(stored) != n*(n+1)//2:
        raise ValueError('Corrupt conditional probability table')
    p = np.zeros((n, n), dtype=stored.dtype)
    p[np.tril_indices(n)] = stored
    return p


def decisions(p, threshold, alternate):
    marginal = marginals(p)
    best = paths(p)
    return dict(cuts=best.choose(threshold), free=best.choose(threshold, None),
                independent=decode(marginal, alternate), unlimited=decode(marginal, alternate, None))


def predict(root):
    out = root/'previous'
    summary = json.loads((out/'summary.json').read_bytes())
    if summary['config'] != digest(out/'config.json') or tuple(summary['models']) != METHODS:
        raise ValueError('Missing or changed frozen encoder')
    for model in METHODS:
        cfg = summary['models'][model]
        weight = out/(model+'.pt')
        if cfg['weight'] != digest(weight):
            raise ValueError('Wrong weights')
        segmenter = PreviousSegmenter.load(weight)
        if segmenter.threshold != cfg['decoder']['chosen']['threshold']:
            raise ValueError('Wrong MAP threshold')
        alternate = cfg['independent']['chosen']['threshold']
        for panel, (source, _) in PANELS.items():
            path = root/'transfer/inputs'/(panel+'.json')
            if digest(path) != source:
                raise ValueError('Changed transfer inputs')
            text = json.loads(path.read_bytes())['rows']
            matrices = conditional(segmenter, [r['instruction'] for r in text])
            dest = out/panel
            dest.mkdir(parents=True, exist_ok=True)
            tables = dest/(model+'.npy')
            values = np.concatenate([compress(m) for m in matrices])
            if tables.exists():
                if not np.array_equal(np.load(tables, allow_pickle=False), values):
                    raise ValueError('Changed predictions')
            else:
                tmp = dest/(model+'.tmp.npy')
                np.save(tmp, values, allow_pickle=False)
                tmp.replace(tables)
            rows = []
            for r, matrix in zip(text, matrices, strict=True):
                decision = decisions(matrix, segmenter.threshold, alternate)
                rows.append(dict(uid=r['uid'], n=len(matrix), **decision))
            file = dest/(model+'.json')
            write_once(file, dict(inputs=source, weight=cfg['weight'], threshold=segmenter.threshold,
                                  alternate=alternate, probabilities=digest(tables), rows=rows))
            print('PREDICTED', model, panel, len(rows), digest(file), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    torch.set_num_threads(2)
    predict(parser.parse_args().root)
