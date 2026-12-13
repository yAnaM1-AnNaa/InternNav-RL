"""Predict boundaries from instruction-only manifests before reading any test references."""

import argparse
import json
import math
from pathlib import Path

import torch

from internnav.model.utils.context_boundaries import ContextSegmenter
from internnav.model.utils.instruction_spans import BoundaryModel, features, words
from internnav.model.utils.wordpiece_boundaries import EncoderSegmenter, METHODS
from scripts.eval.predict_start_outlines import digest
from scripts.eval.route_panel import write_once
from scripts.eval.text_panels import PANELS

FIXED = {
    'large': '04ecc342c3bc558842509e236411590861eea5a9dc51c65a7146d6ba76e906c2',
    'context': 'a4ea4202082c805954018e53284436567cd5ecf1c8a16a36a21ad16cf3a89530',
    'local': '90feda1589ee808124d007f44cddfbb2abfedf03847a8c090b36d4dfb9bc67aa',
}
ENCODERS = tuple(tag+suffix for tag in METHODS for suffix in ('', '_42', '_314', '_2026'))
ALL = (*FIXED, *ENCODERS)


def weights(root, archive, key):
    if key not in ALL:
        raise ValueError('Unknown model')
    if key in FIXED:
        path = archive/'fgr_split/large.json' if key == 'large' else root/'context'/(key+'.pt')
        expected = FIXED[key]
    else:
        folder = root/'encoder/training'
        path = folder/(key+'.pt')
        record = json.loads(path.with_suffix('.json').read_bytes())
        seed = key.split('_')
        if (record['config'] != digest(folder/'config.json') or record['method'] != seed[0]
                or (len(seed) > 1 and record['seed'] != int(seed[1]))
                or (len(seed) == 1 and record['seeds'] != [42, 314, 2026])):
            raise ValueError('Mismatched encoder training record')
        expected = record['weights']['sha256']
    if digest(path) != expected:
        raise ValueError('Different model weights')
    return path, expected


def load_model(root, archive, key):
    path, signature = weights(root, archive, key)
    if key == 'large':
        cfg = json.loads(path.read_bytes())
        net = BoundaryModel(cfg)
        threshold = cfg['threshold']

        def scores(texts):
            return [[1./(1.+math.exp(-net.log_odds(f))) for f in features(x)] for x in texts]
    else:
        net = (ContextSegmenter.load(path) if key in FIXED
               else EncoderSegmenter.load(root/'encoder/base', path))
        threshold, scores = net.threshold, net.scores
    return dict(name=key, weights=signature, threshold=threshold), scores


def check(rows, scores):
    for row, probs in zip(rows, scores, strict=True):
        if (len(words(row['instruction'])) != len(probs)+1
                or not all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in probs)):
            raise ValueError(f"Invalid probability vector at {row['uid']}")


def predict(root, archive, key, panels):
    metadata, scores = load_model(root, archive, key)
    size = 128 if key in FIXED else 64
    for panel in panels:
        source = root/'transfer/inputs'/(panel+'.json')
        items = json.loads(source.read_bytes())
        texts = [r['instruction'] for r in items['rows']]
        values = [p for i in range(0, len(texts), size) for p in scores(texts[i:i+size])]
        check(items['rows'], values)
        ids = [r['uid'] for r in items['rows']]
        out = root/'transfer/predictions'/panel/(key+'.json')
        write_once(out, dict(**metadata, panel=panel, source=digest(source), ids=ids, probabilities=values))
        print('PREDICTED', panel, key, len(values), sum(map(len, values)), digest(out), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ('root', 'archive'):
        parser.add_argument('--'+item, type=Path, required=True)
    parser.add_argument('--models', choices=ALL, nargs='+', default=list(FIXED))
    parser.add_argument('--panels', choices=PANELS, nargs='+', default=list(PANELS))
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    for label in args.models:
        predict(args.root, args.archive, label, args.panels)
