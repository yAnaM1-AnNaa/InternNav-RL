"""Compare lightweight action segmenters and verify the original view before and after use."""
import argparse
from pathlib import Path

import torch

from internnav.model.utils.action_boundaries import BoundaryModes
from internnav.model.utils.context_boundaries import ContextSegmenter, decode
from scripts.eval.predict_start_outlines import digest
from scripts.eval.score_route_boundaries import MAIN, load_taggers, score_panels
from scripts.eval.score_route_panel import load
from scripts.train.fit_route_boundaries import SEEDS


def series(net, texts):
    return [net.threshold, [p for i in range(0, len(texts), 64) for p in net.scores(texts[i:i+64])]]


def verify_views(old, modes, archived, texts, predicted):
    """Run all strings through clause, action, clause without touching any reference boundaries."""
    before = series(modes.clause, texts)
    tuned = series(modes.action, texts)
    after = series(modes.clause, texts)
    if before != after or before != old or before != list(predicted['context']):
        raise ValueError('Wrong or changed original probabilities')
    if tuned != series(archived, texts) or tuned != list(predicted['action']):
        raise ValueError('Active adapter differs from the merged model')
    threshold, probs = old
    for row, other in zip(probs, after[1], strict=True):
        if decode(row, threshold) != decode(other, after[0]):
            raise ValueError('Changed clause output')
    return dict(texts=len(texts), gaps=sum(map(len, probs)), original_errors=0, merged_errors=0)


def score(root, data):
    folder = root/'action_lora'
    saved = load(folder/'summary.json')
    meta = load(folder/'config.json')
    if (saved['config'] != digest(folder/'config.json') or
            meta['original'] != digest(root/'alignment/config.json') or
            meta['source'] != digest(root/'context/context.pt')):
        raise ValueError('Changed training data or controls')
    models = {k: v for k, v in load_taggers(root).items() if k in MAIN}
    adapter = folder/'action_delta.pt'
    if digest(adapter) != saved['models']['action']['adapter']['sha256']:
        raise ValueError('Wrong action adapter')
    modes = BoundaryModes.load(root/'context/context.pt', adapter)
    for name in ('readout', 'action'):
        path = folder/(name+'.pt')
        if digest(path) != saved['models'][name]['weight']['sha256']:
            raise ValueError('Different merged model')
        models[name] = ContextSegmenter.load(path)
    merged = models['action']
    models['action'] = modes.action
    extras = tuple(models)
    for key in ('readout', 'action'):
        for k, (seed, info) in enumerate(zip(SEEDS, saved['models'][key]['runs'], strict=True)):
            if seed != info['seed']:
                raise ValueError('Seed order changed')
            models[key+'_'+str(seed)] = ContextSegmenter([models[key].models[k]], modes.clause.tables, info['threshold'])

    def audit(panel, texts, results):
        old = load(root/'alignment'/panel/'predictions.json')
        if any(list(results[name]) != old[name] for name in MAIN):
            raise ValueError('Previously measured predictions differ')
        return verify_views(old['context'], modes, merged, texts, results)

    score_panels(root, data, models, experiment='action_lora', main=extras, audit=audit)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('data', 'root'):
        parser.add_argument('--'+option, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    score(args.root, args.data)
