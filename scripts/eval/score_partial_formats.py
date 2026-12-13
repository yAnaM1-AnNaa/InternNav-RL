"""Observe whether changing only the final period changes complete subtask lists."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from internnav.model.utils.context_boundaries import decode
from internnav.model.utils.instruction_spans import JOINERS, WORD, words
from internnav.model.utils.selective_outline import select_model
from scripts.eval.predict_start_outlines import digest
from scripts.eval.route_panel import write_once
from scripts.eval.run_interactive import write_record
from scripts.eval.score_encoder_stack import gap_difference
from scripts.eval.score_outline_confidence import inference
from scripts.eval.score_text_formats import SOURCES, inputs, load_models
from scripts.eval.score_text_panels import measure, report
from scripts.train.fit_text_formats import transform

PROBES = ('clean', 'plain', 'final', 'comma', 'half')
METHODS = ('context', 'augment', 'switch', 'internal')


def partial(text, uid, style):
    if style in ('clean', 'plain'):
        return transform(text, style)
    if style == 'final':
        return transform(text, 'plain').rstrip()+'.'
    if style not in ('comma', 'half'):
        raise ValueError('Unknown intervention')
    out = []
    for index, c in enumerate(transform(text, 'lower')):
        if c in '.,;!?':
            keep = (c == ',' if style == 'comma' else
                    hashlib.sha256(f'keep-half/{uid}/{index}'.encode()).digest()[0] < 128)
            if not keep:
                c = ' '
        out.append(c)
    result = ''.join(out)
    if WORD.findall(text.casefold()) != WORD.findall(result.casefold()) or words(text) != words(result):
        raise ValueError('Changed tokens')
    return result


def internal(text):
    spans = [m for m in WORD.finditer(text) if m[0].casefold() not in JOINERS]
    if len(spans) < 2:
        return 'augment'
    return select_model(text[spans[0].end():spans[-1].start()])


def predict(root, models, panel, style):
    rows = inputs(root, panel)
    texts = [partial(r['instruction'], r['uid'], style) for r in rows]
    prob = inference(models, texts)
    dest = root/'partial'/panel/style/'predictions.json'
    write_once(dest, dict(panel=panel, style=style, source=SOURCES[panel][0],
                          checkpoints=[digest(root/f) for f in ['context/context.pt', 'format/augment.pt']],
                          probabilities=prob))
    print('PREDICT', panel, style, flush=True)


def evaluate(root, panel, style):
    folder = root/'partial'/panel/style
    source = root/'transfer/scores/fixed'/panel/'values.json'
    if digest(source) != SOURCES[panel][1]:
        raise ValueError('Labels changed')
    refs = json.loads(source.read_bytes())
    prob = json.loads((folder/'predictions.json').read_bytes())['probabilities']
    items = []
    for i, (r, ref) in enumerate(zip(inputs(root, panel), refs, strict=True)):
        if any(r[k] != ref[k] for k in ('scene', 'uid', 'route')):
            raise ValueError('Incompatible labels')
        text = partial(r['instruction'], r['uid'], style)
        picks = dict(switch=select_model(text), internal=internal(text))
        scores = {k: measure(text, ref['reference'], p[i], .4) for k, p in prob.items()}
        scores.update({k: scores[m] for k, m in picks.items()})
        cuts = {k: decode(p[i], .4) for k, p in prob.items()}
        cuts.update({k: cuts[m] for k, m in picks.items()})
        items.append(dict(uid=r['uid'], scene=r['scene'], route=r['route'], reference=ref['reference'],
                          scores=scores, picks=picks, cuts=cuts))
    write_record(folder/'values.json', items)
    result = report(items, METHODS)
    result.update(augment={k: sum(t['picks'][k] == 'augment' for t in items) for k in ('switch', 'internal')},
                  bce=gap_difference(items, 'switch', 'internal'),
                  values=digest(folder/'values.json'), predictions=digest(folder/'predictions.json'))
    write_record(folder/'summary.json', result)
    print('SCORE', panel, style, result['augment'], [v['correct'] for v in result['methods'].values()], flush=True)
    return items


def contrast(plain, final, key):
    rows = []
    for a, b in zip(plain, final, strict=True):
        if a['uid'] != b['uid']:
            raise ValueError('Order changed')
        changed = a['cuts'][key] != b['cuts'][key]
        rows.append(dict(uid=a['uid'], scene=a['scene'], route=a['route'], changed=changed,
                         reference=a['reference'], scores=dict(plain=a['scores'][key], final=b['scores'][key])))
    delta = report(rows, ('plain', 'final'))['paired']['final_minus_plain']
    groups = Counter(r['scene'] for r in rows)
    flips = Counter(r['scene'] for r in rows if r['changed'])
    counts = np.array([[groups[k], flips[k]] for k in sorted(groups)])
    ids = np.random.default_rng(42).integers(len(groups), size=(5000, len(groups)))
    draws = counts[ids].sum(1)
    return dict(total=len(rows), changes=sum(flips.values()), rate=sum(flips.values())/len(rows),
                ci95=np.quantile(draws[:, 1]/draws[:, 0], [.025, .975]).tolist(), effect=delta)


def run(root):
    torch.set_num_threads(2)
    models = load_models(root)
    if any(models[k].threshold != .4 for k in METHODS[:2]):
        raise ValueError('Incorrect cutoff')
    for panel in SOURCES:
        for style in PROBES:
            predict(root, models, panel, style)
    for panel in SOURCES:
        judged = {style: evaluate(root, panel, style) for style in PROBES}
        result = {k: contrast(judged['plain'], judged['final'], k) for k in METHODS}
        print('FLIPS', panel, {k: v['changes'] for k, v in result.items()}, flush=True)
        write_record(root/'partial'/panel/'flips.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    run(parser.parse_args().root)
