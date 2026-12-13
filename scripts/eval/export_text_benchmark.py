"""Build a self-contained inspector for the independently scored text benchmarks."""
import argparse
import base64
import json
import math
from pathlib import Path

import numpy as np

from internnav.model.utils.context_boundaries import decode
from internnav.model.utils.instruction_spans import partition
from internnav.model.utils.previous_cut import METHODS, marginals
from scripts.eval.predict_previous_cut import extract
from scripts.eval.predict_start_outlines import digest
from scripts.eval.run_interactive import write_record
from scripts.eval.score_outline_confidence import PANELS

MODELS = {
    'large': '逻辑回归', 'local': '局部 CNN', 'frozen': 'MiniLM 输出头', 'lora': 'MiniLM LoRA',
    'full': 'MiniLM 全量', 'context': '双向 GRU', 'stack': '三组模型组合',
    'duration': '段长条件模型', 'pair': '切点配对模型',
}
TEMPLATE = Path(__file__).with_name('text_benchmark.html')
PROGRAM = TEMPLATE.with_suffix('.js')


def checked(file, sha=None):
    if sha and digest(file) != sha:
        raise ValueError(f'Input changed for {file}')
    return json.loads(file.read_bytes())


def row_values(text, values):
    n = len(values[0])
    pieces = [r['text'] for r in partition(text, list(range(1, n+1)))]
    if len(pieces) != n+1 or ''.join(pieces) != text or any(len(v) != n for v in values):
        raise ValueError('Cannot reconstruct the original instruction')
    x = np.array(values, dtype='<f4')
    if not np.all((x >= 0) & (x <= 1)):
        raise ValueError('Probabilities outside range')
    return pieces, base64.b64encode(x.tobytes()).decode('ascii')


def verify_values(ref, metrics, p, cuts, free):
    if (metrics['complete'] != int(ref == cuts) or metrics['unbounded'] != int(ref == free)
            or len(p) != metrics['gaps'] or metrics['predicted'] != len(cuts) or len(cuts) > 5):
        raise ValueError('Different boundary decisions')
    nll = -math.fsum(math.log(max(v if i in ref else 1.-v, 1.e-15)) for i, v in enumerate(p, 1))
    if abs(nll-metrics['nll']) > 1.e-9:
        raise ValueError('Loss mismatch in export')
    return [metrics['nll'], cuts, free if free != cuts else None, metrics['valid']]


def panel(root, name, include_new):
    records = checked(root/'transfer'/'inputs'/(name+'.json'), PANELS[name][0])['rows']
    folder = root/'transfer'/'scores'/'complete'/name
    sheet = checked(folder/'summary.json')
    score = {r['uid']: r for r in checked(folder/'values.json', sheet['values_sha256'])}
    stack = root/'combination'/name
    mix = checked(stack/'summary.json')
    outputs = checked(stack/'predictions.json', mix['predictions'])['outputs']
    merged = {r['uid']: r for r in checked(stack/'values.json', mix['values'])}
    predictions = {}
    methods = [k for k in MODELS if k not in METHODS or include_new]
    for model in methods:
        if model == 'stack':
            predictions[model] = outputs[model]
        elif model not in METHODS:
            info = sheet['predictions'][model]
            pred = checked(root/'transfer'/'predictions'/name/(model+'.json'), info['file'])
            if pred['ids'] != [r['uid'] for r in records] or info['threshold'] != pred['threshold']:
                raise ValueError('Mismatched model ordering')
            predictions[model] = pred
    checks = dict(source=PANELS[name][0], base=sheet['values_sha256'], combined=mix['values'])
    if include_new:
        extra = root/'previous'/name
        extra_sheet = checked(extra/'summary.json')
        annotated = {r['uid']: r for r in checked(extra/'values.json', extra_sheet['values'])}
        checks['previous'] = extra_sheet['values']
        for key in METHODS:
            spec = checked(extra/(key+'.json'), extra_sheet['predictions'][key])
            p_file = extra/(key+'.npy')
            if digest(p_file) != spec['probabilities']:
                raise ValueError('Conditional table changed')
            flat = np.load(p_file, allow_pickle=False)
            start, tables = 0, []
            for r in spec['rows']:
                n = r['n']
                end = start+n*(n+1)//2
                tables.append(marginals(extract(flat[start:end], n)))
                start = end
            predictions[key] = dict(threshold=spec['threshold'], rows=spec['rows'], probabilities=tables)
    rows = []
    for i, r in enumerate(records):
        uid = r['uid']
        if uid not in score:
            continue
        ref = score[uid]['reference']
        if merged[uid]['reference'] != ref or (include_new and annotated[uid]['reference'] != ref):
            raise ValueError('Reference mismatch')
        probs, items = [], []
        for k in methods:
            pred = predictions[k]
            p = pred['probabilities'][i]
            if k in METHODS:
                result = pred['rows'][i]
                if result['uid'] != uid:
                    raise ValueError('Incorrect prediction ID')
                cuts, free = result['cuts'], result['free']
                v = annotated[uid]['scores'][k]
            else:
                v = (merged if k == 'stack' else score)[uid]['scores'][k]
                cuts, free = decode(p, pred['threshold']), decode(p, pred['threshold'], limit=None)
            items.append(verify_values(ref, v, p, cuts, free))
            probs.append(p)
        pieces, packed = row_values(r['instruction'], probs)
        rows.append([uid, str(r['route']), pieces, ref, items, packed, int(merged[uid]['distinct'])])
    count = len(rows)
    if (len(records)-count != (4 if name == 'val_seen' else 0) or len(score) != count
            or count != sheet['main']['n']):
        raise ValueError('Changed denominator')
    return dict(rows=rows, scenes=sheet['main']['scenes'], routes=sheet['main']['routes'],
                thresholds=[predictions[m]['threshold'] for m in methods], checks=checks)


def render(root, output, include_new, standalone=False):
    data = {name: panel(root, name, include_new) for name in ('test', 'held', 'val_seen')}
    methods = {k: v for k, v in MODELS.items() if include_new or k not in METHODS}
    code = PROGRAM.read_text(encoding='utf8')
    template = TEMPLATE.read_text(encoding='utf8')
    if '</script' in code.lower() or template.count('__PROGRAM__') != 1 or template.count('__DATA__') != 1:
        raise ValueError('Unexpected markup')
    packed = json.dumps(dict(methods=methods, data=data, standalone=standalone), ensure_ascii=True, allow_nan=False, separators=(',', ':'))
    packed = packed.replace('&', r'\u0026').replace('<', r'\u003c').replace('>', r'\u003e')
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(template.replace('__PROGRAM__', code).replace('__DATA__', packed), encoding='utf8')
    meta = dict(sha256=digest(output), bytes=output.stat().st_size, template=digest(TEMPLATE), script=digest(PROGRAM),
                methods=list(methods), standalone=standalone, n={k: len(v['rows']) for k, v in data.items()},
                checks={k: v['checks'] for k, v in data.items()})
    write_record(output.with_suffix('.json'), meta)
    print('TEXT', meta['n'], len(methods), meta['bytes'], meta['sha256'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--previous', action='store_true')
    parser.add_argument('--standalone', action='store_true', help='Omit links to the navigation exhibit')
    args = parser.parse_args()
    render(args.root, args.output, args.previous, args.standalone)
