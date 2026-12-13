"""Test competing retrieval policies on both paths under identical requests and RGB observations."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.eval.analyze_visual_history import paired_metric, query_means
from scripts.eval.fixed_path_history import LIVE, REFERENCE, SPAN, scores, spread
from scripts.eval.render_memory_tape import selections, source_meta, unpack
from scripts.eval.run_interactive import fingerprint, write_record
from scripts.eval.score_route_panel import MODES, load_run, panel_file

RENDERED = (REFERENCE, LIVE, 'coverage', 'coverage_guard', 'coverage_age')
METRICS = ('images', 'coverage', 'upright', 'age32_matched', 'age32_upright', 'age64_matched',
           'age64_upright', 'age64_rgb', 'age64_available')
COMPARISONS = [(LIVE, m) for m in ('coverage_guard', 'coverage_age', 'coverage', SPAN, REFERENCE)]
COMPARISONS.extend((base, m) for base in (REFERENCE, SPAN) for m in ('coverage_guard', 'coverage_age'))


def thumb_error(pixels, normal, captures, ids, age=64):
    """Mean nearest channel MAE for eligible upright source and retrieval. No retrieved frame costs 1."""
    end = len(normal)-age+1
    if end < 1:
        raise ValueError('Request is too early for this age')
    features = [k for k in ids if captures[k][0] < end and not captures[k][1]]
    if not features:
        return 1., 0.
    diff = np.abs(pixels[normal[:end], None]-pixels[None, features])
    return float(diff.mean(axis=-1).min(axis=1).mean()), 1.


def assess(row, data):
    poses = np.asarray([e['pose'] for e in row['events']], dtype=float)
    thumbs = unpack(data).reshape(-1, 144).astype(float)/255.
    groups = {g: {m: [] for m in (*RENDERED, SPAN)} for g in ('all', 'tilted', 'other')}
    for i, choices, captures, normal, anchor in selections(row, data, RENDERED):
        choices[SPAN] = spread(normal, anchor)
        if any(m != REFERENCE and len(ids) != len(choices[SPAN]) for m, ids in choices.items()):
            raise ValueError('Inconsistent retrieved frame count')
        group = 'tilted' if anchor is not None and captures[anchor][1] else 'other'
        for m, ids in choices.items():
            entry = scores(poses[:i], ids, captures)
            if i >= 64:
                error, available = thumb_error(thumbs, normal, captures, ids)
                entry['metrics'].update(age64_rgb=error, age64_available=available)
            groups['all'][m].append(entry)
            groups[group][m].append(entry)
    retrieval = {g: {m: query_means(items) for m, items in methods.items()} for g, methods in groups.items()}
    return dict(uid=row['uid'], scene=row['task']['scene'], route=row['task']['route'], part=row['part'],
                mode=row['arm'], retrieval=retrieval)


def summarize(rows):
    if (not rows or len({r['uid'] for r in rows}) != len(rows) or
            len({r['mode'] for r in rows}) != 1):
        raise ValueError('Need one source arm and distinct instructions')
    stats = {}
    for kind in ('all', 'tilted', 'other'):
        stats[kind] = {}
        for a, b in COMPARISONS:
            metrics = METRICS if kind == 'all' else ('age64_matched', 'age64_upright', 'age64_rgb')
            values = {k: paired_metric(rows, kind, k, modes=(a, b)) for k in metrics}
            for v in values.values():
                if v is not None and v['requests'][a] != v['requests'][b]:
                    raise ValueError('Unpaired requests')
            stats[kind][b+'-minus-'+a] = values
    return dict(episodes=len(rows), stats=stats)


def evaluate(root, archive, panel, through):
    original = root/'nav'/panel
    arms, _, hashes = load_run(original, panel_file(root/'protocol/panels', panel),
                               archive/'raw/val_unseen.json.gz', through=through)
    source = root/'scores'/f'render_{panel}_{through}'
    summary = json.loads((source/'summary.json').read_bytes())
    values = source/'values.json'
    if (summary['panel'] != panel or summary['through'] != through or
            summary['sha256'] != hashes or summary['values'] != fingerprint(values)):
        raise ValueError('Changed replay sources')
    items = json.loads(values.read_bytes())
    manifest = {(x['mode'], x['uid']): x for x in items}
    if len(manifest) != len(items) or set(manifest) != {(m, uid) for m in MODES for uid in arms[m]}:
        raise ValueError('Missing or repeated tape')
    out = root/'scores'/f'memory_tape_{panel}_{through}'
    result = dict(through=through, panel=panel, render=fingerprint(source/'summary.json'),
                  sha256=hashes, reports={})
    for m in MODES:
        rows = []
        for uid, row in sorted(arms[m].items()):
            f = root/'memory_tape'/panel/m/(uid+'.json')
            blob = json.loads(f.read_bytes())
            if (fingerprint(f) != manifest[m, uid]['sha256'] or
                    blob['identity'] != source_meta(row, original/m)[0]):
                raise ValueError('Altered inputs')
            item = assess(row, blob['data'])
            if item['retrieval']['all'][m]['support']['images'] != manifest[m, uid]['requests']:
                raise ValueError('Request count changed')
            rows.append(item)
            if len(rows) % 100 == 0:
                print('SCORED', m, len(rows), len(arms[m]), flush=True)
        dest = out/(m+'.json')
        write_record(dest, rows)
        result['reports'][m] = dict(all=summarize(rows), values=fingerprint(dest))
        if through == 3:
            result['reports'][m]['third'] = summarize([r for r in rows if r['part'] == 3])
        print('DONE', panel, through, m, len(rows))
    write_record(out/'summary.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--panel', choices=['pilot', 'held'], required=True)
    parser.add_argument('--through', choices=(1, 2, 3), type=int, required=True)
    args = parser.parse_args()
    evaluate(args.root, args.archive, args.panel, args.through)
