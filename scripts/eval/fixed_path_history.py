"""Compare history selection on the exact poses, query instants and pins of a recorded path."""
import argparse
from collections import Counter, defaultdict
import os
from pathlib import Path
import re

import numpy as np

from internnav.model.utils.visual_history import VisualHistory
from scripts.eval.analyze_visual_history import age_recall, coverage, paired_metric, query_means
from scripts.eval.history_audit import inspect_history
from scripts.eval.run_interactive import fingerprint, write_record
from scripts.eval.score_route_panel import MODES, load_run, panel_file

LIVE = 'coverage_start'
REFERENCE = 'bounded'
REPLAY = 'replay'
SPAN = 'span'
SAMPLERS = (REPLAY, SPAN, LIVE)
NAMES = ('coverage', 'upright', 'age32_matched', 'age32_upright', 'age64_matched', 'age64_upright')


def spread(normal, anchor):
    """Keep a fixed anchor, then evenly sample *all* remaining normal frames, including before it."""
    other = [k for k in normal if k != anchor]
    keep = [] if anchor is None else [anchor]
    n = min(len(other), 5-len(keep))
    return sorted(keep+[other[i] for i in np.linspace(0, len(other)-1, n, dtype=np.intp)])


def scores(poses, keys, captures):
    if len(keys) > 5 or keys != sorted(set(keys)):
        raise ValueError('Invalid history')
    past = [captures[k][0] for k in keys]
    if any(i < 0 or i >= len(poses) for i in past):
        raise ValueError('History uses current or future observation')
    normal = [captures[k][0] for k in keys if not captures[k][1]]
    out = dict(images=len(keys), full=float(len(keys) == 5), tilted=float(len(normal) != len(past)))
    if len(poses):
        out.update(coverage=float(coverage(poses, past).mean()), upright=float(coverage(poses, normal).mean()))
    for age in (32, 64):
        if len(poses) >= age:
            out.update({k: v for k, v in age_recall(poses, past, normal, age).items()
                        if k in NAMES or k.endswith('_selected')})
    return dict(metrics=out)


def play(record):
    """Rows contain the selected IDs, not images. Never feed placeholders to a visual retrieval mode."""
    if os.environ.get('INTERNVL_VISUAL_HISTORY_MODE', REFERENCE) != REFERENCE:
        raise ValueError('Replay must use bounded sampling')
    sampler = VisualHistory()
    base = record['arm'] == REFERENCE
    if not base and record['arm'] != LIVE:
        raise ValueError('Unsupported policy')
    checks = {q['index']: q for q in inspect_history(record, 5, bounded=base)}
    if not checks:
        raise ValueError('No decision request')
    poses = np.asarray([e['pose'] for e in record['events']], dtype=float)
    if not np.isfinite(poses).all() or poses.shape != (len(record['events']), 3):
        raise ValueError('Missing pose')
    captures, normal, counts = {}, [], Counter()
    rows = defaultdict(lambda: defaultdict(list))
    for i, event in enumerate(record['events']):
        if i != event['index']:
            raise ValueError('Out-of-order decisions')
        frame = sampler.capture(None)
        captures[frame.frame_id] = (i, False)
        if i in checks:
            check = checks[i]
            query = event['info']['queries'][0]
            if query['instruction'] != record['task']['instruction']:
                raise ValueError('Not a direct run')
            anchor = sampler.anchor.frame_id if sampler.anchor is not None else None
            if check['current'] != frame.frame_id or anchor != check['anchor']:
                raise ValueError('Replayed frame ID or anchor does not match the log')
            actual = check['frames']
            replay = [f.frame_id for f in sampler.select(frame, 5)]
            counts['requests'] += 1
            if base:
                if replay != actual:
                    raise ValueError(f'Bounded replay changed selected frames at {record["uid"]}/{i}')
                rows['all'][REFERENCE].append(scores(poses[:i], actual, captures))
            else:
                choices = {REPLAY: replay, SPAN: spread(normal, anchor), LIVE: actual}
                if any((anchor is not None and anchor not in ids)
                       or any(k != anchor and captures[k][1] for k in ids) for ids in choices.values()):
                    raise ValueError('Unexpected use of tilted images or missing anchor')
                if len(choices[SPAN]) != len(actual):
                    raise ValueError('Span control has a different available budget')
                groups = ['all', 'tilted' if anchor is not None and captures[anchor][1] else 'other']
                if all(len(ids) == 5 for ids in choices.values()):
                    groups.append('full')
                counts['changed'] += int(replay != actual)
                counts['fewer'] += int(len(replay) < len(actual))
                for method, ids in choices.items():
                    values = scores(poses[:i], ids, captures)
                    for group in groups:
                        rows[group][method].append(values)
            for level, text in enumerate([query['reply'], *query.get('down_replies', [])]):
                if level:
                    frame = sampler.capture(None, look_down=True)
                    captures[frame.frame_id] = (i, True)
                if re.fullmatch(r'\d+\s+\d+', text):
                    sampler.set_anchor(frame)
        normal.append(checks[i]['current'] if i in checks else frame.frame_id)
    return counts, {g: {m: query_means(q) for m, q in by_mode.items()} for g, by_mode in rows.items()}


def compare(base, live):
    if (base['uid'], base['seed'], base['part'], base['task']) != (
            live['uid'], live['seed'], live['part'], live['task']):
        raise ValueError('Unmatched runs')
    if base['arm'] != REFERENCE or live['arm'] != LIVE:
        raise ValueError('Wrong order')
    actual, baseline = play(base)
    counts, values = play(live)
    values['all'].update(baseline['all'])
    for kind in ('full', 'tilted', 'other'):
        values.setdefault(kind, {m: query_means([]) for m in SAMPLERS})
    counts['verified'] = actual['requests']
    return dict(uid=live['uid'], scene=live['task']['scene'], route=live['task']['route'],
                part=live['part'], counts=dict(counts), retrieval=values)


def decomposition(rows, name):
    """On identical episode support, split the observed difference into two paired contrasts."""
    rows = [r for r in rows if all(name in r['retrieval']['all'][m]['means']
                                  for m in (REFERENCE, REPLAY, LIVE))]
    if not rows:
        return None
    def delta(a, b):
        return paired_metric(rows, 'all', name, modes=(a, b))
    result = dict(observed=delta(REFERENCE, LIVE), selection=delta(REPLAY, LIVE), path=delta(REFERENCE, REPLAY))
    if abs(result['observed']['difference'] - result['selection']['difference']
           - result['path']['difference']) > 1.e-12:
        raise ValueError('Inconsistent paired support')
    return result


def summarize(rows):
    if not rows or len({r['uid'] for r in rows}) != len(rows):
        raise ValueError('Expected nonempty unique episodes')
    counts = Counter()
    for row in rows:
        counts.update(row['counts'])
    fixed = {}
    for kind in ('all', 'full', 'tilted', 'other'):
        fixed[kind] = {m: {k: paired_metric(rows, kind, k, modes=(m, LIVE))
                           for k in (*NAMES, 'images', 'age32_selected', 'age64_selected')}
                       for m in (REPLAY, SPAN)}
    return dict(episodes=len(rows), counts=dict(counts), fixed=fixed,
                decomposition={k: decomposition(rows, k) for k in NAMES})


def evaluate(root, archive, panel, through):
    arms, _, hashes = load_run(root/'nav'/panel, panel_file(root/'protocol/panels', panel),
                               archive/'raw/val_unseen.json.gz', through=through)
    rows = [compare(*(arms[mode][uid] for mode in MODES)) for uid in sorted(arms[REFERENCE])]
    result = dict(all=summarize(rows), panel=panel, through=through, sha256=hashes)
    if through == 3:
        result['third'] = summarize([r for r in rows if r['part'] == 3])
    out = root/'scores'/f'fixed_history_{panel}_{through}'
    write_record(out/'values.json', rows)
    result.update(values_sha256=fingerprint(out/'values.json'))
    write_record(out/'summary.json', result)
    print(panel, through, len(rows), result['all']['counts'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--panel', choices=['pilot', 'held', 'extension'], required=True)
    parser.add_argument('--through', choices=(1, 2, 3), type=int, default=3)
    args = parser.parse_args()
    evaluate(args.root, args.archive, args.panel, args.through)
