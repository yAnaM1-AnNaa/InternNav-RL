"""Decompose the original history contrast with a third, independently executed coverage arm."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.eval.analyze_visual_history import inspect
from scripts.eval.history_audit import inspect_history
from scripts.eval.reference_paths import ReferencePaths
from scripts.eval.route_panel import check_row, read_panel
from scripts.eval.run_interactive import fingerprint, write_record
from scripts.eval.score_route_panel import CachedReference, load, load_run, panel_file, row_scores, split_report

BASE, COVER, START = 'bounded', 'coverage', 'coverage_start'
PAIRS = ((BASE, COVER), (COVER, START), (BASE, START))


def extra_records(primary, extra, manifest, raw, through):
    """Require an exact match to the original environment except for coverage_start -> coverage."""
    identity = load(primary/'identity.json')
    if identity['capture'] != 12 or load(extra/'identity.json') != dict(identity, policies=[COVER]):
        raise ValueError('Changed simulator, model, code, panel, versions or capture schedule')
    source = load(primary/'policies.json')[START]
    policy = dict(source, run=fingerprint(extra/'identity.json'),
                  switches=dict(source['switches'], VISUAL_HISTORY_MODE=COVER))
    if load(extra/'policies.json') != {COVER: policy}:
        raise ValueError('Ablation changed additional controller settings')
    _, tasks = read_panel(manifest, raw)
    folder = extra/COVER
    files = {p.parent.name+'/'+p.stem: p for p in folder.glob('*/*.json')}
    if set(files) - {t.uid for _, _, t in tasks}:
        raise ValueError('Unexpected extra trial')
    digest, output = hashlib.sha256(), {}
    for part, rank, task in tasks:
        if part > through:
            continue
        if task.uid not in files:
            raise ValueError('Missing coverage trial '+task.uid)
        data = files[task.uid].read_bytes()
        row = json.loads(data)
        check_row(row, task, part, rank, COVER, policy)
        digest.update((task.uid+' '+hashlib.sha256(data).hexdigest()+'\n').encode())
        # The third arm ran in a separate process. Do not compare timing.
        output[task.uid] = dict(row, timing_available=False)
    return output, digest.hexdigest()


def diagnose(a, b, paths=None):
    """Audit divergence only while actions and the resulting observations are still common."""
    if (a['arm'] != COVER or b['arm'] != START or a['uid'] != b['uid'] or a['task'] != b['task']
            or a['seed'] != b['seed'] or not a['events'] or not b['events']):
        raise ValueError('Ablation trial mismatch')
    q1, q2 = inspect(a), inspect(b)
    states = {x['index']: x for x in inspect_history(b, 5, bounded=False)}
    eligible = {i for i, s in states.items() if s['anchor'] is None and i > 5}
    if any(0 not in states[i]['frames'] for i in eligible):
        raise ValueError('No retrieved start where it was required')
    first = dict(frames=None, text=None, action=None)
    shared = observed = missing = photos = different_photos = 0
    for i, (left, right) in enumerate(zip(a['events'], b['events'])):
        if not np.allclose(left['pose'], right['pose'], atol=1.e-5, rtol=0):
            raise ValueError('Pose mismatch before divergence')
        if paths and i % 12 == 0:
            if left.get('rgb') != right.get('rgb') or left.get('rgb') != f'{i:04d}.jpg':
                raise ValueError('Missing scheduled image')
            photos += 1
            different_photos += int(fingerprint(paths[0]/left['rgb']) != fingerprint(paths[1]/right['rgb']))
        x, y = q1.get(i), q2.get(i)
        if x is not None and y is not None:
            shared += 1
            if i in eligible:
                observed += 1
                missing += int((0, 0) not in x['keys'])
        if x is not None or y is not None:
            for name, k in [('frames', 'keys'), ('text', 'text')]:
                if first[name] is None and (x is None or y is None or x[k] != y[k]):
                    first[name] = i
        if left['action'] != right['action']:
            first['action'] = i
            break
    if first['action'] is None and (len(a['events']) != len(b['events'])
                                     or a['stats']['success'] != b['stats']['success']):
        raise ValueError('Same actions but different termination')
    f = first['frames']
    response = min((val for val in (first['action'], first['text']) if val is not None), default=None)
    unexplained = ((f is not None and f not in eligible) or (response is not None and (f is None or response < f)))
    return dict(first=first, shared_queries=shared, common_eligible=observed, start_absent=missing, photos=photos,
                different_photos=different_photos, unexplained=unexplained,
                gained=int(not a['stats']['success'] and b['stats']['success']),
                lost=int(a['stats']['success'] and not b['stats']['success']))


def summarize_diagnostics(rows):
    counts = Counter()
    anomalies = []
    for row in rows:
        x = row['retrieval']
        counts.update({k: x[k] for k in ('shared_queries', 'common_eligible', 'start_absent', 'photos',
                                          'different_photos', 'unexplained', 'gained', 'lost')})
        counts['eligible'] += int(x['common_eligible'] > 0)
        for name, index in x['first'].items():
            counts['different_'+name] += int(index is not None)
        counts['never_missing_start_but_changed_frames'] += int(
            bool(x['first']['frames'] is not None and x['start_absent'] == 0))
        if x['unexplained'] or x['different_photos']:
            anomalies.append(row['uid'])
    return dict(episodes=len(rows), counts=dict(counts), anomalies=anomalies)


def evaluate(root, archive, panel, through):
    primary, extra = root/'nav'/panel, root/'nav'/('ablation_'+panel)
    raw = archive/'raw/val_unseen.json.gz'
    spec = panel_file(root/'protocol/panels', panel)
    arms, _, checksums = load_run(primary, spec, raw, through=through)
    arms[COVER], checksums[COVER] = extra_records(primary, extra, spec, raw, through)
    if set(arms[START]) != set(arms[COVER]):
        raise ValueError('Unpaired coverage')
    refs = CachedReference(ReferencePaths(raw, archive/'reference/val_unseen'))
    rows = row_scores(arms, refs)
    for item in rows:
        key = item['uid']
        item['retrieval'] = diagnose(arms[COVER][key], arms[START][key], (extra/COVER/key, primary/START/key))
    results = {}
    for cohort, part in [('all', rows), ('long', [r for r in rows if r['start_m'] >= 10.])]:
        if not part:
            continue
        comparison = dict(retrieval=summarize_diagnostics(part), reports={})
        changes = []
        for src, dest in PAIRS:
            data = split_report({k: arms[k] for k in (src, dest)}, part, refs, through)
            contrast = data['paired'][dest]['difference']
            if COVER in (src, dest) and 'elapsed_s' in contrast:
                raise ValueError('Cross-process timing is not comparable')
            changes.append(contrast['success'])
            comparison['reports'][dest+'_minus_'+src] = data
        if abs(changes[0]+changes[1]-changes[2]) > 1.e-12:
            raise ValueError('Inconsistent success contrast')
        results[cohort] = comparison
        print('RETRIEVAL', cohort, len(part), changes, comparison['retrieval']['counts'])
    folder = root/'scores'/f'ablation_{panel}_{through}'
    write_record(folder/'values.json', rows)
    write_record(folder/'summary.json', dict(panel=panel, through=through, samples=results, runs=checksums,
                                             values_sha256=fingerprint(folder/'values.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ('root', 'archive'):
        parser.add_argument('--'+opt, type=Path, required=True)
    parser.add_argument('--through', type=int, choices=(1, 2, 3), required=True)
    parser.add_argument('--panel', choices=('pilot', 'held', 'extension'), required=True)
    args = parser.parse_args()
    evaluate(args.root, args.archive, args.panel, args.through)
