"""Validate new memory retrieval against the original, without mixing timing or denominators."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.eval.analyze_visual_history import compare, inspect, summarize
from scripts.eval.reference_paths import ReferencePaths
from scripts.eval.route_panel import check_row, read_panel
from scripts.eval.run_interactive import fingerprint, write_record
from scripts.eval.score_route_panel import CachedReference, load, load_run, panel_file, row_scores, split_report

START = 'coverage_start'
NEW = ('coverage_guard', 'coverage_age')
PILOT = (START, *NEW)
SOURCE = '0a57ba7830134ae07c4c6888f39e0ba8734acdd3c666ac5918b010eb6e27dba3'
SUPPLEMENT = '1654f35ce23d40cc00ebf526e318856f9dac232d66724b56ad7259cad20f4fde'


def extra_checks(primary, extra, modes):
    identity = load(primary/'identity.json')
    if identity['runtime']['source'] != SOURCE or identity['capture'] != 12:
        raise ValueError('Incorrect primary runtime')
    expected = dict(identity, policies=list(modes), runtime=dict(identity['runtime'], source=SUPPLEMENT))
    if load(extra/'identity.json') != expected:
        raise ValueError('Unregistered changes to code, assets, model, simulator or panel')
    source = load(primary/'policies.json')[START]
    needed = {m: dict(source, switches=dict(source['switches'], VISUAL_HISTORY_MODE=m),
                      run=fingerprint(extra/'identity.json')) for m in modes}
    if load(extra/'policies.json') != needed:
        raise ValueError('Unexpected change to the navigator')
    return needed


def read_arm(directory, mode, policy, tasks, through):
    files = {p.parent.name+'/'+p.stem: p for p in (directory/mode).glob('*/*.json')}
    if set(files)-{e.uid for _, _, e in tasks}:
        raise ValueError('Unexpected route')
    records, h = {}, hashlib.sha256()
    for part, rank, task in tasks:
        if part > through:
            continue
        raw = files[task.uid].read_bytes()
        record = json.loads(raw)
        check_row(record, task, part, rank, mode, policy)
        records[task.uid] = dict(record, timing_available=False)
        h.update((task.uid+' '+hashlib.sha256(raw).hexdigest()+'\n').encode())
    return records, h.hexdigest()


def identical(a, b, primary, extra):
    if (a['uid'] != b['uid'] or a['stats'] != b['stats'] or a['task'] != b['task'] or
            not np.array_equal(a['positions'], b['positions']) or not np.array_equal(a['distances'], b['distances'])
            or inspect(a) != inspect(b)):
        raise ValueError('Coverage control failed to reproduce the original decisions')
    count = 0
    for i, (x, y) in enumerate(zip(a['events'], b['events'], strict=True)):
        if x['action'] != y['action'] or x['pose'] != y['pose']:
            raise ValueError('Different pilot action or pose')
        if i % 12 == 0:
            files = [path/START/a['uid']/f'{i:04d}.jpg' for path in (primary, extra)]
            if fingerprint(files[0]) != fingerprint(files[1]):
                raise ValueError('Different pilot camera observation')
            count += 1
    return count


def evaluate(root, archive, panel, mode, through):
    primary = root/'nav'/panel
    pilot = panel == 'pilot'
    extra = root/'nav'/('guard_pilot' if pilot else mode+'_'+panel)
    raw = archive/'raw/val_unseen.json.gz'
    manifest = panel_file(root/'protocol/panels', panel)
    arms, _, hashes = load_run(primary, manifest, raw, through)
    expected = PILOT if pilot else (mode,)
    conf = extra_checks(primary, extra, expected)
    _, tasks = read_panel(manifest, raw)
    repeat = None
    if pilot:
        old, stamp = read_arm(extra, START, conf[START], tasks, through)
        frames = sum(identical(arms[START][uid], r, primary, extra) for uid, r in old.items())
        repeat = dict(episodes=len(old), images=frames, validated=True, sha256=stamp)
    else:
        pilot_file = root/'scores'/f'{mode}_pilot_3'/'summary.json'
        if not load(pilot_file)['repeat']['validated']:
            raise ValueError('Missing control replication')
    arms[mode], hashes[mode] = read_arm(extra, mode, conf[mode], tasks, through)
    if set(arms[mode]) != set(arms[START]):
        raise ValueError('Unpaired task IDs')
    refs = CachedReference(ReferencePaths(raw, archive/'reference/val_unseen'))
    rows = row_scores(arms, refs)
    report = dict(panel=panel, mode=mode, through=through, repeat=repeat, runs=hashes, reports={})
    history = [compare({k: arms[k][r['uid']] for k in (START, mode)}, {START: primary, mode: extra},
                       stride=12, modes=(START, mode)) for r in rows]
    report['history'] = summarize(history, modes=(START, mode))
    if report['history']['anomalies']:
        raise ValueError('Changed observations or actions before a retrieval difference')
    groups = {'main': rows, 'long': [r for r in rows if r['start_m'] >= 10.]}
    if panel == 'held':
        strict = set(load(panel_file(root/'protocol/panels', 'exclusive'))['uids'])
        groups['exclusive'] = [r for r in rows if r['uid'] in strict]
    for name, group in groups.items():
        if not group:
            continue
        estimates = {}
        for key in (START, 'bounded'):
            comparisons = {k: arms[k] for k in (key, mode)}
            scores = split_report(comparisons, group, refs, through)
            if 'elapsed_s' in scores['paired'][mode]['difference']:
                raise ValueError('No timing comparison across processes')
            estimates[key] = scores
        report['reports'][name] = estimates
        effect = estimates[START]['paired'][mode]
        print('SCORED', mode, name, len(group), effect['difference']['success'], effect['ci95']['success'])
    out = root/'scores'/f'{mode}_{panel}_{through}'
    write_record(out/'values.json', rows)
    write_record(out/'history.json', history)
    report.update(values=fingerprint(out/'values.json'), retrieval=fingerprint(out/'history.json'))
    write_record(out/'summary.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'archive'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--panel', choices=('pilot', 'held'), required=True)
    parser.add_argument('--mode', choices=NEW, required=True)
    parser.add_argument('--through', type=int, choices=(1, 2, 3), required=True)
    evaluate(**vars(parser.parse_args()))
