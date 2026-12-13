"""Independently rescore matched R2R task panels. Missing or unpaired instructions are errors."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from scripts.eval.capture_route_starts import sample_hash
from scripts.eval.reference_paths import ReferencePaths
from scripts.eval.route_panel import check_row, read_panel
from scripts.eval.run_interactive import fingerprint, write_record
from scripts.eval.run_route_panel import FEATURES, LIMIT
from scripts.eval.summarize_interactive import metrics, summarize

PANELS = Path(__file__).resolve().parents[2] / 'docs/dualvln/round4_panels.json'
MODES = ('bounded', 'coverage_start')
CORE = ('success', 'spl', 'ndtw', 'sdtw', 'ne_m', 'oracle_success', 'missed_stop', 'false_stop',
        'blocked', 'timeout', 'strict_1m', 'path_m', 'moves', 's2', 'elapsed_s')


def load(path):
    return json.loads(path.read_bytes())


def panel_file(directory, name):
    path = directory / (name+'.json')
    if fingerprint(path) != load(PANELS)[name]['file_sha256']:
        raise ValueError(f'Unregistered sample file {name}')
    return path


def check_conditions(settings, params, raw, panel, run_id):
    if settings['policies'] != list(MODES) or set(params) != set(MODES):
        raise ValueError('Wrong policies')
    if settings['panel'] != panel or settings['seed'] != 42:
        raise ValueError('Panel/seed does not match')
    ref = None
    for mode in MODES:
        p = params[mode]
        required = dict(seed=42, dataset='r2r', budget=LIMIT, keep_near=False, manifest=raw,
                        panel=panel, run=run_id, down_limit=3, protocol=1)
        if set(p) != set(required) | {'switches', 'model'} or any(p[k] != v for k, v in required.items()):
            raise ValueError('Wrong experimental settings')
        if not p['model'] or (ref is not None and p['model'] != ref):
            raise ValueError('Wrong model')
        ref = p['model']
        active = {k: v for k, v in p['switches'].items() if v is not None}
        if active != dict(FEATURES, VISUAL_HISTORY_MODE=mode):
            raise ValueError(f'Unexpected treatment for {mode}')


def load_run(directory, manifest, episodes, through=3):
    spec, tasks = read_panel(manifest, episodes)
    settings, params = load(directory/'identity.json'), load(directory/'policies.json')
    check_conditions(settings, params, spec['raw'], fingerprint(manifest), fingerprint(directory/'identity.json'))
    arms = {m: {} for m in MODES}
    all_ids = {task.uid for p, rank, task in tasks}
    required = {task.uid for p, rank, task in tasks if p <= through}
    hashes = {}
    for mode in MODES:
        source = directory/mode
        files = {p.parent.name+'/'+p.stem: p for p in source.glob('*/*.json')}
        if (set(files)-all_ids) or (required-files.keys()):
            raise ValueError(f'{mode}: missing {len(required-files.keys())}, extra {len(files.keys()-all_ids)}')
        checksum = hashlib.sha256()
        for p, rank, task in tasks:
            if p > through:
                continue
            data = files[task.uid].read_bytes()
            r = json.loads(data)
            check_row(r, task, p, rank, mode, params[mode])
            arms[mode][task.uid] = r
            checksum.update((task.uid+' '+hashlib.sha256(data).hexdigest()+'\n').encode())
        hashes[mode] = checksum.hexdigest()
    return arms, settings['runtime'], hashes


def slice_arms(arms, selected):
    ids = sorted(selected)
    if not ids or len(set(ids)) != len(ids) or any(not set(ids) <= a.keys() for a in arms.values()):
        raise ValueError('Missing members of a paired sample')
    return {m: {k: arm[k] for k in ids} for m, arm in arms.items()}


class CachedReference:
    """A complete trajectory is immutable once checked. Cache by episode and policy for overlapping strata."""
    def __init__(self, ref):
        self.ref = ref
        self.meta = ref.meta
        self.scores = {}

    def score(self, record):
        key = record['uid'], record['arm']
        if key not in self.scores:
            self.scores[key] = self.ref.score(record)
        return self.scores[key]


def robustness(report, rows, multiplicity):
    modes = list(report['arms'])
    baseline, trial = modes
    groups = defaultdict(list)
    for r in rows:
        groups[r['scene'], r['route']].append(r)
    if not groups or any(len(v) != multiplicity or len({r['part'] for r in v}) != multiplicity
                         for v in groups.values()):
        raise ValueError('Cannot average a partial instruction triplet')
    result = {}
    for name in modes:
        scene_rates = report['arms'][name]['by_scene']
        hits = Counter()
        by_scene = defaultdict(list)
        for (scene, _), members in groups.items():
            successes = sum(int(r['scores'][name]['success']) for r in members)
            hits[successes] += 1
            by_scene[scene].append(successes/multiplicity)
        if any(not math.isclose(np.mean(vals), scene_rates[s]['success'], abs_tol=1e-12)
               for s, vals in by_scene.items()):
            raise ValueError('Scene estimates do not agree with route-level estimates')
        result[name] = dict(successes_per_route={str(i): hits[i] for i in range(multiplicity+1)},
                            all_correct=hits[multiplicity]/len(groups), any_correct=1.-hits[0]/len(groups),
                            inconsistent=1.-(hits[multiplicity]+hits[0])/len(groups))
    leave = {}
    scenes = sorted(report['scene_sizes'])
    if len(scenes) > 1:
        for omitted in scenes:
            leave[omitted] = {k: float(np.mean([
                report['arms'][trial]['by_scene'][s][k]-report['arms'][baseline]['by_scene'][s][k]
                for s in scenes if s != omitted])) for k in ('success', 'spl', 'ndtw', 'ne_m')}
    return dict(routes=len(groups), phrasings=multiplicity, leave_one_scene_out=leave, agreement=result)


def split_report(arms, rows, refs, count):
    selected = [r['uid'] for r in rows]
    report = summarize(slice_arms(arms, selected), references=refs)
    extra = robustness(report, rows, count)
    if sample_hash(selected) != report['uid_sha256']:
        raise ValueError('Unexpected scoring denominator')
    return {**report, **extra}


def row_scores(arms, ref):
    rows = []
    for uid, r in sorted(arms[MODES[0]].items()):
        task = r['task']
        scores = {}
        for mode, logs in arms.items():
            data = logs[uid]
            values = {**metrics(data), **ref.score(data)}
            scores[mode] = {k: values[k] for k in CORE}
            scores[mode]['status'] = data['stats']['status']
        rows.append(dict(uid=uid, scene=task['scene'], route=task['route'], part=r['part'],
                         start_m=r['distances'][0], scores=scores))
    return rows


def evaluate(root, archive, cohort, through):
    if through not in (1, 2, 3):
        raise ValueError('Invalid number of phrasings')
    folder = root / 'protocol/panels'
    raw = archive / 'raw/val_unseen.json.gz'
    ref = CachedReference(ReferencePaths(raw, archive/'reference/val_unseen'))
    names = ['held', 'extension'] if cohort == 'all' else [cohort]
    arms = {mode: {} for mode in MODES}
    hashes, runtime, run_ids = {}, None, {}
    for name in names:
        run = root / 'nav' / name
        part, version, hashes[name] = load_run(run, panel_file(folder, name), raw, through=through)
        run_ids[name] = fingerprint(run/'identity.json')
        if runtime is not None and runtime != version:
            raise ValueError('Cannot combine different runtime versions')
        runtime = version
        for mode in MODES:
            if set(arms[mode]) & part[mode].keys():
                raise ValueError('Overlapping cohorts')
            arms[mode].update(part[mode])
    rows = row_scores(arms, ref)
    reports = {'main': split_report(arms, rows, ref, through)}
    target = load(panel_file(folder, cohort))
    if through in (1, 3):
        key = 'first_sha256' if through == 1 else 'uid_sha256'
        if reports['main']['uid_sha256'] != target[key]:
            raise ValueError('Inconsistent evaluation sample')
    if cohort != 'pilot':
        reports['long'] = split_report(arms, [r for r in rows if r['start_m'] >= 10], ref, through)
    if cohort == 'held':
        exclusive = set(load(panel_file(folder, 'exclusive'))['uids'])
        reports['exclusive'] = split_report(arms, [r for r in rows if r['uid'] in exclusive], ref, through)
    for p in range(1, through+1):
        reports['part'+str(p)] = split_report(arms, [r for r in rows if r['part'] == p], ref, 1)
    output = root / 'scores' / (cohort+'_'+str(through))
    for label, report in reports.items():
        # A merged report has more than one runtime manifest. Do not attribute it to its first record.
        for arm in report['arms'].values():
            cfg = arm['config'] = dict(arm['config'])
            cfg['model'] = Path(cfg['model']).name
            if len(names) > 1:
                del cfg['run'], cfg['panel']
        counts = [a['successes'] for a in report['arms'].values()]
        diff = report['paired'][MODES[1]]
        print(label, report['episodes'], counts, 'SR', round(diff['difference']['success'], 5),
              [round(x, 4) for x in diff['ci95']['success']])
    write_record(output/'values.json', rows)
    summary = dict(sample=cohort, through=through, reports=reports, component_sha256=hashes,
                   run_ids=run_ids, values_sha256=fingerprint(output/'values.json'))
    write_record(output/'summary.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--cohort', choices=['pilot', 'held', 'extension', 'all'], required=True)
    parser.add_argument('--through', type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    evaluate(args.root, args.archive, args.cohort, args.through)
