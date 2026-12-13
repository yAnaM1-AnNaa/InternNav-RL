"""Score complete native R2R stripes against the frozen custom simulator on the same tasks."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from scripts.eval.capture_route_starts import sample_hash
from scripts.eval.history_audit import inspect_history
from scripts.eval.paired_conditions import matched_estimates
from scripts.eval.reference_paths import ReferencePaths
from scripts.eval.route_panel import check_row, read_panel
from scripts.eval.run_interactive import fingerprint, write_record
from scripts.eval.run_lab_panel import MODES, NATIVE, PIN, verify_measures
from scripts.eval.run_route_panel import FEATURES
from scripts.eval.score_route_panel import CORE, load, load_run, panel_file
from scripts.eval.summarize_interactive import metrics

# The two runners were deliberately frozen at different commits. The shared weights, maps,
# Torch and transformers must agree. The native identity does not record the GPU label.
CUSTOM_SOURCE = '0a57ba7830134ae07c4c6888f39e0ba8734acdd3c666ac5918b010eb6e27dba3'
NATIVE_SOURCE = '7661fd7839ca673663e63c45edcd4ab2c461aaacdb6562d08e603815330165b6'
NATIVE_CODE = {
    'run_lab_panel.py': '99683f5de36d0dc53e81e84adf5289bc2e94da1c4313a5e3f99da6475e54ea89',
    'history_audit.py': 'd8a26381f20521a48c4efd51ad8cf0cb2e44559ea4048385eae7db9a0c147bf2',
    'habitat_lab_bridge.py': 'd898cdd6872cc81a83490a3d57d17684a2f87f6276698a6aa243207b789e8237',
}
FIELDS = CORE + ('decisions', 'by120', 'after120', 'beyond120', 'dit', 'blocked_moves', 'invalid_plan')


def check_identity(info, params, mode, primary, baseline, digest):
    if primary['source'] != CUSTOM_SOURCE:
        raise ValueError('Unregistered custom runner')
    expected = dict(primary, source=NATIVE_SOURCE, native_code=NATIVE_CODE,
                    versions={k: primary['versions'][k] for k in ('torch', 'transformers')})
    if info != dict(runtime=expected, native=NATIVE, pin=PIN, mode=mode, settings=MODES[mode],
                    manifest=baseline['manifest'], panel=baseline['panel'], seed=42):
        raise ValueError('Different native environment, policy, data or weights')
    common = dict(protocol=2, dataset='r2r', model=baseline['model'], seed=42, run=digest, keep_near=False,
                  manifest=baseline['manifest'], panel=baseline['panel'], down_limit=3, **MODES[mode])
    active = {k: v for k, v in params['switches'].items() if v is not None}
    if (common != {k: v for k, v in params.items() if k != 'switches'} or
            active != dict(FEATURES, VISUAL_HISTORY_MODE='bounded')):
        raise ValueError('Unregistered native switches or controller')


def values(row, reference):
    stats = metrics(row)
    decisions = len(row['events'])
    stats.update(reference.score(row), decisions=decisions)
    if 'native' in row:
        verify_measures(row)
        native = row['native']
        stats.update(success=native['success'], spl=native['spl'], ne_m=native['distance_to_goal'])
    stats.update(by120=stats['success'] * (decisions <= 120),
                 after120=stats['success'] * (decisions > 120), beyond120=float(decisions > 120))
    result = {k: stats[k] for k in FIELDS}
    if 'native' in row:
        result.update(camera=native['camera'], env_steps=native['camera'] + native['steps'])
    result['status'] = row['stats']['status']
    return result


def load_panel(root, name, raw, reference, modes, through):
    path = panel_file(root/'protocol/panels', name)
    _, tasks = read_panel(path, raw)
    main = root/'nav'/name
    arms, platform, hashes = load_run(main, path, raw, through=through)
    baseline = arms['bounded']
    base_cfg = next(iter(baseline.values()))['config']
    ledgers = {'bounded': base_cfg['run']}
    selection = [(part, rank, task) for part, rank, task in tasks if part <= through]
    all_ids = {task.uid for _, _, task in tasks}
    items = {}
    for part, rank, task in selection:
        r = baseline[task.uid]
        inspect_history(r, 5)
        items[task.uid] = dict(uid=task.uid, scene=task.scene, route=task.route, part=part,
                               start_m=r['distances'][0], scores={'bounded': values(r, reference)})
    for mode in modes:
        directory = root/'native'/(name+'_'+mode)
        config = load(directory/'policy.json')
        ledgers[mode] = fingerprint(directory/'identity.json')
        check_identity(load(directory/'identity.json'), config, mode, platform, base_cfg, ledgers[mode])
        files = {p.parent.name+'/'+p.stem: p for p in (directory/mode).glob('*/*.json')}
        if not items.keys() <= files.keys() <= all_ids:
            raise ValueError('Unexpected or missing native episodes')
        checksum = hashlib.sha256()
        for part, rank, task in selection:
            raw_data = files[task.uid].read_bytes()
            r = json.loads(raw_data)
            check_row(r, task, part, rank, mode, config)
            inspect_history(r, MODES[mode]['history'])
            item = items[task.uid]
            if not math.isclose(r['distances'][0], item['start_m'], abs_tol=1e-5, rel_tol=0.):
                raise ValueError('Incompatible geodesic distance at reset')
            if 'native' not in r:
                raise ValueError('Missing native measures')
            item['scores'][mode] = values(r, reference)
            checksum.update((task.uid+' '+hashlib.sha256(raw_data).hexdigest()+'\n').encode())
        hashes[mode] = checksum.hexdigest()
    return list(items.values()), dict(files=hashes, runs=ledgers, runtime=platform)


def paired_reports(items, modes, through, *, draws=10000):
    reports = {}
    pairs = [('bounded', mode) for mode in modes]
    if set(modes) == set(MODES):
        pairs.append(('matched', 'extended'))
    for a, b in pairs:
        fields = FIELDS + (('camera', 'env_steps') if a != 'bounded' else ())
        rep = matched_estimates(items, a, b, fields, multiplicity=through, draws=draws)
        for mode in (a, b):
            if mode != 'bounded':
                # There is no camera-tilt action in the custom simulator.
                extra = {k: sum(r['scores'][mode][k] for r in items) for k in ('camera', 'env_steps')}
                rep['arms'][mode]['native_step_totals'] = extra
        reports[a+'_to_'+b] = rep
    return reports


def evaluate(root, archive, cohort, modes, through):
    if (not modes or len(set(modes)) != len(modes) or not set(modes) <= set(MODES)
            or through not in (1, 2, 3)):
        raise ValueError('Need one or both native policies and a complete stripe')
    modes = [m for m in MODES if m in modes]
    raw = archive/'raw/val_unseen.json.gz'
    reference = ReferencePaths(raw, archive/'reference/val_unseen')
    names = ['held', 'extension'] if cohort == 'all' else [cohort]
    ledgers = {}
    items = []
    for name in names:
        rows, details = load_panel(root, name, raw, reference, modes, through)
        if ledgers and ledgers[names[0]]['runtime'] != details['runtime']:
            raise ValueError('Different primary runtimes')
        ledgers[name] = details
        items.extend(rows)
    panel = root/'protocol/panels'
    _, tasks = read_panel(panel_file(panel, cohort), raw)
    ids = [r['uid'] for r in items]
    if sorted(ids) != sorted(t.uid for part, _, t in tasks if part <= through):
        raise ValueError('Different benchmark membership')
    groups = {'main': items}
    if cohort != 'pilot':
        groups['long'] = [r for r in items if r['start_m'] >= 10.]
    if cohort == 'held':
        exclusive = set(load(panel_file(panel, 'exclusive'))['uids'])
        groups['exclusive'] = [r for r in items if r['uid'] in exclusive]
    reports = {k: paired_reports(group, modes, through) for k, group in groups.items()}
    for key, report in reports['main'].items():
        pair = report['paired']
        counts = [arm['successes'] for arm in report['arms'].values()]
        print(key, len(items), counts, 'SR', round(pair['difference']['success'], 5),
              [round(x, 4) for x in pair['ci95']['success']])
    output = root/'scores'/('lab_'+cohort+'_'+'_'.join(modes)+'_'+str(through))
    write_record(output/'values.json', items)
    summary = dict(sample=cohort, modes=modes, through=through, ledgers=ledgers, reference=reference.meta,
                   uid_sha256=sample_hash(ids), values_sha256=fingerprint(output/'values.json'), reports=reports)
    write_record(output/'summary.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--cohort', choices=['pilot', 'held', 'extension', 'all'], required=True)
    parser.add_argument('--modes', choices=MODES, nargs='+', default=['extended'])
    parser.add_argument('--through', type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    evaluate(args.root, args.archive, args.cohort, args.modes, args.through)
