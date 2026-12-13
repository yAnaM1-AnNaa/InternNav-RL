"""Freeze R2R instruction triplets and reconstruct the exact execution order after a restart."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import json
from pathlib import Path

from scripts.eval.capture_route_starts import group_starts, sample_hash
from scripts.eval.interactive_vln import route_episodes
from scripts.eval.run_interactive import fingerprint, write_record


def ordered(tasks):
    """Round-robin the three phrasings, keeping dense ranks inside each scene."""
    groups = group_starts(tasks)
    if not groups:
        raise ValueError('No routes selected')
    routes = {}
    for scene in sorted(groups):
        triplets = []
        for entries in groups[scene].values():
            if len({(t.goal, t.radius) for t in entries}) != 1:
                raise ValueError('The three descriptions must have the same destination')
            triplets.append(sorted(entries, key=lambda t: int(t.key)))
        routes[scene] = sorted(triplets, key=lambda r: r[0].rank)
    for part in range(3):
        for scene, triplets in routes.items():
            for rank, triplet in enumerate(triplets, 1 + part*len(triplets)):
                yield part+1, rank, triplet[part]


def describe(tasks):
    ordered_tasks = list(ordered(tasks))
    ids = [t.uid for part, rank, t in ordered_tasks]
    return dict(episodes=len(ids), routes=len(ids)//3, uid_sha256=sample_hash(ids),
                scene_routes=dict(Counter(t.scene for p, rank, t in ordered_tasks if p == 1)),
                first_sha256=sample_hash(t.uid for p, rank, t in ordered_tasks if p == 1))


def panel(tasks, raw, name):
    tasks = list(tasks)
    return dict(version=1, name=name, raw=raw, **describe(tasks),
                uids=[t.uid for _, _, t in ordered(tasks)])


def resolve(spec, tasks, raw):
    if spec['raw'] != raw or not set(spec['uids']) <= tasks.keys():
        raise ValueError('Wrong source manifest or unknown task')
    selected = [tasks[k] for k in spec['uids']]
    if panel(selected, raw, spec['name']) != spec:
        raise ValueError('Missing, reordered or misidentified instruction')
    return list(ordered(selected))


def write_once(path, obj):
    if path.exists():
        if json.loads(path.read_bytes()) != obj:
            raise ValueError(f'Manifest would change: {path}')
    else:
        write_record(path, obj)


def freeze(root, output):
    from scripts.eval.score_clause_adapter import cohort
    from scripts.eval.score_clause_transfer import FROZEN

    held, views, tasks = cohort(root)
    raw = fingerprint(root/'raw/val_unseen.json.gz')
    if raw != FROZEN['raw'] or sample_hash(tasks) != FROZEN['all']:
        raise ValueError('The R2R data have changed')
    hold = {v['uid'] for v in held}
    control = tasks.keys() - hold
    used_photos = {v['sha256'] for v in views if v['uid'] in control}
    strict = {v['uid'] for v in held if v['sha256'] not in used_photos}
    if sample_hash(strict) != FROZEN['new_start']:
        raise ValueError('Unexpected shared-camera exclusion')
    # Pilot chooses two known long routes using rank only. All three phrasings stay together.
    old = {json.loads(f.read_bytes())['uid'] for f in (root/'ce_distant/direct').glob('*/*.json')}
    if len(old) != 43 or not old <= control:
        raise ValueError('Missing development cohort')
    routes = sorted((tasks[k] for k in old), key=lambda t: t.rank)
    chosen = {(t.scene, t.route) for t in routes[:2]}
    pilot = {k for k in control if (tasks[k].scene, tasks[k].route) in chosen}
    if len(pilot) != 6:
        raise ValueError('Incomplete pilot routes')
    parts = dict(held=hold, extension=control, exclusive=strict, all=set(tasks), pilot=pilot)
    report = {}
    for name, uids in parts.items():
        spec = panel([tasks[k] for k in sorted(uids)], raw, name)
        resolve(spec, tasks, raw)
        path = output / (name+'.json')
        write_once(path, spec)
        report[name] = dict(**{k: v for k, v in spec.items() if k != 'uids'}, file_sha256=fingerprint(path))
        print(name, spec['routes'], spec['episodes'], len(spec['scene_routes']), spec['uid_sha256'])
    write_once(output / 'summary.json', report)
    return report


def read_panel(manifest, episodes):
    spec = json.loads(manifest.read_bytes())
    tasks = {t.uid: t for t in route_episodes(episodes)}
    return spec, resolve(spec, tasks, fingerprint(episodes))


def identity(task):
    # Normalize JSON lists and the immutable tuples in Episode.
    return json.loads(json.dumps(asdict(task)))


def check_row(record, task, part, rank, arm, conf):
    from scripts.eval.summarize_interactive import check

    check(record)
    expected = dict(task=identity(task), rank=rank, part=part, arm=arm, config=conf, uid=task.uid)
    if any(record.get(k) != v for k, v in expected.items()):
        raise ValueError(f'Different rollout at {task.uid} in {arm}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    freeze(args.archive, args.output)
