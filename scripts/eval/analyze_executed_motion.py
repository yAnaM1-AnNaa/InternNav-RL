"""Replay controller inputs from direct navigation logs without changing a single executed decision."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from internnav.model.utils.command_filter import CommandPreservingFilter, FilterConfig, commands
from scripts.eval.interactive_vln import MOVES
from scripts.eval.moving_replay import _paired_comparisons, _prefix_error, _world_path
from scripts.eval.replay_command_filter import GRIDS, select
from scripts.eval.run_interactive import fingerprint, write_record
from scripts.eval.score_route_panel import MODES, load, load_run, panel_file


def measure(row, config):
    control = CommandPreservingFilter(config)
    counts = Counter()
    metrics = defaultdict(list)
    pending = []
    prior = None
    collided = False
    for i, event in enumerate(row['events']):
        info = event['info']
        if collided:
            counts['cleared_on_contact'] += int(bool(pending))
            pending.clear()
            prior = None
            control.reset()
        fresh = info.get('queries', [])
        follow = info.get('continuations', [])
        if len(follow) > 1 or len(fresh) > 1:
            raise ValueError('Expected a direct controller')
        if pending and (fresh or follow):
            raise ValueError('Unexplained early replacement of an action block')
        for block, is_continuation in [(q, True) for q in follow]+[(q, False) for q in fresh]:
            if pending:
                raise ValueError('Conflicting motion plans')
            if 'trajectory' not in block:
                prior = None
                control.reset()
                counts['no_curve'] += 1
                continue
            path = np.asarray(block['trajectory'], dtype=np.float64)
            pose = np.asarray(event['pose'], dtype=np.float64)
            if path.shape != (33, 2) or not np.array_equal(path[:9], block['prefix']):
                raise ValueError('Missing or inconsistent DiT trajectory')
            source = i
            if is_continuation:
                source = block['source']
                if source != i-4:
                    raise ValueError('Stale tracking plan')
            trial = control.apply(path, pose, source)
            acts = commands(path)
            if not acts and not block.get('empty_path'):
                raise ValueError('Unreported empty path')
            if commands(trial) != acts:
                raise ValueError('Action change in an action-preserving replay')
            counts['curves'] += 1
            counts['edited'] += int(not np.array_equal(path, trial))
            counts['continuations'] += int(is_continuation)
            if not acts:
                prior = None
                control.reset()
                counts['empty'] += 1
                if not is_continuation:
                    # The first empty pixel path falls back to a single left turn.
                    pending.append('turn_left')
                continue
            paths = (path, trial)
            pending = [MOVES[code-1] for code in acts]
            worlds = [_world_path(p, pose) for p in paths]
            if prior is not None:
                counts['adjacent'] += 1
                for tag, stations in GRIDS.items():
                    errors = [_prefix_error(a, b, pose, stations)
                              for a, b in zip(prior, paths, strict=True)]
                    if all(v is not None and np.isfinite(v) for v in errors):
                        metrics['prefix'+tag].append(errors)
            prior = worlds
        if pending:
            if pending.pop(0) != event['action']:
                raise ValueError(f"Decoded action differs at {row['uid']} decision {i}")
            counts['checked'] += 1
        elif not fresh and not follow and event['action'] in MOVES:
            # A non-pixel arrow can itself schedule up to four moves. Do not score those as DiT.
            counts['other_continuations'] += 1
        collided = bool(event.get('collided'))
    if pending and row['stats']['status'] != 'timeout':
        raise ValueError('Incomplete action block')
    return dict(uid=row['uid'], scene=row['task']['scene'], route=row['task']['route'], part=row['part'],
                counts=dict(counts), support={k: len(v) for k, v in metrics.items()},
                means={k: np.mean(v, axis=0).tolist() for k, v in metrics.items()})


def aggregate(rows):
    if not rows or len({r['uid'] for r in rows}) != len(rows):
        raise ValueError('Need distinct navigation episodes')
    totals, support, usable = Counter(), Counter(), Counter()
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        totals.update(row['counts'])
        support.update(row['support'])
        usable.update(row['means'].keys())
        for name, pair in row['means'].items():
            groups[name][row['scene'], row['route']].append(pair)
    report = {}
    for key, by_route in groups.items():
        by_scene = defaultdict(list)
        for (scene, route), values in by_route.items():
            by_scene[scene].append(np.mean(values, axis=0))
        array = np.array([np.mean(by_scene[s], axis=0) for s in sorted(by_scene)])
        pair = _paired_comparisons(array, np.random.default_rng(42), 5000, ('raw', 'filtered'))
        report[key] = dict(support=support[key], episodes=usable[key], routes=len(by_route), scenes=len(by_scene),
                           raw=float(array[:, 0].mean()), filtered=float(array[:, 1].mean()),
                           **pair['filtered_minus_raw'])
    return dict(episodes=len(rows), counts=dict(totals), metrics=report)


def evaluate(root, archive, panel, through):
    choice = root/'motion/filter/dev.json'
    dev = load(choice)
    selection = select(dev['summary'], dev['counts'])
    if selection != dev['selection'] or not selection['passed']:
        raise ValueError('No accepted development filter')
    config = FilterConfig(**selection['config'])
    arms, _, hashes = load_run(root/'nav'/panel, panel_file(root/'protocol/panels', panel),
                               archive/'raw/val_unseen.json.gz', through=through)
    directory = root/'scores'/f'motion_{panel}_{through}'
    summaries = {}
    for mode in MODES:
        rows = [measure(r, config) for r in arms[mode].values()]
        dest = directory/(mode+'.json')
        write_record(dest, rows)
        summaries[mode] = dict(aggregate(rows), values_sha256=fingerprint(dest))
        print(panel, mode, len(rows), summaries[mode]['counts'])
    write_record(directory/'summary.json', dict(panel=panel, through=through, selection=selection,
                                               dev_sha256=fingerprint(choice), sha256=hashes, arms=summaries))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--panel', choices=['pilot', 'held', 'extension'], required=True)
    parser.add_argument('--through', choices=(1, 2, 3), type=int, default=3)
    args = parser.parse_args()
    evaluate(args.root, args.archive, args.panel, args.through)
