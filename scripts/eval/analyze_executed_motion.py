"""Replay controller inputs from direct navigation logs without changing a single executed decision."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from internnav.model.utils.adaptive_prefix import _arc, _bearing_difference, _station_bearing
from internnav.model.utils.lateral_correction import LateralCorrector
from internnav.model.utils.command_filter import CommandPreservingFilter, FilterConfig, commands
from scripts.eval.interactive_vln import MOVES
from scripts.eval.moving_replay import _paired_comparisons, _prefix_error, _world_path
from scripts.eval.replay_command_filter import GRIDS, select
from scripts.eval.run_interactive import fingerprint, write_record
from scripts.eval.score_route_panel import MODES, load, load_run, panel_file


MODEL_SHA = 'bd7d6d67d7ad1bdaa84252d6075621978599da2d3a0f77b209d5e854ab6da8d7'
BALANCED_SHA = '05eacea3299e723cbd3350f6b2dbb2115a62452cbf7033ac51a323972945db66'
GROUPS = ('shape', 'history', 'motion')
OPTIONS = ('raw', 'filtered')


def check_control(path, trial, acts):
    if commands(trial) != acts:
        raise ValueError('Action change in an action-preserving replay')
    if (trial.shape != path.shape or not np.isfinite(trial).all()
            or not np.array_equal(path[[0, -1]], trial[[0, -1]])):
        raise ValueError('Path dimensions or endpoints changed')
    if np.array_equal(path, trial):
        return False
    heading = _station_bearing(path, _arc(path))
    change = _bearing_difference(trial, heading) if heading is not None else None
    if (change is None or change > 1.0000001
            or np.max(np.linalg.norm(path-trial, axis=1)) > .04000001):
        raise ValueError('Bearing or displacement limit exceeded')
    return True


def measure(row, config, *, models=None):
    controls = dict(filtered=CommandPreservingFilter(config))
    if models is not None:
        controls.update({name: LateralCorrector(model) for name, model in models.items()})

    def reset():
        for controller in controls.values():
            controller.reset()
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
            reset()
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
                reset()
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
            acts = commands(path)
            variants = {name: m.apply(path, pose, source) for name, m in controls.items()}
            if not acts and not block.get('empty_path'):
                raise ValueError('Unreported empty path')
            counts['curves'] += 1
            for name, trial in variants.items():
                key = 'edited' if name == 'filtered' else 'edited_'+name
                counts[key] += int(check_control(path, trial, acts))
            counts['continuations'] += int(is_continuation)
            if not acts:
                prior = None
                reset()
                counts['empty'] += 1
                if not is_continuation:
                    # The first empty pixel path falls back to a single left turn.
                    pending.append('turn_left')
                continue
            paths = (path, *variants.values())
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


def aggregate(rows, names=OPTIONS):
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
        pair = _paired_comparisons(array, np.random.default_rng(42), 5000, names)
        report[key] = dict(support=support[key], episodes=usable[key], routes=len(by_route), scenes=len(by_scene),
                           raw=float(array[:, 0].mean()), filtered=float(array[:, 1].mean()),
                           **pair['filtered_minus_raw'])
        if len(names) > 2:
            report[key].update(means=dict(zip(names, array.mean(0).tolist(), strict=True)), paired=pair,
                               no_comparison=len(rows)-usable[key])
    return dict(episodes=len(rows), counts=dict(totals), metrics=report)


def frozen_weights(root):
    path = root/'motion/lateral/dev.json'
    if fingerprint(path) != MODEL_SHA:
        raise ValueError('Expected the four-scene development coefficients')
    values = load(path)['models']
    if set(values) != set(GROUPS) or any(v['features'] != name for name, v in values.items()):
        raise ValueError('Wrong features or missing weights')
    return values


def calibrated_weights(root):
    path = root/'motion/balanced/balanced.json'
    model = load(path)
    if fingerprint(path) != BALANCED_SHA or model.get('motion_share') != .375:
        raise ValueError('Changed calibration')
    return model


def evaluate(root, archive, panel, through, *, lateral=False, balanced=False):
    choice = root/'motion/filter/dev.json'
    dev = load(choice)
    selection = select(dev['summary'], dev['counts'])
    if selection != dev['selection'] or not selection['passed']:
        raise ValueError('No accepted development filter')
    config = FilterConfig(**selection['config'])
    arms, _, hashes = load_run(root/'nav'/panel, panel_file(root/'protocol/panels', panel),
                               archive/'raw/val_unseen.json.gz', through=through)
    extra = frozen_weights(root) if lateral or balanced else None
    if balanced:
        extra['balanced'] = calibrated_weights(root)
    names = OPTIONS+tuple(extra or ())
    folder = 'balanced' if balanced else ('lateral' if lateral else 'motion')
    directory = root/'scores'/f'{folder}_{panel}_{through}'
    summaries = {}
    for mode in MODES:
        rows = [measure(r, config, models=extra) for r in arms[mode].values()]
        dest = directory/(mode+'.json')
        write_record(dest, rows)
        summaries[mode] = dict(aggregate(rows, names), values_sha256=fingerprint(dest))
        print(panel, mode, len(rows), summaries[mode]['counts'])
    out = dict(panel=panel, through=through, selection=selection, dev_sha256=fingerprint(choice),
               sha256=hashes, arms=summaries)
    if extra:
        out['weights_sha256'] = MODEL_SHA
    if balanced:
        out['balanced_sha256'] = BALANCED_SHA
    write_record(directory/'summary.json', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--panel', choices=['pilot', 'held', 'extension'], required=True)
    parser.add_argument('--through', choices=(1, 2, 3), type=int, default=3)
    parser.add_argument('--lateral', action='store_true', help='Replay all frozen lateral models too')
    parser.add_argument('--balanced', action='store_true', help='Include calibrated weights in a separate table')
    args = parser.parse_args()
    evaluate(args.root, args.archive, args.panel, args.through, lateral=args.lateral, balanced=args.balanced)
