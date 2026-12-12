"""Rebuild matched interactive reports from logged actions, without starting the simulator."""
import argparse
import json
import re
from pathlib import Path


def layout(groups):
    """Keys refer to aggregate records. Values are paths relative to the rollout directory."""
    result, diagnostics = {}, []
    for name, spec in groups.items():
        if not re.fullmatch(r'[a-z][a-z_0-9]*', name):
            raise ValueError('Invalid comparison name')
        keys = [name]
        if spec.get('long'):
            keys.append(name + '_long')
        if spec.get('stops'):
            keys.append(name + '_stops')
        if any(key in result or key.endswith('_diagnostics') for key in keys):
            raise ValueError('Result name conflict')
        result.update({key: 'rescored/' + key for key in keys})
        if spec.get('diagnostics', True):
            diagnostics.append(name)
    return result, diagnostics


def rescore(root, groups, raw, references, *, only=()):
    from scripts.eval.reference_paths import ReferencePaths
    from scripts.eval.rollout_diagnostics import diagnose
    from scripts.eval.run_interactive import write_record
    from scripts.eval.stop_prefix import compare
    from scripts.eval.summarize_interactive import read_arm, summarize

    targets, diagnostics = layout(groups)
    if set(only) - groups.keys():
        raise ValueError('Requested comparison missing from manifest')
    root = root.resolve()
    reference_data = {}
    for name, spec in groups.items():
        if only and name not in only:
            continue
        arms = {}
        for alias, folder in spec['arms'].items():
            path = (root / folder).resolve()
            if not path.is_relative_to(root):
                raise ValueError('All experiment logs must be in the supplied root')
            arms[alias] = read_arm(path, skip=spec.get('skip', 0), limit=spec.get('limit'))
        reference = spec['reference']
        if reference not in arms:
            raise ValueError('Unknown reference arm')
        arms = {reference: arms.pop(reference), **arms}
        locations = None
        split = spec.get('split')
        if split:
            if split not in ('val_seen', 'val_unseen'):
                raise ValueError('Expected one of the two R2R validation sets')
            if split not in reference_data:
                reference_data[split] = ReferencePaths(raw / (split + '.json.gz'), references / split)
            locations = reference_data[split]
        scenes = spec['scenes']
        report = summarize(arms, expected_scenes=scenes, references=locations)
        if report['episodes'] != spec['episodes']:
            raise ValueError(f'Incomplete experiment {name}')
        if 'uid_sha256' in spec and report['uid_sha256'] != spec['uid_sha256']:
            raise ValueError(f'Different task sample for {name}')
        write_record(root / (targets[name] + '.json'), report)
        if name in diagnostics:
            write_record(root / (targets[name] + '_diagnostics.json'), diagnose(arms, scenes))
        if spec.get('long'):
            long = summarize(arms, expected_scenes=scenes, references=locations, min_start_m=10.)
            write_record(root / (targets[name + '_long'] + '.json'), long)
        if spec.get('stops'):
            extra = compare(arms['direct'], scenes=scenes, references=locations)
            write_record(root / (targets[name + '_stops'] + '.json'), extra)
        print(name, report['episodes'], {k: a['successes'] for k, a in report['arms'].items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results/dualvln/round3'))
    parser.add_argument('--manifest', default=Path('docs/dualvln/report_sources.json'), type=Path)
    parser.add_argument('--episodes', default=Path('data/n1'), type=Path, help='Raw R2R split directory')
    parser.add_argument('--reference-dir', type=Path, required=True,
                        help='Extracted R2R_VLNCE_v1-3_preprocessed parent of val_seen and val_unseen')
    parser.add_argument('--only', nargs='+', help='Rescore a subset of the manifest')
    args = parser.parse_args()
    groups = json.loads(args.manifest.read_bytes())['rollouts']
    rescore(args.root, groups, args.episodes, args.reference_dir, only=args.only or ())
