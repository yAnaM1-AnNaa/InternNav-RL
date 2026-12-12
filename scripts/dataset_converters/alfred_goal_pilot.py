"""Turn ALFRED GotoLocation segments into a small, scene-disjoint wiring test.

Read the public alfred-small-traj/alfred-small-img files directly, never extract
arbitrary archive paths. No manipulation step, reference route or future image
is supplied as input. Targets are action-run templates, not language annotations.
"""
import argparse
import itertools
import json
import tarfile
import zipfile
from pathlib import Path

TARGET_NAMES = {
    'stoveburner': 'stove burner', 'countertop': 'countertop', 'garbagecan': 'trash can',
    'diningtable': 'dining table', 'fridge': 'refrigerator',
}


def command(action, n):
    if action == 'MoveAhead':
        return 'Walk straight ahead' + (' for a short distance.' if n < 4 else '.')
    if action in ('RotateLeft', 'RotateRight'):
        if n == 2:
            return 'Turn around.'
        if n == 1:
            return 'Turn left.' if action == 'RotateLeft' else 'Turn right.'
    raise ValueError(f'Unsupported action run {action} x {n}')


def segments(episode):
    """One target object per navigation leg. Ignore camera tilt and interactions."""
    low = episode['plan']['low_actions']
    frames = episode['images']
    last = {}
    for row in frames:
        if low[row['low_idx']]['high_idx'] != row['high_idx']:
            raise ValueError('Action and frame subtask ids disagree')
        last[row['high_idx']] = row['image_name']
    for step in episode['plan']['high_pddl']:
        action = step['discrete_action']
        if action['action'] != 'GotoLocation':
            continue
        idx = step['high_idx']
        obj = action['args'][0]
        moves = [(i, row['api_action']['action']) for i, row in enumerate(low)
                 if row['high_idx'] == idx and row['api_action']['action'] not in ('LookDown', 'LookUp')]
        labels = []
        for kind, items in itertools.groupby(moves, key=lambda x: x[1]):
            group = list(items)
            # Use the end of the previous recorded action whenever possible.
            start = group[0][0]
            before = [r for r in frames if r['low_idx'] < start]
            if not before:
                raise ValueError('Missing pre-action view for navigation leg')
            frame = before[-1]['image_name']
            labels.append((frame, 'NEXT ' + command(kind, len(group))))
        if labels:
            labels.append((last[idx], 'DONE'))
            yield idx, f'Go to the {TARGET_NAMES.get(obj, obj)}.', labels


def convert(root, output, holdout_scene):
    records = {'train': [], 'holdout': []}
    output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(root / 'small-traj.zip') as annotations:
        for archive in sorted(root.glob('train-*.tar')):
            key = archive.stem
            episode = json.loads(annotations.read(f'small-traj/{key}.txt'))
            scene = episode['scene']['floor_plan']
            split = 'holdout' if scene == holdout_scene else 'train'
            (output / key).mkdir(exist_ok=True)
            with tarfile.open(archive) as images:
                for idx, goal, labels in segments(episode):
                    steps = []
                    for name, target in labels:
                        image = f'{key}/{Path(name).stem}.jpg'
                        member = images.getmember(image)
                        if not member.isfile():
                            raise ValueError(image)
                        (output / image).write_bytes(images.extractfile(member).read())
                        step = {'image': image, 'target': target}
                        if target.startswith('NEXT '):
                            step['outcome'] = 'stop'
                        steps.append(step)
                    records[split].append(dict(scene_id=scene, episode_id=f'{key}-{idx}', goal=goal, steps=steps))
    if not all(records.values()):
        raise ValueError('Need both training scenes and a held-out scene')
    for split, rows in records.items():
        with (output / f'{split}.jsonl').open('w', encoding='utf-8') as stream:
            for row in rows:
                stream.write(json.dumps(row) + '\n')
        print(split, 'episodes', len(rows), 'decisions', sum(len(row['steps']) for row in rows),
              'scenes', sorted({row['scene_id'] for row in rows}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--holdout-scene', default='FloorPlan8')
    args = parser.parse_args()
    convert(args.source, args.output, args.holdout_scene)
