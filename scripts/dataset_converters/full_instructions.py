"""Pair each aligned decision with the corresponding unsplit R2R instruction."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path, PurePosixPath


def attach(episodes, routes, allowed):
    """The split, decision images and targets are unchanged. Only replace the text prompt."""
    manifests = {}
    seen = set()
    for episode in episodes:
        scene = episode['scene_id']
        route = str(episode['route_id'])
        key = route, str(episode['episode_id'])
        if scene not in allowed or not route.isdecimal() or (scene, key) in seen:
            raise ValueError(f'Unapproved scene, invalid route or duplicate key {scene}/{key}')
        seen.add((scene, key))
        if scene not in manifests:
            index = {}
            for line in (routes / scene / 'manifest.jsonl').read_text(encoding='utf8').splitlines():
                row = json.loads(line)
                if row['scene_id'] != scene:
                    raise ValueError('Mixed scene identities in manifest')
                if not row['eligible']:
                    continue
                for item in row['instructions']:
                    item_key = str(row['route_id']), str(item['episode_id'])
                    if item_key in index:
                        raise ValueError(f'Ambiguous instruction {scene}/{item_key}')
                    index[item_key] = item['instruction'].strip()
            manifests[scene] = index
        text = manifests[scene].get(key)
        if not text or len(text) > 1000 or '<|' in text:
            raise ValueError(f'Invalid instruction for {scene}/{key}')
        for step in episode['steps']:
            image = PurePosixPath(step['image'])
            if image.parent != PurePosixPath('frames', scene, route) or not image.stem.isdecimal():
                raise ValueError('Unexpected decision frame')
        yield dict(episode, goal=text)


def convert(path, routes, audit, split):
    splits = json.loads(audit.read_bytes())['splits']
    scenes = set(splits[split]['scenes'])
    if any(scenes.intersection(x['scenes']) for k, x in splits.items() if k != split):
        raise ValueError('Scene overlap across splits')
    rows = (json.loads(line) for line in path.read_text(encoding='utf8').splitlines() if line.strip())
    records = list(attach(rows, routes, scenes))
    if not records or {r['scene_id'] for r in records} != scenes:
        raise ValueError('Incomplete audited scene list')
    target = path.with_name(f'{split}.full.jsonl')
    body = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records).encode()
    if target.exists() and target.read_bytes() != body:
        raise ValueError(f'Refusing to replace a different manifest {target}')
    if not target.exists():
        tmp = target.with_suffix('.tmp')
        tmp.write_bytes(body)
        tmp.replace(target)
    return dict(split=split, instructions=len(records), decisions=sum(len(r['steps']) for r in records),
                subtasks=dict(Counter(len(r['steps'])-1 for r in records)),
                sha256=hashlib.sha256(body).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--decisions', type=Path, required=True)
    parser.add_argument('--routes', type=Path, required=True)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--splits', nargs='+', choices=('train', 'dev', 'test'), default=('train', 'dev', 'test'),
                        help='Use --splits test for a held-out-only conversion')
    args = parser.parse_args()
    for split in args.splits:
        print(json.dumps(convert(args.decisions / f'{split}.jsonl', args.routes, args.audit, split)))
