"""Read the public IROS 2025 VLN-PE recordings. Never extract arbitrary archive paths.

One output per physical trajectory. Different instructions for the same path
share pixels. World coordinates and reference paths are for alignment and
scoring only. No pose, endpoint or success label belongs in a goal prompt.
"""
import argparse
import gzip
import hashlib
import io
import json
import re
import tarfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

import numpy as np


def file_digest(path):
    h = hashlib.sha256()
    with path.open('rb') as src:
        for block in iter(lambda: src.read(2 ** 20), b''):
            h.update(block)
    return h.hexdigest()


def references(path):
    groups = defaultdict(list)
    with gzip.open(path, 'rt', encoding='utf8') as stream:
        for row in json.load(stream)['episodes']:
            scene = PurePosixPath(row['scene_id']).stem
            route = str(row['trajectory_id'])
            xyz = np.asarray(row['reference_path'], float)
            if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
                raise ValueError(f'Invalid reference for {scene}/{route}')
            if not np.allclose(xyz[-1], row['goals'][0]['position'], atol=.01):
                raise ValueError(f'Endpoint mismatch for {scene}/{route}')
            groups[scene, route].append(dict(episode_id=str(row['episode_id']),
                instruction=row['instruction']['instruction_text'].strip(),
                reference_xy=xyz[:, [0, 2]] * [1, -1]))
    return groups


def read_routes(archive, scene, *, include_depth=False):
    """IROS tar members are grouped by trajectory. Abort if a route reappears."""
    from pyarrow.parquet import ParquetFile

    fields = {'rgb.npy': 'rgb', 'episodes.jsonl': 'meta', 'episode_000000.parquet': 'data'}
    if include_depth:
        fields['depth.npy'] = 'depth'
    complete, pieces = set(), {}
    with tarfile.open(archive, mode='r|gz', bufsize=2**20) as tar:
        for item in tar:
            path = PurePosixPath(item.name)
            if not item.isfile() or path.name not in fields:
                continue
            if len(path.parts) < 3 or path.parts[0] != scene or not re.fullmatch(r'\d+', path.parts[1]):
                raise ValueError(f'Bad archive prefix {path}')
            key = path.parts[1]
            name = fields[path.name]
            if item.size > 2**30 or key in complete or name in pieces.setdefault(key, {}):
                raise ValueError(f'Duplicate or oversized {path}')
            with tar.extractfile(item) as src:
                content = src.read()
            if name == 'meta':
                value = [json.loads(s) for s in content.decode('utf8').splitlines() if s.strip()]
            elif name == 'data':
                value = ParquetFile(io.BytesIO(content)).read(use_threads=False).to_pydict()
            else:
                value = np.load(io.BytesIO(content), allow_pickle=False)
            pieces[key][name] = value
            if len(pieces[key]) == len(fields):
                complete.add(key)
                yield key, pieces.pop(key)
    if pieces:
        raise ValueError(f'Incomplete routes in {scene}: {list(pieces)}')


def convert_scene(archive, output, groups, digest, *, include_depth=False):
    if file_digest(archive) != digest:
        raise ValueError(f'Archive checksum mismatch for {archive}')
    scene = archive.name.split('.')[0]
    if not re.fullmatch(r'[A-Za-z0-9_]+', scene):
        raise ValueError('Invalid scene name')
    root = output / scene
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for route_id, inputs in read_routes(archive, scene, include_depth=include_depth):
        src, rgb, meta = inputs['data'], inputs['rgb'], inputs['meta']
        refs = groups.get((scene, route_id), [])
        if not refs or not meta:
            rows.append(dict(scene_id=scene, route_id=route_id, eligible=False, reason='missing_annotation'))
            continue
        if len({v['finish_status'] for v in meta}) != 1:
            raise ValueError('Conflicting outcomes')
        xy = np.array(src['observation.robot_position'], float)[:, :2]
        yaw = np.array(src['observation.robot_yaw'], float)
        pose = np.column_stack([xy, yaw])
        timestamp = np.asarray(src['timestamp'], float)
        n = len(pose)
        if rgb.shape != (n, 256, 256, 3) or rgb.dtype != np.uint8:
            raise ValueError(f'{scene}/{route_id} inconsistent image lengths {rgb.shape} vs {n}')
        if not np.isfinite(pose).all() or len(timestamp) != n or not np.all(np.diff(timestamp) > 0):
            raise ValueError(f'{scene}/{route_id} invalid pose or timestamps')
        reference = refs[0]['reference_xy']
        start = float(np.linalg.norm(xy[0] - reference[0]))
        end = float(np.linalg.norm(xy[-1] - reference[-1]))
        status = meta[0]['finish_status']
        reason = (str(meta[0].get('fail_reason') or status) if status != 'success'
                  else 'short' if n < 15 else 'start_mismatch' if start > .6
                  else 'end_mismatch' if end > 3.0 else None)
        record = dict(scene_id=scene, route_id=route_id, frames=n, status=status, reason=reason,
                      eligible=reason is None, start_error_m=start, end_error_m=end,
                      duration_s=float(timestamp[-1]-timestamp[0]), archive_sha256=digest,
                      capture_episode_id=str(meta[0]['episode_id']),
                      instructions=[{'episode_id': x['episode_id'], 'instruction': x['instruction']} for x in refs],
                      reference_xy=reference.tolist())
        rows.append(record)
        if reason is not None:
            continue
        target = root / route_id
        target.mkdir(exist_ok=True)
        np.save(target / 'rgb.npy', rgb, allow_pickle=False)
        if include_depth:
            np.save(target / 'depth.npy', inputs['depth'].astype(np.float16), allow_pickle=False)
        np.savez(target / 'state.npz', poses=pose, timestamps=timestamp,
                 actions=np.asarray(src['observation.action'], int), reference=reference,
                 camera_position=np.array(src['observation.camera_position']),
                 camera_orientation=np.array(src['observation.camera_orientation']),
                 robot_position=np.array(src['observation.robot_position']),
                 robot_orientation=np.array(src['observation.robot_orientation']),
                 camera_yaw=np.array(src['observation.camera_yaw']))
    target = root / 'manifest.jsonl'
    temp = root / 'manifest.tmp'
    temp.write_text(''.join(json.dumps(row, allow_nan=False) + '\n' for row in rows), encoding='utf8')
    temp.replace(target)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Directory with train.json.gz, index and scene archives')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scenes', nargs='*')
    parser.add_argument('--include-depth', action='store_true')
    args = parser.parse_args()
    index = json.loads((args.root / 'index').read_text(encoding='utf8'))
    checksums = {Path(row['path']).name: row['lfs']['oid'] for row in index if row.get('lfs')}
    groups = references(args.root / 'train.json.gz')
    files = sorted(args.root.glob('*.tar.gz')) if not args.scenes else [
        args.root / (scene + '.tar.gz') for scene in args.scenes]
    for archive in files:
        if archive.name not in checksums:
            raise ValueError(f'Missing public digest for {archive}')
        rows = convert_scene(archive, args.output, groups, checksums[archive.name], include_depth=args.include_depth)
        print(archive.name, len(rows), sum(row['eligible'] for row in rows), flush=True)


if __name__ == '__main__':
    main()
