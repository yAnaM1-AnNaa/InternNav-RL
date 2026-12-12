"""Prepare or verify the 12 frozen VLN-CE scenes from user-supplied, licensed archives."""

import argparse
import hashlib
import json
import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            sha.update(block)
    return sha.hexdigest()


def verify(root, expected):
    for name, value in expected.items():
        path = root / name
        if not path.is_file() or path.is_symlink() or digest(path) != value:
            raise ValueError(f'Missing or mismatched asset {name}')


def prepare(archive, episodes, destination, spec):
    """Only copy known regular files to a flat folder. Existing different files are never replaced."""
    entries = spec['members']
    assets = {PurePosixPath(k).name: v for k, v in entries.items()}
    if len(assets) != len(entries):
        raise ValueError('Ambiguous scene assets')
    expected = {**assets, **spec['episodes']}
    if archive is None:
        verify(destination, expected)
        return
    if episodes is None:
        raise ValueError('Supply the directory containing the three split files')
    verify(episodes, spec['episodes'])
    if digest(archive) != spec['archive_sha256']:
        raise ValueError('Unexpected archive SHA-256')
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='r2r-', dir=destination) as tmp:
        staging = Path(tmp)
        for name in spec['episodes']:
            shutil.copyfile(episodes / name, staging / name)
        remaining = set(entries)
        with tarfile.open(archive, 'r|gz', bufsize=1024*1024) as stream:
            for member in stream:
                key = member.name.removeprefix('./')
                if key not in entries:
                    continue
                if key not in remaining or not member.isfile():
                    raise ValueError('Duplicate or non-regular archive entry')
                remaining.remove(key)
                with stream.extractfile(member) as src, (staging / PurePosixPath(key).name).open('xb') as out:
                    shutil.copyfileobj(src, out, 1024*1024)
        if remaining:
            raise ValueError(f'Missing archive members {sorted(remaining)}')
        verify(staging, expected)
        present = {k: v for k, v in expected.items() if (destination / k).exists()}
        verify(destination, present)
        for name in expected.keys() - present.keys():
            # Exclusive open also protects against a new destination file created during extraction.
            with (staging / name).open('rb') as src, (destination / name).open('xb') as out:
                shutil.copyfileobj(src, out, 1024*1024)
    verify(destination, expected)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, help='Scene-N1 mp3d_ce.tar.gz. Omit for verification only.')
    parser.add_argument('--episodes', type=Path, help='Folder with train, val_seen and val_unseen .json.gz files')
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((Path(__file__).parent / 'configs/mp3d_ce_sha256.json').read_bytes())
    prepare(args.archive, args.episodes, args.root, manifest)
    print('Verified', len(manifest['members']), 'assets and', len(manifest['episodes']), 'task files')
