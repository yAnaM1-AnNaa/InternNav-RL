import io
import tarfile

import pytest

from scripts.eval.prepare_ce_scenes import digest, prepare


def test_verified_scene_extraction_and_no_replacement(tmp_path):
    archive = tmp_path / 'maps.tar.gz'
    scene = tmp_path / 'scene.glb'
    scene.write_bytes(b'3d')
    tasks = tmp_path / 'tasks.json.gz'
    tasks.write_bytes(b'tasks')
    with tarfile.open(archive, 'w:gz') as stream:
        for name in ('mp3d/scene/scene.glb', '../unrelated'):
            entry = tarfile.TarInfo(name)
            entry.size = 2
            stream.addfile(entry, io.BytesIO(b'3d'))
    spec = dict(members={'mp3d/scene/scene.glb': digest(scene)}, episodes={tasks.name: digest(tasks)},
                archive_sha256=digest(archive))
    dest = tmp_path / 'output'
    prepare(archive, tmp_path, dest, spec)
    prepare(None, None, dest, spec)
    assert (dest / scene.name).read_bytes() == scene.read_bytes()
    assert not (tmp_path / 'unrelated').exists() and not (dest / 'unrelated').exists()
    (dest / scene.name).write_bytes(b'newer')
    with pytest.raises(ValueError, match='mismatched'):
        prepare(archive, tmp_path, dest, spec)
    assert (dest / scene.name).read_bytes() == b'newer'
    with pytest.raises(ValueError, match='SHA-256'):
        prepare(archive, tmp_path, dest, dict(spec, archive_sha256='bad'))
