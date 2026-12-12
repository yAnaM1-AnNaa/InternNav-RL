"""Restore long language prompts without borrowing a different instruction's actions."""
import json

import pytest

from scripts.dataset_converters.full_instructions import attach, convert


def test_manifest_alignment_and_audit(tmp_path):
    folder = tmp_path / 'room'
    folder.mkdir()
    paths = tmp_path / 'test.jsonl'
    audit = tmp_path / 'audit.json'
    scene = dict(scene_id='room', route_id=2)
    row = dict(scene, episode_id='7', goal='the lamp', steps=[
        dict(image='frames/room/2/001.jpg', target='NEXT Turn right.'), dict(image='frames/room/2/006.jpg', target='DONE')
    ])
    audit.write_text(json.dumps(dict(splits={'test': dict(scenes=['room'])})))
    paths.write_text(json.dumps(row))
    record = dict(scene, eligible=True, instructions=[
        dict(episode_id=6, instruction='Wrong goal'), dict(episode_id=7, instruction='Turn right. Go to the lamp.')
    ])
    manifest = folder / 'manifest.jsonl'
    manifest.write_text(json.dumps(record))
    out = convert(paths, tmp_path, audit, 'test')
    assert out['instructions'] == 1 and out['decisions'] == 2 and len(out['sha256']) == 64
    saved = json.loads((tmp_path/'test.full.jsonl').read_bytes())
    assert saved == dict(row, goal='Turn right. Go to the lamp.')
    assert convert(paths, tmp_path, audit, 'test') == out
    for bad in ([dict(row, episode_id=8)], [row, row], [dict(row, steps=[dict(image='frames/room/3/001.jpg')])]):
        with pytest.raises(ValueError):
            list(attach(bad, tmp_path, {'room'}))
    manifest.write_text('\n'.join([json.dumps(record)]*2))
    with pytest.raises(ValueError, match='Ambiguous'):
        list(attach([row], tmp_path, {'room'}))
    audit.write_text(json.dumps(dict(splits={key: dict(scenes=['room']) for key in ('train', 'test')})))
    with pytest.raises(ValueError, match='overlap'):
        convert(paths, tmp_path, audit, 'test')
