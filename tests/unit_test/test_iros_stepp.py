import json

import numpy as np
import pytest
import torch

from scripts.dataset_converters.iros_stepp import _routes, extract_route, raw_costs
from scripts.train.train_stepp_head import _read_shard


def test_stepp_costs_use_segment_means_and_mask_unsampled_regions():
    labels = np.zeros((700, 700), dtype=np.uint16)
    labels[:, 350:] = 12
    labels[3, 3] = 13
    patches = torch.ones((50, 50, 384))
    patches[::2, :25] = 3
    patches[:, 25:] = 4
    costs = raw_costs(patches.flatten(0, 1), labels, torch.zeros_like)
    assert np.isnan(costs[3, 3])
    assert costs[0, 0] == 4
    assert np.all(costs[:, 350:] == 16)


def test_extract_eligible_route_with_scene_and_sampled_frames(tmp_path):
    routes = tmp_path / 'routes'
    splits = tmp_path / 'splits.json'
    splits.write_text(json.dumps({'train': ['SceneA'], 'dev': ['SceneB'], 'test': []}), encoding='utf8')
    folder = routes / 'SceneA' / '27'
    folder.mkdir(parents=True)
    row = dict(
        scene_id='SceneA',
        route_id='27',
        eligible=True,
        frames=5,
        archive_sha256='a' * 64,
        capture_episode_id='101',
        instructions=[dict(episode_id='101', instruction='Walk.')],
    )
    rejected = dict(row, route_id='28', eligible=False)
    (folder.parent / 'manifest.jsonl').write_text(f'{json.dumps(rejected)}\n{json.dumps(row)}\n', encoding='utf8')
    rgb = np.zeros((5, 256, 256, 3), dtype=np.uint8)
    rgb[:, 0, 0] = [9, 17, 253]
    rgb[:, 0, 0, 0] += np.arange(5, dtype=np.uint8)
    np.save(folder / 'rgb.npy', rgb, allow_pickle=False)

    records = _routes(routes, splits, 'train', ['SceneA'], 1)
    assert records == [(row, folder, 'Walk.')]
    with pytest.raises(ValueError, match='Scenes outside selected split'):
        _routes(routes, splits, 'train', ['SceneB'], 1)

    batches = []

    def features(images):
        batches.append(images[:, 0, 0].tolist())
        tokens = np.ones((len(images), 256, 384), dtype=np.float32)
        costs = np.full((len(images), 16, 16), 0.4, dtype=np.float32)
        costs[:, 1, 2] = np.nan
        return tokens, costs

    target = tmp_path / 'output' / 'train' / 'SceneA' / '27.npz'
    extract_route(row, folder, target, features, {'protocol': 1}, frame_stride=2, batch_size=2, resume=False)
    assert batches == [[[9, 17, 253], [11, 17, 253]], [[13, 17, 253]]]
    shard = _read_shard(target)
    assert shard.scenes.tolist() == ['SceneA'] * 3
    assert np.all(shard.valid.sum(axis=1) == 255)
    with np.load(target, allow_pickle=False) as output:
        assert output['indices'].tolist() == [0, 2, 4]
        assert json.loads(output['provenance'].item())['archive_sha256'] == row['archive_sha256']

    extract_route(row, folder, target, features, {'protocol': 1}, frame_stride=2, batch_size=2, resume=True)
    assert len(batches) == 2
    with pytest.raises(ValueError, match='same extraction settings'):
        extract_route(row, folder, target, features, {'protocol': 2}, frame_stride=2, batch_size=2, resume=True)
    assert not list(target.parent.glob('*.tmp'))


def test_scene_splits_reject_overlap(tmp_path):
    splits = tmp_path / 'splits.json'
    splits.write_text(json.dumps({'train': ['SceneA'], 'dev': ['SceneA'], 'test': []}), encoding='utf8')
    with pytest.raises(ValueError, match='distinct, valid scene IDs'):
        _routes(tmp_path, splits, 'train', None, None)
