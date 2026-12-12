import json

import numpy as np
import pytest
import torch

from scripts.train.goal_completion import relative_completion_loss, stalled_images


def test_completion_scores_use_relative_visual_evidence():
    positive = torch.tensor([[1., 2., 100.]], requires_grad=True)
    failed = torch.tensor([[2., 1., -100.]], requires_grad=True)
    loss = relative_completion_loss(positive, failed, [0, 1])
    assert loss < relative_completion_loss(failed, positive, [0, 1])
    bias = torch.tensor([[1., 8., 1.]])
    torch.testing.assert_close(loss, relative_completion_loss(positive + bias, failed + bias, [0, 1]))
    loss.backward()
    assert positive.grad[0, 1] < 0 and failed.grad[0, 1] > 0
    assert positive.grad[0, 2] == failed.grad[0, 2] == 0


def test_only_aligned_stalled_training_pairs(tmp_path):
    split = tmp_path / 'split.json'
    split.write_text(json.dumps({'train': ['abc'], 'test': ['def']}))
    route = tmp_path / 'abc' / '5'
    route.mkdir(parents=True)
    example = dict(scene_id='abc', route_id='5', steps=[
        dict(image='frames/abc/5/000000.png', target='NEXT Exit.', outcome='stop'),
        dict(image='frames/abc/5/000001.png', target='NEXT Turn right.', outcome='stop'),
        dict(image='frames/abc/5/000002.png', target='DONE')])
    episodes = tmp_path / 'episodes.jsonl'
    episodes.write_text('\n' + json.dumps(example))
    np.savez(route / 'state.npz', poses=np.array([[0, 0, 0], [1, 0, 0], [1, 2, 0]]))
    assert stalled_images(episodes, tmp_path, split) == {(2, 2): tmp_path / 'frames/abc/5/000001.png'}
    assert not stalled_images(episodes, tmp_path, split, min_displacement_m=2.1)
    example['scene_id'] = 'def'
    episodes.write_text(json.dumps(example))
    with pytest.raises(ValueError, match='training scene'):
        stalled_images(episodes, tmp_path, split)
