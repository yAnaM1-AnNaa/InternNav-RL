import json

import numpy as np
import pytest
import torch

from internnav.model.utils.direct_stepp import DirectSTEPP, load_direct_stepp
from internnav.model.utils.trajectory_selection import PatchHead
from scripts.dataset_converters.iros_routes import file_digest
from scripts.eval.direct_stepp import _dev_threshold, evaluate


def _zeroed(module):
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.zero_()
    return module


def test_released_namespace_loads_strictly_and_direct_mse_is_clipped(tmp_path):
    checkpoint = tmp_path / 'stepp.pth'
    state = _zeroed(DirectSTEPP()).state_dict()
    assert tuple(state['model.0.weight'].shape) == (256, 384)
    assert tuple(state['model.14.weight'].shape) == (384, 256)
    torch.save(state, checkpoint)
    scorer = load_direct_stepp(checkpoint)
    assert not scorer.training and all(not p.requires_grad for p in scorer.parameters())
    tokens = torch.ones((2, 3, 384), dtype=torch.bfloat16)
    tokens[:, 0] = 0
    tokens[:, 2] = 4
    with torch.autocast('cpu', dtype=torch.bfloat16):
        scores = scorer(tokens)
    assert scores.shape == (2, 3, 1) and scores.dtype == torch.float32
    torch.testing.assert_close(scores[:, :, 0], torch.tensor([[0.0, 0.1, 1.0]]).expand(2, -1))
    torch.testing.assert_close(scorer(tokens[0]), scores[0])
    with pytest.raises(ValueError, match='Expected floating patch tokens'):
        scorer(torch.zeros((2, 3, 16)))
    del state['model.14.bias']
    torch.save(state, checkpoint)
    with pytest.raises(RuntimeError, match='Missing key'):
        load_direct_stepp(checkpoint)


def _write_shard(path, scene, teacher, prediction, sha256):
    costs = np.full((1, 16, 16), np.nan, dtype=np.float32)
    costs.ravel()[: len(teacher)] = teacher
    tokens = np.full((1, 256, 384), 4.0, dtype=np.float32)
    tokens[0, : len(prediction)] = np.sqrt(10 * np.array(prediction))[:, None]
    np.savez(
        path,
        tokens=tokens,
        costs=costs,
        valid=np.isfinite(costs),
        scenes=[scene],
        provenance=json.dumps({'extraction': {'stepp_sha256': sha256}}),
    )


def test_cpu_eval_uses_same_valid_patches_and_dev_only_threshold(tmp_path):
    stepp, head = tmp_path / 'stepp.pth', tmp_path / 'head.pt'
    torch.save(_zeroed(DirectSTEPP()).state_dict(), stepp)
    torch.save(
        dict(
            model='PatchHead', token_dim=384, grid=(16, 16), hidden_dim=2, state_dict=_zeroed(PatchHead(2)).state_dict()
        ),
        head,
    )
    sha256 = file_digest(stepp)
    dev, test = tmp_path / 'dev.npz', tmp_path / 'test.npz'
    _write_shard(dev, 'DevRoom', [0.1, 0.7, 0.8, 0.2], [0.05, 0.2, 0.3, 0.1], sha256)
    _write_shard(test, 'TestRoom', [0.1, 0.8, 0.7, 0.2], [0.1, 0.3, 0.4, 0.18], sha256)
    report = evaluate([dev], [test], stepp, head, batch_size=1)
    assert report['dev_balanced_thresholds']['direct_stepp'] == pytest.approx(0.15)
    assert report['dev_balanced_thresholds']['trained_patch_head'] == 0.5
    assert report['dev']['overall']['direct_stepp']['dev_balanced']['balanced_accuracy'] == 1.0
    summary = report['test']['overall']
    direct, learned = summary['direct_stepp'], summary['trained_patch_head']
    assert summary['valid_teacher_patches'] == 4
    assert summary['teacher_positive_patches'] == summary['teacher_negative_patches'] == 2
    assert direct['mae'] == pytest.approx(0.205)
    assert direct['spearman'] == pytest.approx(0.8)
    assert direct['auroc'] == 1.0
    assert direct['fixed_0_5']['false_negative_rate'] == 1.0
    assert direct['dev_balanced']['false_positive_rate'] == 0.5
    assert direct['dev_balanced']['false_negative_rate'] == 0.0
    assert learned['auroc'] == 0.5 and learned['spearman'] is None
    assert learned['fixed_0_5']['false_positive_rate'] == 1.0
    assert report['test']['scenes']['TestRoom'] == summary
    json.dumps(report, allow_nan=False)

    _write_shard(test, 'DevRoom', [0.1], [0.25], sha256)
    with pytest.raises(ValueError, match='disjoint scenes'):
        evaluate([dev], [test], stepp, head)
    _write_shard(test, 'TestRoom', [0.1], [0.25], 'a' * 64)
    with pytest.raises(ValueError, match='does not match teacher shard'):
        evaluate([dev], [test], stepp, head)


def test_dev_calibration_reports_undefined_without_both_proxy_classes():
    assert _dev_threshold(np.array([0.1, 0.2], dtype=np.float32), np.array([True, True])) is None


def test_direct_backend_needs_explicit_threshold_and_scores_current_tokens(tmp_path):
    from internnav.model.utils.trajectory_selection import TrajectorySelector

    torch.save(_zeroed(DirectSTEPP()).state_dict(), tmp_path / 'fixed.pth')
    config = dict(head_type='stepp_reconstruction', head='fixed.pth', radius_m=.2,
                  max_unknown_fraction=.25, horizon_m=1.5, ground_to_patch=np.eye(3).tolist())
    with pytest.raises(ValueError, match='threshold'):
        TrajectorySelector.from_settings({'risk': config}, 'cpu', base_dir=tmp_path)
    config['threshold'] = .5
    selector = TrajectorySelector.from_settings({'risk': config}, 'cpu', base_dir=tmp_path)
    grid = selector.predict_grid(torch.ones(256, 384))
    assert grid.shape == (16, 16) and np.allclose(grid, .1)
    with pytest.raises(ValueError, match='head_type'):
        TrajectorySelector.from_settings({'risk': dict(config, head_type='typo')}, 'cpu', base_dir=tmp_path)
