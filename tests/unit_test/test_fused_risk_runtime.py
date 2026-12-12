import hashlib
import json

import numpy as np
import pytest
import torch

from internnav.model.utils.direct_stepp import DirectSTEPP
from internnav.model.utils.risk_calibration import fusion_score
from internnav.model.utils.trajectory_selection import PatchHead, TrajectorySelector


def test_runtime_matches_frozen_development_calibration_and_checks_identity(tmp_path):
    patch, direct = PatchHead(16), DirectSTEPP()
    torch.save(dict(model='PatchHead', token_dim=384, grid=[16, 16], hidden_dim=16,
                    threshold=.42, state_dict=patch.state_dict()), tmp_path / 'new.pt')
    torch.save(direct.state_dict(), tmp_path / 'orig.pt')
    names = dict(student='new.pt', direct_stepp='orig.pt')
    sha = {k: hashlib.sha256((tmp_path / v).read_bytes()).hexdigest() for k, v in names.items()}
    ground = [[.0, .05, .1, .3, .56], [.02, .1, .21, .45, .63]]
    table = dict(schema_version=1, decision_operator='>', development_scenes=['dev1'],
                 checkpoint_sha256=sha, target_ground_false_block_rate=.05, development_ground_patches=5,
                 stratum=dict(mode='current_plus_history', tolerance_m=.2),
                 thresholds=dict(student=.5, direct_stepp=.6, teacher=.7, fused=.75),
                 fusion=dict(method='geometric_mean_upper_tail', student_ground_sorted=ground[0],
                             direct_stepp_ground_sorted=ground[1]))
    path = tmp_path / 'calibration.json'
    path.write_text(json.dumps(table))
    config = dict(head='new.pt', head_type='calibrated_fusion', direct_head='orig.pt',
                  calibration=path.name, radius_m=.2, max_unknown_fraction=.25,
                  horizon_m=1.5, ground_to_patch=np.eye(3).tolist())
    load = lambda: TrajectorySelector.from_settings({'risk': config}, 'cpu', base_dir=tmp_path)
    selector = load()
    with torch.inference_mode():
        tokens = torch.randn(256, 384)
        expected = fusion_score(patch(tokens).numpy(), direct(tokens).numpy(), *ground)
        np.testing.assert_array_equal(selector.predict_grid(tokens), expected.reshape(16, 16))
        tokens[0] = torch.nan
        assert not np.isfinite(selector.predict_grid(tokens)).all()
    assert not selector.risk.rejects(.75) and selector.risk.rejects(.751)
    config['threshold'] = .8
    with pytest.raises(ValueError, match='calibration threshold'):
        load()
    del config['threshold']
    sha['student'] = '0' * 64
    path.write_text(json.dumps(table))
    with pytest.raises(ValueError, match='Wrong checkpoint'):
        load()
