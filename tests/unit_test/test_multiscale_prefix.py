import numpy as np
import pytest

from scripts.eval.multiscale_prefix import evaluate


def test_single_stream_and_interrupted_sequences(tmp_path):
    poses = np.column_stack((np.arange(40)*.1, np.zeros((40, 2))))
    frames = np.array([0, 1, 2, 6, 7])
    deltas = np.zeros((len(frames), 32, 32, 3), dtype=np.float32)
    deltas[:, :, :, 0] = .2
    np.savez(tmp_path/'a_2.npz', scene_id='a', route_id='2', poses=poses[frames],
             expert_poses=poses, indices=frames, deltas=deltas, sensor_stride=1)
    result = evaluate(tmp_path)
    for metric in ('0.25/prefix_m', '0.5/prefix_m', '1/prefix_m'):
        item = result['summary'][metric]
        assert item['matched'] == 3 and item['eligible'] == 3
        assert all(abs(v) < 1e-6 for v in item['means'].values())
    assert result['summary']['first_turn_change']['means']['limited_turn'] == 0
    assert '0.5/turn_deg' not in result['summary']
    with pytest.raises(ValueError):
        evaluate(tmp_path, horizons=[.5, .5])
