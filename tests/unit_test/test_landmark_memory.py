"""Selection must be bounded, chronological, causal and robust to absent odometry."""
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from internnav.model.utils.landmark_memory import LandmarkMemory
from internnav.model.utils.visual_history import VisualHistory
from scripts.eval.probe_landmarks import probe, summarize


@pytest.fixture(params=['landmark', 'coverage', 'coverage_start', 'coverage_refine', 'coverage_age', 'coverage_guard'])
def memory(monkeypatch, request):
    monkeypatch.setenv('INTERNVL_VISUAL_HISTORY_MODE', request.param)
    return VisualHistory()


def test_bounded_history_preserves_boundary_and_anchor(memory):
    rgb = Image.new('RGB', (10, 10))
    for i in range(120):
        memory.capture(rgb, pose=(i, 0., 0.))
        if i in (10, 25, 40, 55, 70):
            memory.subtask_boundary()
            memory.subtask_boundary()
    anchor = memory.capture(rgb, look_down=True)
    memory.set_anchor(anchor)
    for i in range(120, 505):
        item = memory.capture(rgb, pose=(i, 0., np.pi))
    selected = memory.select(item, 12)
    keys = [x.frame_id for x in selected]
    assert sorted(set(keys)) == keys
    assert len(keys) == 5 and 70 in keys and item.frame_id-1 in keys
    assert anchor.frame_id in keys and item.frame_id not in keys
    assert len(memory.landmarks.views) == 24 and sum(memory.landmarks.mass) == 505
    assert len(memory._recent) == 2 and not memory._archive
    assert memory.landmarks.boundaries == [40, 55, 70]
    assert memory.select(item, 0) == [anchor]
    memory.subtask_boundary()
    assert memory.anchor is None and memory.landmarks.boundaries[-1] == item.frame_id


def test_snapshot_ignores_late_observations_and_evictions(memory):
    for i in range(82):
        frame = memory.capture(None, pose=(i/20, -i/20, 0))
    expected = [f.frame_id for f in memory.select(frame, 5)]
    memory.reserve(frame, 5)
    for i in range(200):
        memory.capture(None, pose=(20+i/10, 0., 1.2))
    assert [f.frame_id for f in memory.select(frame, 5)] == expected
    assert memory._reservation is None


def test_start_is_available_without_overriding_the_current_waypoint(monkeypatch):
    monkeypatch.setenv('INTERNVL_VISUAL_HISTORY_MODE', 'coverage_start')
    h = VisualHistory()
    for i in range(500):
        current = h.capture(None, pose=(i/20, 0., 0.))
    assert h.select(current, 5)[0].frame_id == 0
    anchor = h.capture(None, look_down=True)
    h.set_anchor(anchor)
    for i in range(100):
        current = h.capture(None, pose=(i/20, 0., 0.))
    assert anchor in h.select(current, 5)
    h.subtask_boundary()
    current = h.capture(None)
    assert h.select(current, 5)[0].frame_id == 0


def test_anchor_release_empty_history_bad_pose_and_wrap(memory):
    memory.subtask_boundary()
    down = memory.capture(None, look_down=True)
    assert memory.select(down, 5) == []
    memory.set_anchor(down)
    for pose in (None, (1.,), object(), [0, 0, np.nan], (0, 0, 0)):
        current = memory.capture(None, pose=pose)
    assert [f.frame_id for f in memory.select(current, 5)] == list(range(5))
    assert [f.frame_id for f in memory.select(current, 0)] == [0]
    assert not memory.landmarks.views[3].usable_pose
    assert memory.landmarks.views[4].usable_pose
    assert memory.select(replace(current, frame_id=0), 5) == []


def test_capacity_and_probe():
    with pytest.raises(ValueError):
        LandmarkMemory(5)
    rgb = np.full((54, 6, 6, 3), 1, dtype=np.uint8)
    poses = np.zeros((len(rgb), 3))
    poses[::2, 2] = 2*np.pi
    result = probe(rgb, poses, {5, 14}, stride=5, mode='coverage')
    assert result['final_stored']['coverage'] == 24
    for sample in result['probes']:
        assert sample['coverage']['last_boundary'] == 1
        assert sample['coverage']['pose_coverage'] == 1
        assert sample['coverage']['nearest_l1'] == 0
    stats = summarize([dict(scene='a', **result)], mode='coverage')
    assert stats['last_boundary']['coverage'] == 1
    with pytest.raises(ValueError):
        probe(rgb[:-1], poses, set())


def test_unlabeled_history_recall_uses_no_future_and_requires_an_eligible_age():
    from scripts.eval.probe_old_views import retrieve, summarize as aggregate
    rgb = np.zeros((73, 5, 5, 3), dtype=np.uint8)
    poses = np.zeros((len(rgb), 3))
    rows = retrieve(rgb, poses)
    assert 'age64/nominal' not in rows[0]['bounded']
    assert rows[-1]['bounded_anchor']['oldest'] == 72
    assert rows[-1]['coverage_anchor']['age64/strict'] == 1.
    assert rows[-1]['coverage']['age32/l1'] == 0.
    rgb[-1] = 255
    assert rows[:-1] == retrieve(rgb, poses)[:-1]
    scores = aggregate([dict(scene='a', probes=rows), dict(scene='b', probes=rows)])
    assert scores['coverage']['age64/nominal']['probes'] == 4
    assert scores['coverage_anchor']['age1/loose']['ci95'] == [0., 0.]
    with pytest.raises(ValueError):
        retrieve(rgb[:-1], poses)


def test_drift_integration_is_causal_and_rigid_step_lengths_are_unchanged():
    import math
    from scripts.eval.probe_memory_drift import integrate
    poses = np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.], [2., 0., math.pi]])
    result = integrate(poses, 90)
    np.testing.assert_allclose(result, [[0., 0., 0.], [1., 0., math.pi/2],
                                        [1., 1., math.pi], [1., 1., math.tau]], atol=1e-12)
    np.testing.assert_array_equal(result[:3], integrate(poses[:3], 90))
    np.testing.assert_array_equal(integrate(poses, 0), poses)
    assert integrate(poses, None) == [None]*4
    with pytest.raises(ValueError):
        integrate(poses[:, :2], -2)


def test_drift_scores_reference_positions_and_counts_each_probe_once():
    from scripts.eval.probe_memory_drift import aggregate, retrieve
    from scripts.eval.probe_old_views import retrieve as previous
    rng = np.random.default_rng(19)
    frames = rng.integers(0, 256, size=(73, 12, 16, 3), dtype=np.uint8)
    poses = np.column_stack([np.arange(73)*.1, np.zeros(73), np.arange(73)*.05])
    rows = retrieve(frames, poses)
    earlier = previous(frames, poses, candidate='coverage_start')
    for field, item in rows.items():
        for i, tag in enumerate(('bounded', 'coverage_start')):
            expected = np.mean([v[tag][field] for v in earlier if field in v[tag]])
            assert item['means'][i] == pytest.approx(expected, abs=1e-7)
    scores = aggregate([dict(scene='x', metrics=rows), dict(scene='y', metrics=rows)])
    assert scores['age64/nominal']['probes'] == 4
    assert scores['age64/nominal']['scenes'] == 2
    assert rows['age64/nominal']['count'] == 2
