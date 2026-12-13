import numpy as np
import pytest

from internnav.model.utils.landmark_memory import age_weights, improve_selection
from scripts.eval.probe_memory_age import new_bank, quality, retrieve


def test_revisit_is_not_retrieval_of_the_original_view():
    poses = np.zeros((70, 3))
    thumbs = np.zeros((70, 4))
    measured = quality(poses, [65, 66, 67, 68, 69], thumbs)
    assert measured['age64/any_nominal'] == measured['age1/matched_nominal'] == 1.
    assert measured['age64/matched_nominal'] == 0.
    assert measured['age64/matched_l1'] == 1.
    assert quality(poses, [6], thumbs)['age64/matched_nominal'] == 1.
    assert quality(poses, [7], thumbs)['age64/matched_nominal'] == 0.
    assert quality(poses, [], thumbs)['age1/matched_l1'] == 1.
    with pytest.raises(ValueError):
        quality(poses, [70])


def test_reward_weights_and_no_decline():
    base = np.array([1., 2., 3., 4.])
    scores = np.ones((4, 4))
    w, m = age_weights(base, scores, [70, 64, 32, 31])
    assert sum(w) == pytest.approx(1.)
    assert w[:4].sum() == pytest.approx(.5) and w[4:7].sum() == pytest.approx(.25)
    np.testing.assert_equal(m[-1], [1., 1., 0., 0.])
    assert w @ m[:, 3] == pytest.approx(.5)
    plain, mat = age_weights(base, scores, [8, 4, 2, 1])
    assert np.allclose(mat, scores) and np.allclose(plain, base/base.sum())
    rng = np.random.default_rng(12)
    for _ in range(20):
        matrix = rng.uniform(size=(40, 24))
        weights = rng.uniform(size=40)
        old = [0, 23, 16, 12, 3]
        new = improve_selection(weights, matrix, old, 2)
        assert len(set(new)) == 5 and old[:2] == new[:2]
        assert weights @ matrix[:, new].max(1) >= weights @ matrix[:, old].max(1)-1.e-12


@pytest.mark.parametrize('mode', ('coverage_refine', 'coverage_age', 'coverage_guard'))
def test_boundary_reservation_and_downward_frames(mode):
    bank = new_bank(mode)
    for i in range(118):
        if i % 3 == 0:
            bank.capture(None, look_down=True)
        now = bank.capture(None, pose=(i/30., 0., 0.))
        if i == 75:
            bank.subtask_boundary()
    anchor = bank.capture(None, look_down=True)
    bank.set_anchor(anchor)
    now = bank.capture(None, pose=None)
    ids = [v.frame_id for v in bank.select(now, 5)]
    assert anchor.frame_id in ids and ids == sorted(set(ids)) and len(ids) == 5
    assert bank.landmarks.boundaries[-1] in ids and now.frame_id not in ids
    bank.reserve(now, 5)
    for _ in range(70):
        bank.capture(None, pose=None)
    assert [v.frame_id for v in bank.select(now, 5)] == ids


def test_no_future_pose_and_image():
    poses = np.column_stack([np.arange(75)/10., np.zeros((75, 2))])
    pixels = np.zeros((75, 6, 8, 3), dtype=np.uint8)
    short, _ = retrieve(pixels[:67], poses[:67], 'clean')
    poses[67:] += 20.
    pixels[67:] = 255
    longer, _ = retrieve(pixels, poses, 'clean')
    assert short == longer[:len(short)]


def test_age_on_actual_queries_excludes_young_and_tilted():
    from scripts.eval.analyze_visual_history import age_recall
    poses = np.zeros((70, 3))
    early = age_recall(poses, [6, 69], [69], 64)
    assert early['age64_selected'] == 1 and early['age64_available'] == 1.
    assert early['age64_matched'] == 1. and early['age64_upright'] == 0.
    late = age_recall(poses, [7, 69], [69], 64)
    assert late['age64_matched'] == 0. and late['age64_any'] == 1.


def test_guard_matches_all_subsets_and_preserves_proxy():
    from itertools import combinations
    from internnav.model.utils.guarded_selection import guarded_selection
    rng = np.random.default_rng(552)
    for _ in range(25):
        base = rng.uniform(.1, 3., size=10)
        score = rng.uniform(size=(10, 10))
        w, ages = age_weights(base, score, list(range(97, 0, -10)))
        fixed = [9, 0]
        current = fixed+[2, 3, 4]
        chosen = guarded_selection(base, score, w, ages, current, 2)
        legal = [fixed+list(c) for c in combinations(range(1, 9), 3)]

        def all_views(cols):
            return base @ score[:, cols].max(axis=1)

        feasible = [v for v in legal if all_views(v) >= all_views(current)-1.e-12]
        expected = max(feasible, key=lambda v: (w @ ages[:, v].max(1), all_views(v)))
        assert chosen == expected
    # A fully tied score returns the chronologically earliest available free set.
    score = np.ones_like(score)
    assert guarded_selection(base, score, base, score, current, 2) == fixed+[1, 2, 3]
