"""Regressions for motion-aware mean-path fusion and matched replay."""

from pathlib import Path

import numpy as np
import pytest

from internnav.model.utils.adaptive_prefix import AdaptivePrefix, AdaptivePrefixConfig
from internnav.model.utils.trajectory_selection import TrajectorySelector, _rotation
from scripts.eval.compare_prefix import _plans, replay
from scripts.eval.moving_replay import _plans as _baseline_plans


def _path(yaw=0.0):
    return np.linspace(0.0, 1.6, 33)[:, None] * np.array([np.cos(yaw), np.sin(yaw)])


def _recording(directory, scene, route, *, indices=(0, 1, 3, 4, 5), interrupt=False, offset=0.0):
    expert = np.column_stack((np.arange(16) * 0.1, np.zeros((16, 2))))
    indices = np.asarray(indices)
    poses = expert[indices].copy()
    poses[:, 2] = np.deg2rad([179, -176, 0, 20, 20])[:len(indices)]
    candidates = np.stack([_path(angle) for angle in offset + np.linspace(-0.3, 0.3, len(indices)) - poses[:, 2]])
    deltas = np.zeros((len(indices), 32, 32, 3), dtype=np.float32)
    deltas[..., :2] = 4.0 * np.diff(candidates, axis=1)[:, None, :, :]
    if interrupt:
        deltas[3, 0, 0, 0] = np.nan
    file = Path(directory) / f"{scene}-{route}.npz"
    np.savez(file, scene_id=scene, route_id=route, deltas=deltas, poses=poses, indices=indices,
             expert_poses=expert, sensor_stride=1, plan_stride=3, plan_sources=(indices // 3) * 3)
    return file


def test_advancing_and_rotating_reprojects_the_same_world_path():
    first_pose = np.array([2.0, -1.0, np.pi / 3])
    world = _path() @ _rotation(first_pose[2]).T + first_pose[:2]
    second_pose = np.r_[world[2], first_pose[2] + 0.12]
    second = _path(-0.12)
    adaptive = AdaptivePrefix()
    adaptive.choose(_path()[None], first_pose)
    np.testing.assert_allclose(adaptive.choose(second[None], second_pose), second, atol=1e-12)


def test_motion_and_turn_reduce_gain_and_tail_stays_at_current_mean():
    mean_path = _path(0.2)
    pose = np.zeros(3)

    def correction(previous_pose, current_pose):
        adaptive = AdaptivePrefix()
        adaptive.choose((_path() @ _rotation(-previous_pose[2]).T)[None], previous_pose)
        mean = mean_path @ _rotation(-current_pose[2]).T
        selected = adaptive.choose(mean[None], current_pose)
        np.testing.assert_array_equal(selected[0], [0.0, 0.0])
        np.testing.assert_array_equal(selected[19:], mean[19:])
        return float(np.linalg.norm(selected[5] - mean[5]))

    stationary = correction(pose, pose)
    moving = correction(pose, np.array([0.2, 0.0, 0.0]))
    turning = correction(pose, np.array([0.0, 0.0, np.pi / 4]))
    assert 0 < turning < moving < stationary


def test_current_candidate_uncertainty_gives_more_weight_to_compatible_prior():
    pose = np.zeros(3)
    mean = _path(0.25)
    shape = np.linspace(0.0, 0.6, len(mean))
    deviation = np.column_stack((np.zeros(len(mean)), shape))

    def correction(candidates):
        adaptive = AdaptivePrefix()
        adaptive.choose(_path()[None], pose)
        return np.linalg.norm(adaptive.choose(candidates, pose, mean=mean)[5] - mean[5])

    assert correction([mean - deviation, mean + deviation]) > correction([mean, mean]) > 0


def test_interrupted_history_matches_a_fresh_selector():
    pose = np.zeros(3)
    adaptive = AdaptivePrefix()
    adaptive.choose(_path()[None], pose)
    current = _path(0.3)[None]
    assert adaptive.choose(np.full_like(current, np.nan), pose) is None
    np.testing.assert_array_equal(adaptive.choose(current, pose), current[0])
    adaptive.reset()
    np.testing.assert_array_equal(adaptive.choose(_path()[None], pose), _path())


def test_replay_matches_baseline_choices_and_stays_causal(tmp_path):
    path = _recording(tmp_path, "a", "first")
    config = TrajectorySelector.from_settings({"continuity": {}}, "cpu")
    with np.load(path, allow_pickle=False) as recording:
        deltas, poses = recording["deltas"], recording["poses"]
    resets = [False, False, True, False, False]
    results = list(_plans(deltas, poses, resets, config, AdaptivePrefixConfig()))
    baseline = list(_baseline_plans(deltas, poses, config, resets))
    for expected, actual in zip(baseline, results):
        for method in ("default_mean", "temporal_mean"):
            np.testing.assert_array_equal(actual[method], expected[method][0])
    shortened = list(_plans(deltas[:4], poses[:4], resets[:4], config, AdaptivePrefixConfig()))
    for expected, actual in zip(results, shortened):
        np.testing.assert_array_equal(actual["adaptive_prefix"], expected["adaptive_prefix"])
    np.testing.assert_array_equal(results[2]["adaptive_prefix"], results[2]["default_mean"])


def test_replay_pairs_intersections_and_bootstraps_by_route_and_scene(tmp_path):
    first = _recording(tmp_path, "a", "first", interrupt=True)
    second = _recording(tmp_path, "a", "second", indices=(0, 1), offset=0.1)
    third = _recording(tmp_path, "b", "third", offset=-0.2)
    report = replay([first, second, third], seed=9, bootstrap_replicates=50)
    assert report == replay([third, second, first], seed=9, bootstrap_replicates=50)
    assert report["route_count"] == 3
    assert report["scene_count"] == 2
    first_route = report["routes"][0]["strata"]
    assert first_route["all"]["joint_prefix_pairs"] == 1
    assert first_route["all"]["joint_expert_frames"] == 4
    assert first_route["turn"]["frames"] == 2
    assert first_route["replan"]["frames"] == 0
    assert first_route["within_plan"]["frames"] == 3
    metric = report["strata"]["all"]["paired_comparisons"]["prefix_error_m"]
    name = "adaptive_prefix_minus_default_mean"
    assert metric["scenes"] == 2
    assert metric["routes"] == 3
    assert len(metric["differences"][name]["ci95"]) == 2
    assert len(metric["route_differences"][name]["ci95"]) == 2
