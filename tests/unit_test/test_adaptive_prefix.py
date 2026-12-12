"""Regressions for motion-aware mean-path fusion and matched replay."""

from pathlib import Path

import numpy as np
import pytest

from internnav.model.utils.adaptive_prefix import (
    AdaptivePrefix,
    AdaptivePrefixConfig,
    _arc,
    _bearing_difference,
    _limit_bearing,
    _station_bearing,
)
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


def test_command_block_matches_the_emitted_controller_and_rejects_bad_sizes():
    import torch
    from internnav.model.utils.adaptive_prefix import command_block
    from internnav.model.utils.vln_utils import traj_to_actions
    rng = np.random.default_rng(9)
    curves = [_path(np.deg2rad(7.5 + delta)) for delta in (-1e-5, 0., 1e-5)]
    curves += [np.zeros((33, 2)), _path(0.) * .125]
    for _ in range(40):
        steps = rng.normal([.03, 0.], [.02, .03], size=(32, 2))
        curves.append(np.vstack([np.zeros(2), steps.cumsum(axis=0)]))
    for path in curves:
        delta = torch.zeros(1, 32, 3)
        delta[0, :, :2] = torch.tensor(4*np.diff(path, axis=0))
        actual = traj_to_actions(delta)
        for count in range(1, 5):
            assert command_block(path, count) == actual[:count]
    for bad in (True, .5, 5, -1):
        with pytest.raises(ValueError):
            AdaptivePrefixConfig(preserve_actions=bad)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_batched_dispersion_matches_interpolation_at_repeated_and_short_stations(dtype):
    from internnav.model.utils.adaptive_prefix import _sample, _spread
    rng = np.random.default_rng(19)
    paths = rng.normal(0., .02, (32, 33, 2)).astype(dtype)
    paths[:, 0] = 0.
    paths[:12, 10:15] = 0.
    paths[12] = 0.
    paths[13:16, 5:] = 0.
    paths = paths.cumsum(axis=1)
    paths[0, 7] = np.nan
    paths[1, 0] = 1.
    stations = np.array([0., _arc(paths[2])[10], .54, .81, 9.])
    samples = np.stack([_sample(path, _arc(path), stations) for path in paths[2:]])
    expected = np.median(np.linalg.norm(samples - np.median(samples, axis=0), axis=-1), axis=0)
    np.testing.assert_array_equal(_spread(paths, stations), expected)
    np.testing.assert_array_equal(_spread(paths[:3], stations), np.zeros_like(stations))


def test_preserve_motion_block_roundtrips_through_the_online_selector(tmp_path):
    from scripts.eval.exported_actions import evaluate
    _recording(tmp_path, 'a', '1')
    _recording(tmp_path, 'b', '2', offset=.3)
    result = evaluate(tmp_path)
    assert result['counts']['frames'] == result['counts']['common'] == 10
    assert result['counts']['block_block_change'] == 0
    assert result['summary']['prefix_m']['scenes'] == 2
    assert not any(result['rejected'].values())


def test_offset_comparison_keeps_the_original_cohort_and_breaks_at_gaps(tmp_path):
    from scripts.eval.collect_vln_reports import motion_ablation
    from scripts.eval.exported_actions import RESTORATION, _strata, evaluate
    _recording(tmp_path, 'a', '1')
    _recording(tmp_path, 'b', '2', offset=.1)
    baseline = evaluate(tmp_path)
    result = evaluate(tmp_path, RESTORATION, stratify=True)
    assert set(result['variants']) == {'center', 'block', 'recenter', 'half'}
    assert result['counts']['adjacent'] == 6
    for name in ('prefix_m', 'expert_m'):
        assert result['summary'][name]['comparisons']['block_minus_center'] == (
            baseline['summary'][name]['comparisons']['block_minus_center'])
    for row in result['routes']:
        assert row['n'].get('prefix_fresh_m', 0) == 0  # Only plan change is across a gap.
        assert row['n']['prefix_reused_m'] == row['n']['prefix_m']
        assert row['n']['prefix_turn_m'] + row['n']['prefix_straight_m'] == row['n']['prefix_m']
    first, second = np.deg2rad([0, 0, 179]), np.deg2rad([0, 0, -179])
    assert _strata(first, second, [0, 1], 1) == ['straight', 'fresh']
    assert _strata(first, second, None, 1) == ['straight']
    assert _strata(None, second, None, 0) == ()
    aggregate = motion_ablation(result, 10)
    assert 'recenter_minus_block' in aggregate['summary']['prefix_m']['comparisons']
    with pytest.raises(ValueError, match='Incomplete replay'):
        motion_ablation(result, 9)
    result['counts']['half_block_change'] = 1
    with pytest.raises(ValueError, match='Action mismatch'):
        motion_ablation(result, 10)


def test_advancing_and_rotating_reprojects_the_same_world_path():
    first_pose = np.array([2.0, -1.0, np.pi / 3])
    world = _path() @ _rotation(first_pose[2]).T + first_pose[:2]
    second_pose = np.r_[world[2], first_pose[2] + 0.12]
    second = _path(-0.12)
    adaptive = AdaptivePrefix()
    adaptive.choose(_path()[None], first_pose)
    np.testing.assert_allclose(adaptive.choose(second[None], second_pose), second, atol=1e-12)


def test_plan_handoff_uses_source_ids_and_keeps_last_emitted_center():
    from scripts.eval.exported_actions import HANDOFF
    pose = np.zeros(3)
    selector = TrajectorySelector.from_settings(dict(adaptive_prefix=HANDOFF['handoff']), 'cpu')
    prefix = AdaptivePrefix(AdaptivePrefixConfig(**HANDOFF['handoff']))
    assert selector.needs_plan_source
    for index, (source, angle) in enumerate(((0, .08), (0, 0.), (2, -.05), (2, 0.))):
        path = _path(angle)
        chosen = selector.choose(path[None], pose, plan_source=np.int64(source))
        other = prefix.choose(path[None], pose, plan_source=source)
        np.testing.assert_allclose(chosen, other, atol=1e-12)
        assert selector.stats['source_gain'] == int(index == 2)
        if index == 2:
            assert not np.array_equal(chosen, path)
            assert np.all(chosen[:, 1] <= 0.)
        else:
            np.testing.assert_array_equal(chosen, path)
    selector.block('rejected')
    assert selector.previous_source is None
    np.testing.assert_array_equal(selector.choose(path[None], pose, plan_source=3), path)
    selector.reset()
    assert selector.previous_source is None
    for invalid in (None, -1, .5, True):
        with pytest.raises(ValueError, match='plan source'):
            selector.choose(path[None], pose, plan_source=invalid)
    for invalid in (True, -.01, 1.1, float('nan')):
        with pytest.raises(ValueError):
            AdaptivePrefixConfig(reuse_gain=invalid)


def test_handoff_window_delays_the_gate_without_delaying_the_new_prediction():
    from dataclasses import replace
    from scripts.eval.handoff_window import assess, emit
    from scripts.eval.moving_replay import Recording
    poses = np.zeros((4, 3))
    deltas = np.zeros((4, 32, 32, 3), dtype=np.float32)
    for frame, yaw in zip(deltas, (0., .05, -.05, .01)):
        frame[..., :2] = np.diff(_path(yaw), axis=0) * 4
    ids = np.array([0, 1, 1, 1])
    paths = emit(deltas, poses, ids)
    for i, row in enumerate(paths):
        assert np.array_equal(row[0], row[1]) == (i != 2)
        assert np.array_equal(row[0], row[2]) == (i != 1)
    expert = np.column_stack([np.arange(16)*.1, np.zeros((16, 2))])
    rec = Recording('x', 'y', deltas, poses, np.arange(4), expert, sensor_stride=1, plan_sources=ids)
    counts, values = assess(rec)
    assert counts['matched'] == counts['now_edits'] == counts['late_edits'] == 1
    np.testing.assert_allclose(values[5], values[:3].mean(axis=0))
    np.testing.assert_allclose(values[6], values[3:5].mean(axis=0))
    assert assess(replace(rec, indices=np.array([0, 1, 3, 4])))[0]['incomplete'] == 1
    assert assess(replace(rec, expert_poses=expert[:4]))[0]['short'] == 1
    assert assess(replace(rec, plan_sources=np.array([0, 1, 1, 3])))[1] is None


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


def test_bearing_limit_scales_the_whole_correction_and_checks_final_step_lengths():
    pose = np.zeros(3)
    mean = _path(0.3)

    def choose(limit, max_step=0.5):
        adaptive = AdaptivePrefix(AdaptivePrefixConfig(bearing_limit_deg=limit), max_step_m=max_step)
        adaptive.choose(_path()[None], pose)
        return adaptive.choose(mean[None], pose)

    unlimited = choose(None)
    capped = choose(1.0)
    reference = _station_bearing(mean, _arc(mean))
    assert _bearing_difference(unlimited, reference) > 1.0
    assert 0.0 < _bearing_difference(capped, reference) <= 1.0
    scale = (capped[5, 1] - mean[5, 1]) / (unlimited[5, 1] - mean[5, 1])
    assert 0.0 < scale < 1.0
    np.testing.assert_allclose(capped, mean + scale * (unlimited - mean), atol=1e-12)
    np.testing.assert_array_equal(choose(180), unlimited)
    np.testing.assert_array_equal(choose(1.0, max_step=0.001), mean)


def test_bearing_retry_resamples_arc_station_and_stops_after_bounded_attempts():
    mean = np.array([[0.0, 0.0], [0.6, 0.0]])
    blend = np.array([[0.0, 0.0], [2.0, 2.0]])
    distance = _arc(mean)
    correction = blend - mean
    ratio = 1.0 / _bearing_difference(blend, 0.0)
    first_trial = mean + ratio * correction
    assert _bearing_difference(first_trial, 0.0) > 1.0
    capped = _limit_bearing(mean, distance, correction, blend, 1.0)
    assert 0.0 < _bearing_difference(capped, 0.0) <= 1.0
    severe = np.array([[0.0, 0.0], [20.0, 20.0]])
    np.testing.assert_array_equal(_limit_bearing(mean, distance, severe - mean, severe, 1.0), mean)


def test_bearing_limit_retains_mean_if_station_is_short_or_degenerate():
    valid = _path()
    short = _path(0.25) * 0.25
    stationary_at_station = np.array([[0.0, 0.0], [0.25, 0.0], [0.0, 0.0]])
    short = np.array([short[0], short[16], short[-1]])
    full = np.array([valid[0], valid[16], valid[-1]])
    for mean, blend in ((short, full), (full, short), (stationary_at_station, full), (full, stationary_at_station)):
        np.testing.assert_array_equal(_limit_bearing(mean, _arc(mean), blend - mean, blend, 1.0), mean)
    a = _path(np.deg2rad(179))
    b = _path(np.deg2rad(-179))
    assert _bearing_difference(b, _station_bearing(a, _arc(a))) == pytest.approx(2.0)


@pytest.mark.parametrize("limit", [-1, 181, np.nan, np.inf])
def test_bearing_limit_rejects_invalid_values(limit):
    with pytest.raises(ValueError, match="bearing_limit_deg"):
        AdaptivePrefixConfig(bearing_limit_deg=limit)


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
