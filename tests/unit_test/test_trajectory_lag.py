"""CPU tests for paired geometric turn-response evaluation."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts.eval.moving_replay import _arc
from scripts.eval.trajectory_lag import METHODS, _heading, _score, compare


def _expert(heading=0.0, length=12):
    heading = np.deg2rad(heading)
    poses = np.zeros((length, 3))
    poses[:, :2] = np.arange(length)[:, None] * 0.1 * np.array([np.cos(heading), np.sin(heading)])
    return poses


def _write(directory, expert, indices, angles, *, scene="scene", route="1", sources=None, short=()):
    directory.mkdir(exist_ok=True)
    path = directory / f"{scene}-{route}.npz"
    indices = np.asarray(indices)
    radians = np.deg2rad(np.asarray(angles))
    deltas = np.zeros((len(indices), 32, 32, 3), dtype=np.float32)
    deltas[..., 0] = 0.2 * np.cos(radians)[:, None, None]
    deltas[..., 1] = 0.2 * np.sin(radians)[:, None, None]
    for index in short:
        deltas[indices == index] *= 0.15
    meta = {} if sources is None else {"plan_sources": np.asarray(sources)}
    np.savez(path, scene_id=scene, route_id=route, expert_poses=expert, poses=expert[indices],
             indices=indices, deltas=deltas, sensor_stride=1, **meta)
    return path


def test_heading_uses_chord_at_arc_station_and_circular_error():
    path = np.array([[0.0, 0.0], [0.25, 0.0], [0.25, 0.3]])
    assert _heading(path, _arc(path), yaw=np.deg2rad(15)) == pytest.approx(30.0)
    np.testing.assert_allclose(_score(np.array([-179.0, -178.0, 176.0]), 179.0, "abs_heading_error_deg"),
                               [2.0, 3.0, 3.0])
    returning = np.array([[0.0, 0.0], [0.25, 0.0], [0.0, 0.0]])
    assert _heading(returning, _arc(returning)) is None


def test_common_heading_support_turn_and_plan_strata(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    expert = _expert(30)
    expert[1, 2] = np.deg2rad(25)
    expert[3, 2] = np.deg2rad(50)
    expert[5, 2] = np.deg2rad(10)
    _write(a, expert, [0, 1, 2, 3, 4, 5, 9], [5, 0, 0, 20, 15, 0, 0], sources=[0, 0, 0, 3, 3, 5, 9])
    _write(b, expert, [0, 1, 3, 4, 5, 6, 9], [-20, 5, -20, 30, 20, 20, 0],
           sources=[0, 0, 3, 4, 4, 6, 9], short=[4])
    report = compare(a, b, bootstrap_replicates=0)
    strata = report["strata"]
    assert strata["all"]["common_frames"] == 6
    assert strata["all"]["reference_heading_frames"] == 5
    assert strata["all"]["abs_heading_error_deg"]["matched_frames"] == 4
    assert strata["turn"]["common_frames"] == 4
    assert strata["turn"]["low_turn_rate"]["matched_frames"] == 3
    assert strata["straight"]["common_frames"] == 1
    assert strata["straight"]["abs_heading_error_deg"]["means"]["a_default_mean"] == pytest.approx(5)
    assert strata["initial"]["common_frames"] == 1
    assert strata["within_plan"]["common_frames"] == 1
    assert strata["replan"]["common_frames"] == 2
    assert strata["boundary_mismatch"]["common_frames"] == 2
    at_replan = strata["turn/replan"]
    assert at_replan["abs_heading_error_deg"]["matched_frames"] == 1
    expected = (40.0, 0.0, 0.0)
    assert tuple(at_replan["abs_heading_error_deg"]["means"].values()) == pytest.approx(expected, abs=1e-5)
    assert at_replan["opposite_direction_rate"]["events"] == dict(zip(METHODS, (1, 0, 0)))
    assert strata["initial"]["low_turn_rate"]["events"] == dict(zip(METHODS, (1, 0, 0)))
    assert strata["initial"]["opposite_direction_rate"]["events"] == dict(zip(METHODS, (0, 1, 1)))
    assert strata["all"]["available_heading_frames"] == dict(zip(METHODS, (5, 4, 4)))
    json.dumps(report, allow_nan=False)


def test_adaptive_preserves_native_history_and_resets_sensor_gaps(tmp_path):
    a, b, b_gap = tmp_path / "a", tmp_path / "b", tmp_path / "b_gap"
    expert = _expert()
    _write(a, expert, [2], [0])
    _write(b, expert, [1, 2], [0, 20])
    _write(b_gap, expert, [0, 2], [0, 20])
    smooth = compare(a, b)["strata"]["straight"]["abs_heading_error_deg"]["means"]
    reset = compare(a, b_gap)["strata"]["straight"]["abs_heading_error_deg"]["means"]
    assert smooth["b_adaptive_prefix"] < smooth["b_default_mean"]
    assert reset["b_default_mean"] == reset["b_adaptive_prefix"]


def test_routes_then_scenes_receive_equal_weights_and_bootstrap_as_pairs(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    expert = _expert()
    for scene, route, angle_a, angle_b in (("a", "1", 20, 0), ("a", "2", 40, 0), ("b", "1", 90, 10)):
        _write(a, expert, [0], [angle_a], scene=scene, route=route)
        _write(b, expert, [0], [angle_b], scene=scene, route=route)
    _write(a, expert, [0], [120], scene="unmatched")
    report = compare(a, b, bootstrap_replicates=100, seed=12)
    stats = report["strata"]["straight"]["abs_heading_error_deg"]
    assert report["only_a_routes"] == [["unmatched", "1"]]
    assert stats["matched_frames"] == stats["matched_routes"] == 3
    assert stats["matched_scenes"] == 2
    assert stats["means"] == pytest.approx(dict(zip(METHODS, (60, 5, 5))))
    delta = stats["paired_differences"]["b_adaptive_prefix_minus_a_default_mean"]
    assert delta["difference"] == pytest.approx(-55)
    assert delta["ci95"] == pytest.approx([-80, -30])


def test_same_input_cli_preserves_all_comparison_fields(tmp_path):
    directory = tmp_path / "recordings"
    _write(directory, _expert(), [0, 1], [0, 20], sources=[0, 0])
    baseline = compare(directory, directory)
    output = tmp_path / "turn_response.json"
    script = Path(__file__).resolve().parents[2] / "scripts" / "eval" / "trajectory_lag.py"
    subprocess.run([sys.executable, str(script), "--a", str(directory), "--b", str(directory),
                    "--bearing-limit-deg", "1", "--output", str(output)], check=True, capture_output=True)
    report = json.loads(output.read_text(encoding="utf-8"))
    assert "bearing_limit_deg" not in baseline
    assert report["bearing_limit_deg"] == 1.0
    stats = report["strata"]["within_plan"]["abs_heading_error_deg"]
    assert stats["matched_frames"] == 1
    assert stats["means"]["a_default_mean"] == stats["means"]["b_default_mean"]
    assert baseline["strata"]["within_plan"]["abs_heading_error_deg"]["means"]["b_adaptive_prefix"] < (
        stats["means"]["b_default_mean"] - 1.0
    )
    assert 0 < stats["means"]["b_default_mean"] - stats["means"]["b_adaptive_prefix"] <= 1.0
