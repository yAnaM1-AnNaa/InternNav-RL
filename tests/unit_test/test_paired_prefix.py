"""Regressions for prefix comparisons across differently filtered recordings."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts.eval.paired_prefix import CORE_METHODS, MEDOID_METHOD, SAME_DIRECTORY_METHODS, compare


def _write(directory, indices, *, scene="scene", route="route", stride=1, sources=None,
           offset=0.0, timestamps=True, sidecar=False, short_proposals=False):
    directory.mkdir(exist_ok=True)
    indices = np.asarray(indices)
    expert = np.column_stack((np.arange(25) * 0.08, np.zeros((25, 2))))
    expert[:, 2] = np.deg2rad([179] + [-176] * 5 + [-160] * 19)
    poses = expert[indices]
    headings = offset + 0.05 * indices - poses[:, 2]
    deltas = np.zeros((len(indices), 32, 32, 3), dtype=np.float32)
    deltas[..., 0] = 0.2 * np.cos(headings)[:, None, None]
    deltas[..., 1] = 0.2 * np.sin(headings)[:, None, None]
    if short_proposals:
        deltas[:, :20, :, :2] *= 0.1
    fields = {}
    if timestamps:
        fields["timestamps"] = 1695000000.0 + 2.0 * indices
    if sources is not None:
        fields["plan_sources"] = sources
    path = directory / f"{scene}-{route}.npz"
    np.savez(path, scene_id=scene, route_id=route, expert_poses=expert, poses=poses, indices=indices,
             deltas=deltas, sensor_stride=stride, **fields)
    if sidecar:
        path.with_suffix(".json").write_text(
            json.dumps({"events": [{"index": 0, "source_time": 1695000000.0}]}), encoding="utf-8",
        )
    return path


def test_pairs_native_endpoints_and_uses_shared_timed_strata(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _write(a, [0, 1, 2, 3, 5, 6, 7, 8], sources=[0, 0, 0, 1, 1, 6, 6, 6])
    _write(b, [0, 1, 3, 4, 5, 6, 7, 8], sources=[0, 0, 3, 3, 3, 6, 6, 7], offset=0.3)
    report = compare(a, b, bootstrap_replicates=25)
    strata = report["strata"]
    assert strata["all"]["common_frames"] == 7
    assert strata["all"]["common_adjacent_pairs"] == 4
    assert strata["all"]["expert_error_m"]["matched_samples"] == 7
    assert strata["all"]["prefix_error_m"]["matched_samples"] == 4
    assert strata["turn"]["common_adjacent_pairs"] == 2
    assert strata["replan"]["common_adjacent_pairs"] == 1
    assert strata["within_plan"]["common_adjacent_pairs"] == 2
    assert strata["early"]["common_frames"] == 3
    assert strata["early"]["common_adjacent_pairs"] == 1
    assert strata["late"]["common_frames"] == 4
    assert strata["late"]["common_adjacent_pairs"] == 3
    assert tuple(strata["all"]["expert_error_m"]["means"]) == CORE_METHODS
    assert MEDOID_METHOD in strata["all"]["with_medoid"]["expert_error_m"]["means"]
    json.dumps(report, allow_nan=False)


def test_no_pair_when_original_predecessors_disagree(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _write(a, [0, 2, 4, 6], stride=2)
    _write(b, [0, 1, 2, 3, 4, 5, 6])
    overall = compare(a, b)["strata"]["all"]
    assert overall["common_frames"] == 4
    assert overall["common_adjacent_pairs"] == 0
    assert overall["prefix_error_m"]["matched_samples"] == 0
    assert overall["expert_error_m"]["matched_samples"] == 4


def test_same_directory_cli_uses_true_index_zero_time_and_only_two_methods(tmp_path):
    directory = tmp_path / "recordings"
    _write(directory, [3, 4, 5], sidecar=True)
    _write(directory, [3, 4, 5], route="unknown-time", timestamps=False)
    output = tmp_path / "report.json"
    script = Path(__file__).resolve().parents[2] / "scripts" / "eval" / "paired_prefix.py"
    subprocess.run([sys.executable, str(script), "--a", str(directory), "--b", str(directory),
                    "--bearing-limit-deg", "1", "--output", str(output)], check=True, capture_output=True)
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["same_directory"]
    assert report["bearing_limit_deg"] == 1.0
    strata = report["strata"]
    assert strata["all"]["common_frames"] == 6
    assert strata["all"]["frames_with_elapsed_time"] == 3
    assert strata["early"]["common_frames"] == 2
    assert strata["late"]["common_frames"] == 1
    assert tuple(strata["all"]["expert_error_m"]["means"]) == SAME_DIRECTORY_METHODS
    assert "with_medoid" not in strata["all"]


def test_bearing_limit_preserves_baselines_and_native_pair_support(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _write(a, [0, 1, 2])
    target = _write(b, [0, 1, 2])
    with np.load(target, allow_pickle=False) as recording:
        fields = dict(recording)
    directions = 0.35 - fields["poses"][1:, 2]
    fields["deltas"][1:, ..., 0] = 0.2 * np.cos(directions)[:, None, None]
    fields["deltas"][1:, ..., 1] = 0.2 * np.sin(directions)[:, None, None]
    np.savez(target, **fields)
    unlimited = compare(a, b, bootstrap_replicates=0)
    limited = compare(a, b, bootstrap_replicates=0, bearing_limit_deg=1.0)
    assert "bearing_limit_deg" not in unlimited
    assert limited["bearing_limit_deg"] == 1.0
    for name in ("prefix_error_m", "expert_error_m"):
        before = unlimited["strata"]["all"][name]
        after = limited["strata"]["all"][name]
        assert before["matched_samples"] == after["matched_samples"]
        for method in CORE_METHODS[:-1]:
            assert before["means"][method] == after["means"][method]
        assert before["means"]["b_adaptive_prefix"] != after["means"]["b_adaptive_prefix"]


def test_medoid_support_keeps_core_comparisons_and_bootstraps_routes(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for scene in ("a", "b"):
        _write(a, [0, 1, 2], scene=scene)
        _write(b, [0, 1, 2], scene=scene, short_proposals=scene == "a", offset=0.2)
    _write(a, [0, 1], scene="extra")
    report = compare(a, b, bootstrap_replicates=30)
    assert report["only_a_routes"] == [["extra", "route"]]
    overall = report["strata"]["all"]
    comparison = overall["expert_error_m"]
    assert comparison["matched_samples"] == 6
    assert comparison["matched_routes"] == comparison["matched_scenes"] == 2
    key = "b_adaptive_prefix_minus_b_temporal_mean"
    assert comparison["differences"][key]["ci95"] is not None
    assert comparison["route_differences"][key]["ci95"] is not None
    assert overall["with_medoid"]["expert_error_m"]["matched_samples"] == 3


def test_rejects_different_capture_pose_for_identical_route(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _write(a, [0, 1])
    target = _write(b, [0, 1])
    with np.load(target, allow_pickle=False) as recording:
        fields = dict(recording)
    fields["poses"][0, 1] = 0.01
    np.savez(target, **fields)
    with pytest.raises(ValueError, match="different sensor poses"):
        compare(a, b)
