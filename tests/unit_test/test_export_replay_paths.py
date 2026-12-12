"""Regressions for exporting full-timebase trajectory traces."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from scripts.eval.export_replay_paths import export
from scripts.eval.paired_prefix import compare


def _capture():
    poses = np.zeros((18, 3))
    poses[:, 0] = 10.123456 + 0.1 * np.arange(len(poses))
    poses[:, 1] = -5.234567
    poses[:, 2] = np.pi / 2
    return poses


def _npz(directory, indices, *, scene="scene", route="7", headings=None, sources=None, timed=False):
    directory.mkdir(exist_ok=True)
    path = directory / f"{scene}-{route}.npz"
    expert = _capture()
    indices = np.asarray(indices)
    angles = np.zeros(len(indices)) if headings is None else np.asarray(headings)
    angles = angles - expert[indices, 2]
    deltas = np.zeros((len(indices), 32, 32, 3), dtype=np.float32)
    deltas[..., 0] = 0.2 * np.cos(angles)[:, None, None]
    deltas[..., 1] = 0.2 * np.sin(angles)[:, None, None]
    metadata = {}
    if sources is not None:
        metadata["plan_sources"] = sources
    if timed:
        metadata["timestamps"] = 100.0 + 0.17 * indices
    np.savez(path, scene_id=scene, route_id=route, deltas=deltas, poses=expert[indices], indices=indices,
             expert_poses=expert, sensor_stride=1, **metadata)
    return path


def _events(path, events, *, scene="scene", route="7"):
    path.with_suffix(".json").write_text(
        json.dumps({
            "scene_id": scene,
            "route_id": route,
            "instruction": "Must not appear in the export.",
            "events": [{"index": index, "answer": reply, "source_time": time} for index, reply, time in events],
        }),
        encoding="utf-8",
    )


def test_exports_full_timebase_world_paths_and_matches_paired_metrics(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _npz(a, [0, 1, 2, 3, 5, 6, 7, 8], timed=True)
    recording = _npz(b, [0, 1, 3, 4, 5, 6, 7, 8], headings=[0, 0.2, -0.1, 0, 0.1, 0.2, 0.1, 0],
                     sources=[0, 0, 3, 3, 3, 3, 3, 3], timed=True)
    _events(recording, [(0, "10 20", 100.0), (2, "STOP", 100.34), (3, "40 20", 100.51), (9, "STOP", 101.53)])
    exported = export(a, b)
    assert set(exported) == {"routes"}
    route = exported["routes"][0]
    assert set(route) == {"scene", "route", "frames"}
    assert (route["scene"], route["route"]) == ("scene", "7")
    frames = route["frames"]
    assert len(frames) == len(_capture())
    assert [frame["i"] for frame in frames] == list(range(len(frames)))
    first = frames[0]
    assert set(first) == {"i", "t", "pose", "a", "b", "raw", "source", "reply",
                          "aExpert", "bExpert", "aPrefix", "bPrefix"}
    assert first["pose"] == [10.1235, -5.2346, 1.5708]
    for key in ("a", "b", "raw"):
        assert len(first[key]) == 33
        assert first[key][0] == first["pose"][:2]
        assert first[key][-1] == [11.7235, -5.2346]
    assert frames[1]["b"] != frames[1]["raw"]
    assert frames[2]["a"] is not None and frames[2]["b"] is None and frames[2]["raw"] is None
    assert (frames[2]["source"], frames[2]["reply"]) == (2, "STOP")
    assert frames[3]["b"] == frames[3]["raw"]
    assert frames[3]["aExpert"] is not None and frames[3]["bExpert"] is not None
    assert frames[3]["aPrefix"] is None and frames[3]["bPrefix"] is None
    assert frames[4]["a"] is None and frames[4]["b"] is not None
    assert frames[5]["aPrefix"] is None and frames[5]["bPrefix"] is None
    assert frames[6]["aPrefix"] is not None and frames[6]["bPrefix"] is not None
    assert frames[9]["t"] == pytest.approx(1.53)
    assert (frames[9]["source"], frames[9]["reply"]) == (9, "STOP")
    assert frames[10]["t"] == 10 / 6
    assert frames[10]["b"] is None and frames[10]["a"] is None
    assert (frames[10]["source"], frames[10]["reply"]) == (9, "STOP")

    paired = compare(a, b, bootstrap_replicates=0)["strata"]["all"]
    for metric, left, right in (("prefix_error_m", "aPrefix", "bPrefix"),
                                ("expert_error_m", "aExpert", "bExpert")):
        assert sum(frame[left] is not None for frame in frames) == paired[metric]["matched_samples"]
        assert np.mean([frame[left] for frame in frames if frame[left] is not None]) == pytest.approx(
            paired[metric]["means"]["a_default_mean"]
        )
        assert np.mean([frame[right] for frame in frames if frame[right] is not None]) == pytest.approx(
            paired[metric]["means"]["b_adaptive_prefix"]
        )


def test_sidecar_only_stop_route_and_missing_time_origin(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _npz(a, [3, 4, 5], timed=True)
    b.mkdir()
    _events(b / "other-name.npz", [(3, "STOP", 100.51)])
    frames = export(a, b)["routes"][0]["frames"]
    assert frames[0]["t"] == 0.0
    assert frames[3]["t"] == pytest.approx(0.5)
    assert frames[4]["t"] == pytest.approx(0.67)
    assert frames[2]["source"] is None
    assert frames[5]["source"] == 3
    assert frames[5]["reply"] == "STOP"
    assert frames[5]["a"] is not None
    assert all(frame["b"] is None and frame["aExpert"] is None for frame in frames)


def test_cli_exports_null_metadata_without_source_or_replies(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _npz(a, [0, 1])
    _npz(b, [0, 1])
    target = tmp_path / "viewer" / "traces.json"
    script = Path(__file__).resolve().parents[2] / "scripts" / "eval" / "export_replay_paths.py"
    subprocess.run([sys.executable, str(script), "--a", str(a), "--b", str(b), "--output", str(target)],
                   check=True, capture_output=True)
    report = json.loads(target.read_text(encoding="utf-8"))
    frame = report["routes"][0]["frames"][1]
    assert frame["t"] == 1 / 6
    assert frame["source"] is None
    assert frame["reply"] is None
    assert frame["aPrefix"] == pytest.approx(0.0, abs=1e-8)
    assert frame["bPrefix"] == pytest.approx(0.0, abs=1e-8)
