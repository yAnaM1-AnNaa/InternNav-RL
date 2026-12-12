"""Compare two VLN-PE recording directories on shared observations and original frame pairs."""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from contextlib import nullcontext, redirect_stdout
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

with redirect_stdout(sys.stderr) if __name__ == "__main__" else nullcontext():
    from scripts.eval.moving_replay import (
        STATION_COUNT,
        TrajectorySelector,
        _paired_comparisons,
        _read_recording,
        _record_scores,
    )


HORIZON_M = 0.5
TYPES = ("pixel", "arrow", "stop", "other")
METRICS = ("default_mean_expert_error_m", "default_mean_prefix_error_m", "continuity_only_prefix_error_m")
BASE_STRATA = ("all", "both_pixel", "both_arrow", "mixed_or_other", "within_plan", "replan",
               "boundary_mismatch", "turn", "straight", "stationary", "unpaired_history")


@dataclass(frozen=True)
class BranchRoute:
    path: Path
    expert_poses: np.ndarray
    poses: dict
    scores: dict
    reply_types: dict
    plan_types: dict
    sensor_stride: int
    plan_stride: int


def _reply_type(reply):
    text = reply.strip()
    if re.fullmatch(r"STOP[.!。！]?", text, flags=re.IGNORECASE):
        return "stop"
    if re.fullmatch(r"\d+\s+\d+", text):
        return "pixel"
    if re.fullmatch(r"(?:[↑←→↓]\ufe0f?\s*)+", text):
        return "arrow"
    return "other"


def _read_routes(directory, configured, stations, turn_threshold_rad):
    routes = {}
    for path in sorted(Path(directory).glob("*.npz")):
        recording = _read_recording(path)
        if recording.sensor_stride is None or recording.plan_sources is None or recording.replies is None:
            raise ValueError(f"{path} needs sensor_stride, plan_sources and replies for paired comparisons")
        key = (recording.scene_id, recording.route_id)
        if key in routes:
            raise ValueError(f"{directory} contains duplicate scene/route pair {key!r}")

        scores = _record_scores(recording, configured, stations, stations, turn_threshold_rad)
        reply_types = {int(index): _reply_type(reply) for index, reply in zip(recording.indices, recording.replies)}
        plan_types = {}
        for index, source in zip(recording.indices, recording.plan_sources):
            kind = reply_types[int(index)]
            if plan_types.setdefault(int(source), kind) != kind:
                raise ValueError(f"{path} has inconsistent reply types for plan source {source}")
        routes[key] = BranchRoute(path, recording.expert_poses, dict(zip(recording.indices, recording.poses)),
                                  {row.index: row for row in scores}, reply_types, plan_types,
                                  recording.sensor_stride, recording.plan_stride)
    if not routes:
        raise ValueError(f"{directory} contains no .npz recordings")
    return routes


def _same_poses(first, second):
    if first.shape != second.shape:
        return False
    yaw_difference = (first[..., 2] - second[..., 2] + np.pi) % (2 * np.pi) - np.pi
    return (np.allclose(first[..., :2], second[..., :2], rtol=0, atol=1e-5)
            and np.allclose(yaw_difference, 0, rtol=0, atol=1e-5))


def _reply_group(types):
    if all(kind == "pixel" for kind in types):
        return "both_pixel"
    if all(kind == "arrow" for kind in types):
        return "both_arrow"
    return "mixed_or_other"


def _strata(reply, boundary, motion):
    values = ((None, kind) if kind else (None,) for kind in (reply, boundary, motion))
    for keys in product(*values):
        yield "/".join(key for key in keys if key) or "all"


def _support():
    return {"common_frames": 0, "common_adjacent_pairs": 0, "expert_horizon_frames": 0,
            "samples": {metric: [] for metric in METRICS}}


def _append_pair(values, first, second):
    if first is not None and second is not None:
        values.append((first, second))


def _route_support(first, second):
    if not _same_poses(first.expert_poses, second.expert_poses):
        raise ValueError(f"{first.path} and {second.path} have different expert observation trajectories")
    shared = sorted(first.scores.keys() & second.scores.keys())
    if shared and not _same_poses(np.array([first.poses[index] for index in shared]),
                                  np.array([second.poses[index] for index in shared])):
        raise ValueError(f"{first.path} and {second.path} have different sensor poses on common observations")

    groups = defaultdict(_support)
    for index in shared:
        a, b = first.scores[index], second.scores[index]
        current_types = (first.reply_types[index], second.reply_types[index])
        has_pair = a.previous_index is not None and a.previous_index == b.previous_index
        boundary, motion = "unpaired_history", None
        if has_pair:
            boundary = a.plan_boundary if a.plan_boundary == b.plan_boundary else "boundary_mismatch"
            motion = a.stratum

        for group in _strata(_reply_group(current_types), boundary, motion):
            counts = groups[group]
            counts["common_frames"] += 1
            counts["expert_horizon_frames"] += a.has_expert_horizon and b.has_expert_horizon
            _append_pair(counts["samples"]["default_mean_expert_error_m"],
                         a.expert_errors["default_mean"], b.expert_errors["default_mean"])

        if has_pair:
            pair_types = (*current_types, first.reply_types[a.previous_index], second.reply_types[b.previous_index])
            for group in _strata(_reply_group(pair_types), boundary, motion):
                counts = groups[group]
                counts["common_adjacent_pairs"] += 1
                for method in ("default_mean", "continuity_only"):
                    _append_pair(counts["samples"][f"{method}_prefix_error_m"],
                                 a.prefix_errors[method], b.prefix_errors[method])
    return groups


def _aggregate(supports, rng, replicates):
    counts = ("common_frames", "common_adjacent_pairs", "expert_horizon_frames")
    report = {key: sum(values[key] for _, values in supports) for key in counts}
    for metric in METRICS:
        by_scene = defaultdict(list)
        matched_samples = 0
        matched_routes = 0
        for scene, values in supports:
            samples = values["samples"][metric]
            if samples:
                by_scene[scene].append(np.mean(samples, axis=0))
                matched_samples += len(samples)
                matched_routes += 1
        scenes = np.array([np.mean(routes, axis=0) for routes in by_scene.values()]).reshape(-1, 2)
        means = scenes.mean(axis=0).tolist() if len(scenes) else (None, None)
        difference = _paired_comparisons(scenes, rng, replicates, labels=("a", "b"))["b_minus_a"]
        report[metric] = {
            "matched_samples": matched_samples,
            "matched_routes": matched_routes,
            "matched_scenes": len(scenes),
            "a": means[0],
            "b": means[1],
            "b_minus_a": difference["difference"],
            "ci95": difference["ci95"],
        }
    return report


def _agreement(routes_a, routes_b, attribute):
    all_a = Counter(kind for route in routes_a.values() for kind in getattr(route, attribute).values())
    all_b = Counter(kind for route in routes_b.values() for kind in getattr(route, attribute).values())
    paired = Counter()
    for key in sorted(routes_a.keys() & routes_b.keys()):
        first, second = getattr(routes_a[key], attribute), getattr(routes_b[key], attribute)
        paired.update((first[index], second[index]) for index in first.keys() & second.keys())
    total = sum(paired.values())
    same = sum(paired[kind, kind] for kind in TYPES)
    return {
        "retained_a": {kind: all_a[kind] for kind in TYPES},
        "retained_b": {kind: all_b[kind] for kind in TYPES},
        "matched": total,
        "only_a": sum(all_a.values()) - total,
        "only_b": sum(all_b.values()) - total,
        "matching_type": same,
        "agreement_rate": same / total if total else None,
        "matrix_a_by_b": {a: {b: paired[a, b] for b in TYPES} for a in TYPES},
    }


def compare(directory_a, directory_b, *, turn_threshold_deg=30.0, bootstrap_replicates=2000, seed=0):
    """Compare the original streams before taking the intersection of eligible observations."""
    if not np.isfinite(turn_threshold_deg) or turn_threshold_deg <= 0:
        raise ValueError("Turn threshold must be positive and finite")
    if type(bootstrap_replicates) is not int or bootstrap_replicates < 0 or type(seed) is not int or seed < 0:
        raise ValueError("Bootstrap replicates and seed must be nonnegative integers")
    configured = TrajectorySelector.from_settings({"continuity": {}}, "cpu")
    stations = np.linspace(HORIZON_M / STATION_COUNT, HORIZON_M, STATION_COUNT)
    turn_radians = np.deg2rad(turn_threshold_deg)
    routes_a = _read_routes(directory_a, configured, stations, turn_radians)
    routes_b = _read_routes(directory_b, configured, stations, turn_radians)
    shared = sorted(routes_a.keys() & routes_b.keys())
    if not shared:
        raise ValueError("The directories have no common scene/route pairs")

    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    route_reports = []
    for scene, route in shared:
        first, second = routes_a[scene, route], routes_b[scene, route]
        support = _route_support(first, second)
        for group, values in support.items():
            groups[group].append((scene, values))
        route_reports.append({
            "scene_id": scene,
            "route_id": route,
            "recording_a": str(first.path),
            "recording_b": str(second.path),
            "sensor_stride_a": first.sensor_stride,
            "sensor_stride_b": second.sensor_stride,
            "plan_stride_a": first.plan_stride,
            "plan_stride_b": second.plan_stride,
            "retained_frames_a": len(first.scores),
            "retained_frames_b": len(second.scores),
            "overall": _aggregate([(scene, support["all"])], rng, 0),
        })

    labels = (*BASE_STRATA, *sorted(groups.keys() - set(BASE_STRATA)))
    return {
        "horizon_m": HORIZON_M,
        "turn_threshold_deg": turn_threshold_deg,
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_seed": seed,
        "definitions": {
            "adjacency": "A frame pair must have the same two endpoints in both original recordings and fit both sensor strides.",
            "reply_strata": "Expert groups use both current replies. Prefix groups require the same reply type on both branches at both endpoints.",
            "plan_strata": "Within-plan and replan strata require agreement on plan source stability across the original pair.",
            "turn": "Accumulated absolute wrapped expert yaw change over the shared original frame pair.",
            "aggregation": "Average paired samples within each route, then routes within scene, then scenes. Resample scenes for paired intervals.",
            "stop_coverage": "The capture retains non-STOP plans. Missing frames and plan sources do not identify STOP or measure STOP agreement.",
            "plan_reply_agreement": "Compare recorded reply types once per matched plan source. Plans without a retained observation are outside coverage.",
        },
        "common_route_count": len(shared),
        "only_a_routes": [list(key) for key in sorted(routes_a.keys() - routes_b.keys())],
        "only_b_routes": [list(key) for key in sorted(routes_b.keys() - routes_a.keys())],
        "reply_agreement": {
            "retained_frames": _agreement(routes_a, routes_b, "reply_types"),
            "observed_plan_sources": _agreement(routes_a, routes_b, "plan_types"),
        },
        "strata": {label: _aggregate(groups[label], rng, bootstrap_replicates) for label in labels},
        "routes": route_reports,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path, required=True, help="First directory of route NPZ recordings")
    parser.add_argument("--b", type=Path, required=True, help="Second directory of route NPZ recordings")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--turn-threshold-deg", type=float, default=30.0)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        report = compare(args.a, args.b, turn_threshold_deg=args.turn_threshold_deg,
                         bootstrap_replicates=args.bootstrap_replicates, seed=args.seed)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
