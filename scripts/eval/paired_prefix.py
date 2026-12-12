"""Compare prefix policies across N1 recording directories on shared observations."""

import argparse
import json
import sys
from collections import defaultdict
from contextlib import nullcontext, redirect_stdout
from pathlib import Path

import numpy as np

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

with redirect_stdout(sys.stderr) if __name__ == "__main__" else nullcontext():
    from scripts.eval.compare_prefix import AdaptivePrefixConfig, _record_scores
    from scripts.eval.compare_recordings import _same_poses
    from scripts.eval.moving_replay import (
        STATION_COUNT,
        TrajectorySelector,
        _paired_comparisons,
        _read_recording,
    )
    from scripts.eval.moving_replay import _record_scores as _record_medoid_scores


CORE_METHODS = ("a_default_mean", "a_temporal_mean", "b_default_mean", "b_temporal_mean", "b_adaptive_prefix")
SAME_DIRECTORY_METHODS = ("b_temporal_mean", "b_adaptive_prefix")
MEDOID_METHOD = "b_medoid_continuity"
METRICS = ("prefix_error_m", "expert_error_m")
STRATA = ("all", "turn", "replan", "within_plan", "early", "late")
COUNTS = ("common_frames", "common_adjacent_pairs", "expert_horizon_frames", "frames_with_elapsed_time")


def _recording_paths(directory):
    paths = {}
    for path in sorted(Path(directory).glob("*.npz")):
        try:
            with np.load(path, allow_pickle=False) as source:
                key = tuple(source[name].item() for name in ("scene_id", "route_id"))
        except (KeyError, ValueError) as error:
            raise ValueError(f"{path} needs scalar scene_id and route_id identifiers") from error
        key = tuple(value.decode("utf-8") if isinstance(value, bytes) else value for value in key)
        if not all(isinstance(value, str) and value.strip() for value in key):
            raise ValueError(f"{path} needs nonempty scene_id and route_id strings")
        if key in paths:
            raise ValueError(f"{directory} contains duplicate scene/route pair {key!r}")
        paths[key] = path
    if not paths:
        raise ValueError(f"{directory} contains no .npz recordings")
    return paths


def _recording_times(path, recording):
    """Read absolute sensor times and the timestamp of the original observation zero."""
    with np.load(path, allow_pickle=False) as source:
        if "timestamps" not in source:
            return {}, None
        stamps = source["timestamps"]
    if (stamps.shape != recording.indices.shape or stamps.dtype.kind not in "fiu"
            or not np.isfinite(stamps).all() or np.any(stamps[1:] < stamps[:-1])):
        raise ValueError(f"{path} timestamps must be finite and nondecreasing, with one value per frame")
    times = dict(zip(recording.indices, stamps.astype(np.float64)))
    origin = times.get(0)
    sidecar = path.with_suffix(".json")
    if origin is None and sidecar.is_file():
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        origin = next((event.get("source_time") for event in metadata.get("events", [])
                       if event.get("index") == 0), None)
        if origin is not None and (type(origin) not in (int, float) or not np.isfinite(origin)
                                   or origin > stamps[0]):
            raise ValueError(f"{sidecar} index-0 source_time must be finite and precede retained frames")
    return times, origin


def _support():
    return {**dict.fromkeys(COUNTS, 0), "rows": {metric: [] for metric in METRICS}}


def _policy_errors(scores_a, scores_b, medoid, attribute):
    a = getattr(scores_a, attribute)
    b = getattr(scores_b, attribute)
    values = {**{f"a_{method}": value for method, value in a.items()},
              **{f"b_{method}": value for method, value in b.items()}}
    if medoid is not None:
        values[MEDOID_METHOD] = getattr(medoid, attribute)["continuity_only"]
    return values


def _paired_route(path_a, path_b, configured, adaptive_config, stations, turn_threshold, late_after_s, same_directory):
    a = _read_recording(path_a)
    b = a if same_directory else _read_recording(path_b)
    if not _same_poses(a.expert_poses, b.expert_poses):
        raise ValueError(f"{path_a} and {path_b} have different expert observation trajectories")
    _, positions_a, positions_b = np.intersect1d(a.indices, b.indices, assume_unique=True, return_indices=True)
    if not _same_poses(a.poses[positions_a], b.poses[positions_b]):
        raise ValueError(f"{path_a} and {path_b} have different sensor poses on common observations")
    times_a, origin_a = _recording_times(path_a, a)
    times_b, origin_b = (times_a, origin_a) if same_directory else _recording_times(path_b, b)
    if origin_a is not None and origin_b is not None and abs(origin_a - origin_b) > 1e-5:
        raise ValueError(f"{path_a} and {path_b} have different capture start timestamps")
    origin = origin_a if origin_a is not None else origin_b

    rows_b = list(_record_scores(b, configured, adaptive_config, stations, stations, turn_threshold))
    if same_directory:
        rows_a = rows_b
        medoid = None
    else:
        rows_a = list(_record_scores(a, configured, AdaptivePrefixConfig(max_blend=0.0),
                                     stations, stations, turn_threshold))
        medoid = list(_record_medoid_scores(b, configured, stations, stations, turn_threshold))

    groups = {name: _support() for name in STRATA}
    for position_a, position_b in zip(positions_a, positions_b):
        row_a, row_b = rows_a[position_a], rows_b[position_b]
        paired_history = row_a.previous_index is not None and row_a.previous_index == row_b.previous_index
        strata = ["all"]
        if paired_history:
            if row_a.stratum == row_b.stratum == "turn":
                strata.append("turn")
            if row_a.plan_boundary is not None and row_a.plan_boundary == row_b.plan_boundary:
                strata.append(row_a.plan_boundary)
        stamp_a, stamp_b = times_a.get(row_a.index), times_b.get(row_b.index)
        if stamp_a is not None and stamp_b is not None and abs(stamp_a - stamp_b) > 1e-5:
            raise ValueError(f"{path_a} and {path_b} have different timestamps at index {row_a.index}")
        stamp = stamp_a if stamp_a is not None else stamp_b
        has_elapsed_time = origin is not None and stamp is not None
        if has_elapsed_time:
            strata.append("late" if stamp - origin >= late_after_s else "early")

        row_medoid = None if medoid is None else medoid[position_b]
        expert = _policy_errors(row_a, row_b, row_medoid, "expert_errors")
        prefix = _policy_errors(row_a, row_b, row_medoid, "prefix_errors") if paired_history else None
        for stratum in strata:
            group = groups[stratum]
            group["common_frames"] += 1
            group["common_adjacent_pairs"] += paired_history
            group["expert_horizon_frames"] += row_a.has_expert_horizon and row_b.has_expert_horizon
            group["frames_with_elapsed_time"] += has_elapsed_time
            group["rows"]["expert_error_m"].append(expert)
            if prefix is not None:
                group["rows"]["prefix_error_m"].append(prefix)
    return groups, len(a.indices), len(b.indices)


def _metric(supports, metric, methods, rng, replicates):
    by_scene = defaultdict(list)
    available = dict.fromkeys(methods, 0)
    matched = 0
    for scene, support in supports:
        samples = []
        for row in support["rows"][metric]:
            values = [row[method] for method in methods]
            for method, value in zip(methods, values):
                available[method] += value is not None
            if all(value is not None for value in values):
                samples.append(values)
        if samples:
            matched += len(samples)
            by_scene[scene].append(np.mean(samples, axis=0))
    route_values = np.asarray([row for routes in by_scene.values() for row in routes]).reshape(-1, len(methods))
    scene_values = np.asarray([np.mean(routes, axis=0) for routes in by_scene.values()]).reshape(-1, len(methods))
    means = scene_values.mean(axis=0).tolist() if len(scene_values) else [None] * len(methods)
    return {
        "available_by_method": available,
        "matched_samples": matched,
        "matched_routes": len(route_values),
        "matched_scenes": len(scene_values),
        "means": dict(zip(methods, means)),
        "differences": _paired_comparisons(scene_values, rng, replicates, methods),
        "route_differences": _paired_comparisons(route_values, rng, replicates, methods),
    }


def _aggregate(supports, rng, replicates, same_directory):
    methods = SAME_DIRECTORY_METHODS if same_directory else CORE_METHODS
    report = {count: sum(support[count] for _, support in supports) for count in COUNTS}
    report.update({metric: _metric(supports, metric, methods, rng, replicates) for metric in METRICS})
    if not same_directory:
        report["with_medoid"] = {
            metric: _metric(supports, metric, (*methods, MEDOID_METHOD), rng, replicates) for metric in METRICS
        }
    return report


def compare(directory_a, directory_b, *, turn_threshold_deg=5.0, late_after_s=10.0,
            bootstrap_replicates=2000, seed=0, bearing_limit_deg=None, bearing_mode='scale'):
    """Run each policy on its original sequence and then pair observations."""
    if not all(np.isfinite(value) and value > 0 for value in (turn_threshold_deg, late_after_s)):
        raise ValueError("Turn and late thresholds must be positive and finite")
    if type(bootstrap_replicates) is not int or bootstrap_replicates < 0 or type(seed) is not int or seed < 0:
        raise ValueError("Bootstrap replicates and seed must be nonnegative integers")
    adaptive_config = AdaptivePrefixConfig(bearing_limit_deg=bearing_limit_deg, bearing_mode=bearing_mode)
    same_directory = Path(directory_a).resolve() == Path(directory_b).resolve()
    paths_a = _recording_paths(directory_a)
    paths_b = paths_a if same_directory else _recording_paths(directory_b)
    shared = sorted(paths_a.keys() & paths_b.keys())
    if not shared:
        raise ValueError("The directories have no common scene/route pairs")
    stations = np.linspace(0.5 / STATION_COUNT, 0.5, STATION_COUNT)
    turn_threshold = np.deg2rad(turn_threshold_deg)
    configured = TrajectorySelector.from_settings({"continuity": {}}, "cpu")
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    routes = []
    for scene, route in shared:
        path_a, path_b = paths_a[scene, route], paths_b[scene, route]
        support, frames_a, frames_b = _paired_route(path_a, path_b, configured, adaptive_config, stations, turn_threshold,
                                                  late_after_s, same_directory)
        for name, values in support.items():
            groups[name].append((scene, values))
        routes.append({
            "scene_id": scene,
            "route_id": route,
            "recording_a": str(path_a),
            "recording_b": str(path_b),
            "retained_frames_a": frames_a,
            "retained_frames_b": frames_b,
            "strata": {name: _aggregate([(scene, values)], rng, 0, same_directory)
                       for name, values in support.items()},
        })
    return {
        "horizon_m": 0.5,
        "turn_threshold_deg": turn_threshold_deg,
        "late_after_s": late_after_s,
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_seed": seed,
        **({"bearing_limit_deg": bearing_limit_deg} if bearing_limit_deg is not None else {}),
        **({"bearing_mode": bearing_mode} if bearing_mode != 'scale' else {}),
        "same_directory": same_directory,
        "definitions": {
            "matching": "Score each original stream. Match expert observations by index and prefix pairs by both original endpoints.",
            "adjacency": "Gaps over the recorded sensor stride interrupt a stream. Legacy streams use consecutive retained frames.",
            "turn": "Absolute wrapped sensor yaw change over the original pair. Both streams must meet the threshold.",
            "plan_strata": "Both original streams must agree that the plan source changed for replan or stayed the same for within_plan.",
            "elapsed_time": "Current sensor timestamp minus the original capture index-0 timestamp from the recording or its JSON sidecar.",
            "medoid_support": "With-medoid metrics use the intersection across all six methods.",
            "aggregation": "Average observations within route, then routes within scene, then scenes. Bootstrap scenes and routes separately.",
        },
        "common_route_count": len(shared),
        "only_a_routes": [list(key) for key in sorted(paths_a.keys() - paths_b.keys())],
        "only_b_routes": [list(key) for key in sorted(paths_b.keys() - paths_a.keys())],
        "strata": {name: _aggregate(groups[name], rng, bootstrap_replicates, same_directory) for name in STRATA},
        "routes": routes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path, required=True)
    parser.add_argument("--b", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--turn-threshold-deg", type=float, default=5.0)
    parser.add_argument("--late-after-s", type=float, default=10.0)
    parser.add_argument("--bearing-limit-deg", type=float, help="Maximum adaptive bearing change at 0.5 m")
    parser.add_argument("--bearing-mode", choices=("scale", "rotate"), default="scale")
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        report = compare(args.a, args.b, turn_threshold_deg=args.turn_threshold_deg, late_after_s=args.late_after_s,
                         bootstrap_replicates=args.bootstrap_replicates, seed=args.seed,
                         bearing_limit_deg=args.bearing_limit_deg, bearing_mode=args.bearing_mode)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
