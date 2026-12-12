"""Compare causal mean-path prefix fusers on recorded N1 observations."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from contextlib import nullcontext, redirect_stdout
from dataclasses import asdict
from pathlib import Path

import numpy as np

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# Keep the package import banner out of the command's JSON output.
with redirect_stdout(sys.stderr) if __name__ == "__main__" else nullcontext():
    from internnav.model.utils.adaptive_prefix import AdaptivePrefix, AdaptivePrefixConfig
    from internnav.model.utils.trajectory_selection import TrajectorySelector
    from scripts.eval.moving_replay import (
        SAMPLE_COUNT,
        STATION_COUNT,
        WAYPOINT_STEPS,
        ObservationScore,
        _arc,
        _distance,
        _mean,
        _mean_with_prefix,
        _paired_comparisons,
        _prefix_error,
        _read_recording,
        _sample,
        _world_path,
    )


METHODS = ("default_mean", "temporal_mean", "adaptive_prefix")
STRATA = ("all", "turn", "replan", "within_plan")
METRICS = ("prefix_error_m", "expert_error_m")


def _plans(deltas, poses, resets, configured, adaptive_config):
    """Yield ego-frame paths using only current observations and previous output."""
    adaptive = AdaptivePrefix(adaptive_config, min_length_m=configured.min_length_m,
                              max_step_m=configured.max_step_m)
    previous_temporal = None
    for frame, pose, reset in zip(deltas, poses, resets):
        if reset:
            adaptive.reset()
            previous_temporal = None
        with np.errstate(invalid="ignore", over="ignore"):
            candidates = np.pad((frame[..., :2].astype(np.float64) / 4).cumsum(axis=1),
                                ((0, 0), (1, 0), (0, 0)))
            mean = candidates.mean(axis=0)
        if np.isfinite(mean).all():
            candidates[~np.isfinite(frame).all(axis=(1, 2))] = np.nan
            temporal = _mean_with_prefix(mean, pose, previous_temporal, configured)
            fused = adaptive.choose(candidates, pose, mean=mean)
        else:
            mean = temporal = fused = None
            adaptive.reset()
        previous_temporal = _world_path(temporal, pose)
        yield dict(zip(METHODS, (mean, temporal, fused)))


def _record_scores(recording, configured, adaptive_config, prefix_stations, expert_stations, turn_threshold_rad):
    expert_xy = recording.expert_poses[:, :2]
    expert_arc = _arc(expert_xy)
    previous_world = dict.fromkeys(METHODS)
    previous_index = None
    resets = np.zeros(len(recording.indices), dtype=bool)
    if recording.sensor_stride is not None:
        resets[1:] = np.diff(recording.indices) > recording.sensor_stride
    choices = _plans(recording.deltas, recording.poses, resets, configured, adaptive_config)
    for position, (index, pose, paths) in enumerate(zip(recording.indices, recording.poses, choices)):
        if resets[position]:
            previous_index = None
            previous_world = dict.fromkeys(METHODS)
        turn = False
        boundary = None
        if previous_index is not None:
            previous_yaw = recording.poses[position - 1, 2]
            yaw_delta = (pose[2] - previous_yaw + np.pi) % (2 * np.pi) - np.pi
            turn = abs(yaw_delta) >= turn_threshold_rad - 1e-12
            if recording.plan_sources is not None:
                sources = recording.plan_sources
                boundary = "within_plan" if sources[position] == sources[position - 1] else "replan"
        expert_prefix = _sample(expert_xy[index:], expert_arc[index:] - expert_arc[index], expert_stations)
        prefix_errors, expert_errors, rejections = {}, {}, {}
        for method, path in paths.items():
            world = _world_path(path, pose)
            prefix_errors[method] = _prefix_error(previous_world[method], path, pose, prefix_stations)
            predicted = None if world is None else _sample(world, _arc(world), expert_stations)
            expert_errors[method] = _distance(expert_prefix, predicted)
            rejections[method] = "nonfinite_default_mean" if path is None else None
            previous_world[method] = world
        yield ObservationScore("turn" if turn else None, previous_index is not None, expert_prefix is not None,
                               prefix_errors, expert_errors, rejections, int(index), previous_index, boundary)
        previous_index = int(index)


def _score_summary(rows):
    prefix = [row.prefix_errors for row in rows]
    expert = [row.expert_errors for row in rows]
    matched_prefix = [values for values in prefix if all(value is not None for value in values.values())]
    matched_expert = [values for values in expert if all(value is not None for value in values.values())]
    variants = {}
    for method in METHODS:
        reasons = Counter(row.rejections[method] for row in rows if row.rejections[method] is not None)
        variants[method] = {
            "rejection_reasons": dict(reasons),
            "rejected_frames": sum(reasons.values()),
            "available_prefix_pairs": sum(values[method] is not None for values in prefix),
            "available_expert_frames": sum(values[method] is not None for values in expert),
            "prefix_error_m": _mean([values[method] for values in matched_prefix]),
            "expert_error_m": _mean([values[method] for values in matched_expert]),
        }
    return {
        "frames": len(rows),
        "adjacent_pairs": sum(row.has_previous for row in rows),
        "expert_horizon_frames": sum(row.has_expert_horizon for row in rows),
        "joint_prefix_pairs": len(matched_prefix),
        "joint_expert_frames": len(matched_expert),
        "variants": variants,
    }


def _aggregate(routes, stratum, rng, replicates):
    summaries = [route["strata"][stratum] for route in routes]
    counts = ("frames", "adjacent_pairs", "expert_horizon_frames", "joint_prefix_pairs", "joint_expert_frames")
    report = {key: sum(summary[key] for summary in summaries) for key in counts}
    report["variants"] = {}
    for method in METHODS:
        per_route = [summary["variants"][method] for summary in summaries]
        reasons = Counter()
        for route in per_route:
            reasons.update(route["rejection_reasons"])
        report["variants"][method] = {
            **{key: sum(route[key] for route in per_route) for key in (
                "rejected_frames", "available_prefix_pairs", "available_expert_frames",
            )},
            "rejection_reasons": dict(reasons),
        }
    report["paired_comparisons"] = {}
    for metric in METRICS:
        by_scene = defaultdict(list)
        for route, summary in zip(routes, summaries):
            vector = [summary["variants"][method][metric] for method in METHODS]
            if all(value is not None for value in vector):
                by_scene[route["scene_id"]].append(vector)
        route_values = np.asarray([vector for values in by_scene.values() for vector in values]).reshape(-1, len(METHODS))
        scene_values = np.asarray([np.mean(values, axis=0) for values in by_scene.values()]).reshape(-1, len(METHODS))
        for column, method in enumerate(METHODS):
            report["variants"][method][metric] = _mean(scene_values[:, column])
        report["paired_comparisons"][metric] = {
            "routes": len(route_values),
            "scenes": len(scene_values),
            "differences": _paired_comparisons(scene_values, rng, replicates, METHODS),
            "route_differences": _paired_comparisons(route_values, rng, replicates, METHODS),
        }
    return report


def replay(recordings, configured=None, adaptive_config=None, *, horizon_m=0.5, expert_horizon_m=0.5,
           turn_threshold_deg=5.0, bootstrap_replicates=2000, seed=0):
    """Evaluate three mean-based policies with matched support within each metric."""
    if not all(np.isfinite(value) and value > 0 for value in (horizon_m, expert_horizon_m, turn_threshold_deg)):
        raise ValueError("Horizons and turn threshold must be positive and finite")
    if type(bootstrap_replicates) is not int or bootstrap_replicates < 0 or type(seed) is not int or seed < 0:
        raise ValueError("Bootstrap replicates and seed must be nonnegative integers")
    if configured is None:
        configured = TrajectorySelector.from_settings({"continuity": {}}, "cpu")
    if configured.continuity is None or configured.risk is not None or configured.samples not in (None, SAMPLE_COUNT):
        raise ValueError("Expected a continuity-only selector compatible with 32 proposals")
    if adaptive_config is None:
        adaptive_config = AdaptivePrefixConfig()
    prefix_stations = np.linspace(horizon_m / STATION_COUNT, horizon_m, STATION_COUNT)
    expert_stations = np.linspace(expert_horizon_m / STATION_COUNT, expert_horizon_m, STATION_COUNT)
    routes = {}
    for path in recordings:
        recording = _read_recording(path)
        key = (recording.scene_id, recording.route_id)
        if key in routes:
            raise ValueError(f"Duplicate scene/route pair {key!r}")
        rows = list(_record_scores(recording, configured, adaptive_config, prefix_stations, expert_stations,
                                  np.deg2rad(turn_threshold_deg)))
        routes[key] = {
            "scene_id": recording.scene_id,
            "route_id": recording.route_id,
            "recording": str(path),
            "sensor_stride": recording.sensor_stride,
            "plan_stride": recording.plan_stride,
            "strata": {name: _score_summary([row for row in rows if name in ("all", row.stratum, row.plan_boundary)])
                       for name in STRATA},
        }
    if not routes:
        raise ValueError("Provide at least one route recording")

    ordered = [routes[key] for key in sorted(routes)]
    rng = np.random.default_rng(seed)
    return {
        "proposals_per_frame": SAMPLE_COUNT,
        "steps_per_proposal": WAYPOINT_STEPS,
        "prefix_horizon_m": horizon_m,
        "expert_horizon_m": expert_horizon_m,
        "stations_per_horizon": STATION_COUNT,
        "turn_threshold_deg": turn_threshold_deg,
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_seed": seed,
        "continuity": vars(configured.continuity),
        "adaptive_prefix": asdict(adaptive_config),
        "min_length_m": configured.min_length_m,
        "max_step_m": configured.max_step_m,
        "definitions": {
            "prefix_error_m": "Mean position gap at equal arc lengths after projecting the current pose onto the previous plan.",
            "expert_error_m": "Mean world position gap at equal arc lengths forward from the recorded observation index.",
            "turn": "Absolute wrapped change in measured ego yaw between adjacent recorded frames.",
            "adjacency": "Gaps exceeding the recorded sensor stride reset history. Legacy recordings use consecutive retained frames.",
            "replan": "Adjacent frames with different recorded plan source indices.",
            "within_plan": "Adjacent frames with the same recorded plan source index.",
            "matching": "Each metric uses the intersection of available frames or pairs across all methods.",
            "aggregation": "Average within route, then equally across routes within scene, then equally across scenes.",
            "bootstrap": "Paired percentile intervals resample scenes in differences and routes in route_differences.",
        },
        "scene_count": len({route["scene_id"] for route in ordered}),
        "route_count": len(ordered),
        "strata": {name: _aggregate(ordered, name, rng, bootstrap_replicates) for name in STRATA},
        "routes": ordered,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, nargs="+", type=Path, help="NPZ recordings or a directory of recordings")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path, help="Optional continuity-only selector JSON for the temporal baseline")
    parser.add_argument("--adaptive-config", type=Path, help="Optional adaptive settings JSON")
    parser.add_argument("--horizon-m", default=0.5, type=float)
    parser.add_argument("--expert-horizon-m", default=0.5, type=float)
    parser.add_argument("--turn-threshold-deg", default=5.0, type=float)
    parser.add_argument("--bootstrap-replicates", default=2000, type=int)
    parser.add_argument("--seed", default=0, type=int)
    args = parser.parse_args()
    try:
        recordings = []
        for path in args.input:
            recordings.extend(sorted(path.glob("*.npz")) if path.is_dir() else [path])
        configured = None
        if args.config:
            settings = json.loads(args.config.read_text(encoding="utf-8"))
            if not isinstance(settings, dict) or "continuity" not in settings or "risk" in settings:
                raise ValueError("--config must supply only the continuity selector branch")
            configured = TrajectorySelector.from_settings(settings, "cpu")
        adaptive_config = None
        if args.adaptive_config:
            settings = json.loads(args.adaptive_config.read_text(encoding="utf-8"))
            if not isinstance(settings, dict):
                raise ValueError("--adaptive-config must supply a JSON object")
            try:
                adaptive_config = AdaptivePrefixConfig(**settings)
            except TypeError as error:
                raise ValueError(str(error)) from error
        report = replay(recordings, configured, adaptive_config, horizon_m=args.horizon_m,
                        expert_horizon_m=args.expert_horizon_m, turn_threshold_deg=args.turn_threshold_deg,
                        bootstrap_replicates=args.bootstrap_replicates, seed=args.seed)
        output = json.dumps(report, indent=2, allow_nan=False)
        if args.output:
            args.output.write_text(output + "\n", encoding="utf-8")
        else:
            print(output)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
