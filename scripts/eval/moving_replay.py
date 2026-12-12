"""Compare causal trajectory selectors on recorded VLN-PE expert observations."""

import argparse
import copy
import json
import sys
from collections import Counter, defaultdict
from contextlib import nullcontext, redirect_stdout
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

# Keep the package import banner out of the CLI's JSON stream.
with redirect_stdout(sys.stderr) if __name__ == "__main__" else nullcontext():
    from internnav.model.utils.trajectory_selection import (
        TrajectorySelector,
        _aligned_prefix,
        _prior_in_ego,
        _rotation,
    )


METHODS = ("default_mean", "medoid", "continuity_only", "temporal_mean")
STRATA = ("all", "turn", "straight", "stationary", "initial", "replan", "within_plan")
SAMPLE_COUNT = 32
WAYPOINT_STEPS = 32
STATION_COUNT = 10
STATIONARY_DISTANCE_M = 0.01
DISTANCE_TOLERANCE_M = 1e-6


@dataclass(frozen=True)
class Recording:
    scene_id: str
    route_id: str
    deltas: np.ndarray
    poses: np.ndarray
    indices: np.ndarray
    expert_poses: np.ndarray
    sensor_stride: int = None
    plan_stride: int = None
    plan_sources: np.ndarray = None
    replies: np.ndarray = None


@dataclass(frozen=True)
class ObservationScore:
    stratum: str
    has_previous: bool
    has_expert_horizon: bool
    prefix_errors: dict
    expert_errors: dict
    rejections: dict
    index: int = None
    previous_index: int = None
    plan_boundary: str = None


def _read_recording(path):
    with np.load(path, allow_pickle=False) as source:
        required = ("scene_id", "route_id", "deltas", "poses", "indices", "expert_poses")
        optional = ("sensor_stride", "plan_stride", "plan_sources", "replies")
        try:
            fields = {key: source[key] for key in required}
        except KeyError as error:
            raise ValueError(f"{path} is missing {error.args[0]}") from error
        fields.update({key: source[key] for key in optional if key in source})

    for key in ("scene_id", "route_id"):
        identifier = fields[key]
        if identifier.ndim or identifier.dtype.kind not in "SU":
            raise ValueError(f"{path} {key} must be a scalar string")
        value = identifier.item()
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        if not value.strip():
            raise ValueError(f"{path} {key} must be nonempty")
        fields[key] = value

    deltas, poses, indices, expert = (fields[key] for key in ("deltas", "poses", "indices", "expert_poses"))
    if (deltas.ndim != 4 or not len(deltas) or deltas.shape[1:] != (SAMPLE_COUNT, WAYPOINT_STEPS, 3)
            or deltas.dtype.kind not in "fiu"):
        raise ValueError(f"{path} deltas must be numeric [frame, 32, 32, 3]")
    if poses.shape != (len(deltas), 3) or poses.dtype.kind not in "fiu" or not np.isfinite(poses).all():
        raise ValueError(f"{path} poses must be finite [frame, 3]")
    if (expert.ndim != 2 or expert.shape[1] != 3 or not len(expert)
            or expert.dtype.kind not in "fiu" or not np.isfinite(expert).all()):
        raise ValueError(f"{path} expert_poses must be finite [observation, 3]")
    if (indices.shape != (len(deltas),) or indices.dtype.kind not in "iu" or indices[0] < 0
            or indices[-1] >= len(expert) or np.any(indices[1:] <= indices[:-1])):
        raise ValueError(f"{path} indices must be strictly increasing integer positions in expert_poses")
    for key in ("sensor_stride", "plan_stride"):
        if key in fields:
            stride = fields[key]
            if stride.ndim or stride.dtype.kind not in "iu" or stride.item() < 1:
                raise ValueError(f"{path} {key} must be a positive integer scalar")
            fields[key] = int(stride.item())
    if "plan_sources" in fields:
        sources = fields["plan_sources"]
        if (sources.shape != indices.shape or sources.dtype.kind not in "iu"
                or np.any(sources < 0) or np.any(sources >= len(expert))
                or np.any(sources.astype(np.int64) > indices.astype(np.int64))):
            raise ValueError(f"{path} plan_sources must be one valid source observation index per frame")
    if "replies" in fields:
        replies = fields["replies"]
        if replies.shape != indices.shape or replies.dtype.kind not in "SU":
            raise ValueError(f"{path} replies must be one string per frame")
        fields["replies"] = np.char.decode(replies, "utf-8") if replies.dtype.kind == "S" else replies
    fields.update(poses=poses.astype(np.float64), expert_poses=expert.astype(np.float64))
    return Recording(**fields)


def _arc(path):
    return np.r_[0.0, np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]


def _sample(path, arc, stations):
    if stations[-1] > arc[-1] + DISTANCE_TOLERANCE_M:
        return None
    return np.column_stack([np.interp(stations, arc, coordinate) for coordinate in path.T])


def _distance(first, second):
    if first is None or second is None:
        return None
    return float(np.linalg.norm(first - second, axis=1).mean())


def _mean_with_prefix(mean, pose, previous_world, configured):
    if mean is None or previous_world is None:
        return mean
    settings = configured.continuity
    prior = _prior_in_ego(previous_world, pose, settings.max_cross_track_m)
    if prior is None:
        return mean
    reference, weights = _aligned_prefix(mean[None], prior, settings.horizon_m)
    blend = mean + settings.blend * weights[0, :, None] * (reference[0] - mean)
    lengths = np.linalg.norm(np.diff(blend, axis=0), axis=1)
    if lengths.max() <= configured.max_step_m and lengths.sum() >= configured.min_length_m:
        return blend
    return mean


def _plans(deltas, poses, configured, resets=None):
    """Yield plans and rejection reasons using only current proposals, pose and past plans."""
    continuity = copy.copy(configured)
    medoid = copy.copy(configured)
    medoid.continuity = None
    for selector in (continuity, medoid):
        selector.reset()

    previous_world = None
    for position, (frame, pose) in enumerate(zip(deltas, poses)):
        if resets is not None and resets[position]:
            continuity.reset()
            previous_world = None
        with np.errstate(invalid="ignore", over="ignore"):
            paths = np.pad((frame[..., :2].astype(np.float64) / 4).cumsum(axis=1), ((0, 0), (1, 0), (0, 0)))
            mean = paths.mean(axis=0)
        if not np.isfinite(mean).all():
            mean = None
        mean_reason = "nonfinite_default_mean" if mean is None else None
        paths[~np.isfinite(frame).all(axis=(1, 2))] = np.nan
        temporal = _mean_with_prefix(mean, pose, previous_world, continuity)
        previous_world = _world_path(temporal, pose)
        yield {
            "default_mean": (mean, mean_reason),
            "medoid": (medoid.choose(paths, pose), medoid.stats["reason"]),
            "continuity_only": (continuity.choose(paths, pose), continuity.stats["reason"]),
            "temporal_mean": (temporal, mean_reason),
        }


def _world_path(path, pose):
    return None if path is None else path @ _rotation(pose[2]).T + pose[:2]


def _prefix_error(previous_world, current, pose, stations):
    if previous_world is None or current is None:
        return None
    # Keep cross-track displacement in the metric and measure it even if a selector drops its history.
    prior = _prior_in_ego(previous_world, pose, np.inf)
    if prior is None:
        return None
    local, arc, cursor = prior
    return _distance(_sample(local, arc, cursor + stations), _sample(current, _arc(current), stations))


def _record_scores(recording, configured, prefix_stations, expert_stations, turn_threshold_rad):
    expert_xy = recording.expert_poses[:, :2]
    expert_arc = _arc(expert_xy)
    yaw_steps = np.diff(recording.expert_poses[:, 2])
    yaw_travel = np.r_[0.0, np.abs((yaw_steps + np.pi) % (2 * np.pi) - np.pi).cumsum()]
    previous_world = dict.fromkeys(METHODS)
    previous_index = None
    resets = np.zeros(len(recording.indices), dtype=bool)
    if recording.sensor_stride is not None:
        resets[1:] = np.diff(recording.indices) > recording.sensor_stride
    choices_by_frame = _plans(recording.deltas, recording.poses, configured, resets)

    for position, (index, pose, choices) in enumerate(zip(recording.indices, recording.poses, choices_by_frame)):
        if resets[position]:
            previous_index = None
            previous_world = dict.fromkeys(METHODS)
        if previous_index is None:
            stratum = "initial"
        elif yaw_travel[index] - yaw_travel[previous_index] >= turn_threshold_rad - 1e-12:
            stratum = "turn"
        elif expert_arc[index] - expert_arc[previous_index] < STATIONARY_DISTANCE_M:
            stratum = "stationary"
        else:
            stratum = "straight"

        expert_prefix = _sample(expert_xy[index:], expert_arc[index:] - expert_arc[index], expert_stations)
        prefix_errors, expert_errors, rejections = {}, {}, {}
        for method, (path, reason) in choices.items():
            world = _world_path(path, pose)
            prefix_errors[method] = _prefix_error(previous_world[method], path, pose, prefix_stations)
            predicted = None if world is None else _sample(world, _arc(world), expert_stations)
            expert_errors[method] = _distance(expert_prefix, predicted)
            rejections[method] = reason
            previous_world[method] = world

        boundary = None
        if previous_index is not None and recording.plan_sources is not None:
            sources = recording.plan_sources
            boundary = "within_plan" if sources[position] == sources[position - 1] else "replan"
        yield ObservationScore(stratum, previous_index is not None, expert_prefix is not None,
                               prefix_errors, expert_errors, rejections, int(index), previous_index, boundary)
        previous_index = int(index)


def _mean(values):
    return float(np.mean(values)) if len(values) else None


def _score_summary(rows):
    all_prefix = [row.prefix_errors for row in rows]
    all_expert = [row.expert_errors for row in rows]
    joint_prefix = [values for values in all_prefix if all(value is not None for value in values.values())]
    joint_expert = [values for values in all_expert if all(value is not None for value in values.values())]
    frame_count = len(rows)
    variants = {}
    for method in METHODS:
        reasons = Counter(row.rejections[method] for row in rows if row.rejections[method] is not None)
        rejected = sum(reasons.values())
        variants[method] = {
            "rejected_frames": rejected,
            "rejection_reasons": dict(reasons),
            "rejection_rate": rejected / frame_count if frame_count else None,
            "available_prefix_pairs": sum(values[method] is not None for values in all_prefix),
            "available_expert_frames": sum(values[method] is not None for values in all_expert),
            "prefix_pair_count": len(joint_prefix),
            "expert_frame_count": len(joint_expert),
            "prefix_error_m": _mean([values[method] for values in joint_prefix]),
            "expert_error_m": _mean([values[method] for values in joint_expert]),
        }
    return {
        "frames": frame_count,
        "adjacent_pairs": sum(row.has_previous for row in rows),
        "expert_horizon_frames": sum(row.has_expert_horizon for row in rows),
        "joint_prefix_pairs": len(joint_prefix),
        "joint_expert_frames": len(joint_expert),
        "variants": variants,
    }


def _scene_metrics(by_scene, metric):
    scene_values = []
    route_count = 0
    for routes in by_scene.values():
        vectors = [[route["variants"][method][metric] for method in METHODS] for route in routes]
        matched = [vector for vector in vectors if all(value is not None for value in vector)]
        if matched:
            route_count += len(matched)
            scene_values.append(np.mean(matched, axis=0))
    return np.asarray(scene_values).reshape(-1, len(METHODS)), route_count


def _paired_comparisons(scene_values, rng, replicates, labels=METHODS):
    scene_count = len(scene_values)
    bootstrap = None
    if scene_count >= 2 and replicates:
        indices = rng.integers(scene_count, size=(replicates, scene_count))
        bootstrap = scene_values[indices].mean(axis=1)
    comparisons = {}
    for left, right in combinations(range(len(labels)), 2):
        ci = None
        if bootstrap is not None:
            ci = np.percentile(bootstrap[:, right] - bootstrap[:, left], [2.5, 97.5]).tolist()
        comparisons[f"{labels[right]}_minus_{labels[left]}"] = {
            "difference": _mean(scene_values[:, right] - scene_values[:, left]),
            "ci95": ci,
        }
    return comparisons


def _aggregate(routes, stratum, rng, replicates):
    by_scene = defaultdict(list)
    for route in routes:
        by_scene[route["scene_id"]].append(route["strata"][stratum])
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
                "prefix_pair_count", "expert_frame_count",
            )},
            "rejection_reasons": dict(reasons),
        }

    report["paired_comparisons"] = {}
    for metric in ("prefix_error_m", "expert_error_m", "rejection_rate"):
        scene_values, route_count = _scene_metrics(by_scene, metric)
        for column, method in enumerate(METHODS):
            report["variants"][method][metric] = _mean(scene_values[:, column])
        report["paired_comparisons"][metric] = {
            "routes": route_count,
            "scenes": len(scene_values),
            "differences": _paired_comparisons(scene_values, rng, replicates),
        }
    return report


def replay(recordings, configured=None, *, horizon_m=0.5, expert_horizon_m=0.5,
           turn_threshold_deg=30.0, bootstrap_replicates=2000, seed=0):
    """Summarize matched observation pairs and expert prefixes, grouped by scene and route."""
    if not all(np.isfinite(value) and value > 0 for value in (horizon_m, expert_horizon_m, turn_threshold_deg)):
        raise ValueError("Horizons and turn threshold must be positive and finite")
    if type(bootstrap_replicates) is not int or bootstrap_replicates < 0 or type(seed) is not int or seed < 0:
        raise ValueError("Bootstrap replicates and seed must be nonnegative integers")
    if configured is None:
        configured = TrajectorySelector.from_settings({"continuity": {}}, "cpu")
    if configured.continuity is None or configured.risk is not None:
        raise ValueError("Configure the continuity selector without risk")
    if configured.samples not in (None, SAMPLE_COUNT):
        raise ValueError(f"The recordings and all methods require {SAMPLE_COUNT} proposals per frame")

    prefix_stations = np.linspace(horizon_m / STATION_COUNT, horizon_m, STATION_COUNT)
    expert_stations = np.linspace(expert_horizon_m / STATION_COUNT, expert_horizon_m, STATION_COUNT)
    routes = {}
    for path in recordings:
        recording = _read_recording(path)
        key = (recording.scene_id, recording.route_id)
        if key in routes:
            raise ValueError(f"Duplicate scene/route pair {key!r}")
        rows = list(_record_scores(recording, configured, prefix_stations, expert_stations,
                                  np.deg2rad(turn_threshold_deg)))
        routes[key] = {
            "scene_id": recording.scene_id,
            "route_id": recording.route_id,
            "recording": str(path),
            "sensor_stride": recording.sensor_stride,
            "plan_stride": recording.plan_stride,
            "strata": {name: _score_summary([row for row in rows
                                            if name in ("all", row.stratum, row.plan_boundary)])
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
        "stationary_distance_m": STATIONARY_DISTANCE_M,
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_seed": seed,
        "continuity": vars(configured.continuity),
        "min_length_m": configured.min_length_m,
        "max_step_m": configured.max_step_m,
        "definitions": {
            "prefix_error_m": "Mean position gap at equal arc lengths after projecting the current pose onto the previous plan.",
            "expert_error_m": "Mean world position gap at equal arc lengths forward from the recorded observation index.",
            "turn": "Accumulated absolute wrapped expert yaw change between adjacent recorded observations.",
            "stationary": "Less than stationary_distance_m of expert XY travel between observations, below the turn threshold.",
            "adjacency": "A gap larger than sensor_stride starts a new segment. Older recordings use successive retained observations.",
            "replan": "Adjacent observations with different recorded plan source indices.",
            "within_plan": "Adjacent observations with the same recorded plan source index.",
            "matching": "Prefix and expert errors use their respective intersection of available observations across all methods.",
            "aggregation": "Average within route, then equally across routes within scene, then equally across scenes.",
            "bootstrap": "Paired percentile intervals resample scenes as clusters and require at least two measured scenes.",
        },
        "scene_count": len({route["scene_id"] for route in ordered}),
        "route_count": len(ordered),
        "strata": {name: _aggregate(ordered, name, rng, bootstrap_replicates) for name in STRATA},
        "routes": ordered,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", required=True, type=Path, help="One NPZ per route")
    parser.add_argument("--config", type=Path, help="Optional continuity-only selector JSON")
    parser.add_argument("--horizon-m", default=0.5, type=float, help="Cross-frame prefix arc length")
    parser.add_argument("--expert-horizon-m", default=0.5, type=float, help="Expert path arc length")
    parser.add_argument("--turn-threshold-deg", default=30.0, type=float)
    parser.add_argument("--bootstrap-replicates", default=2000, type=int)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        configured = None
        if args.config:
            settings = json.loads(args.config.read_text(encoding="utf-8"))
            if not isinstance(settings, dict) or "continuity" not in settings or "risk" in settings:
                raise ValueError("--config must supply only the continuity selector branch")
            configured = TrajectorySelector.from_settings(settings, "cpu")
        report = replay(args.input, configured, horizon_m=args.horizon_m, expert_horizon_m=args.expert_horizon_m,
                        turn_threshold_deg=args.turn_threshold_deg, bootstrap_replicates=args.bootstrap_replicates,
                        seed=args.seed)
        output = json.dumps(report, indent=2, allow_nan=False)
        if args.output:
            args.output.write_text(output + "\n", encoding="utf-8")
        else:
            print(output)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
