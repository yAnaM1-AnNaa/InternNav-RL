"""Compare offline turn response at a fixed station on recorded N1 paths."""

import argparse
import json
import sys
from collections import defaultdict
from contextlib import nullcontext, redirect_stdout
from dataclasses import dataclass
from pathlib import Path

import numpy as np

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

with redirect_stdout(sys.stderr) if __name__ == "__main__" else nullcontext():
    from scripts.eval.compare_prefix import AdaptivePrefixConfig, _plans
    from scripts.eval.compare_recordings import _same_poses
    from scripts.eval.moving_replay import TrajectorySelector, _arc, _paired_comparisons, _read_recording, _sample
    from scripts.eval.paired_prefix import _recording_paths


METHODS = ("a_default_mean", "b_default_mean", "b_adaptive_prefix")
MOTION = ("all", "turn", "straight")
PHASES = ("replan", "within_plan", "initial", "boundary_mismatch", "unknown_plan_phase")
STRATA = (*MOTION, *PHASES, *(f"{motion}/{phase}" for motion in MOTION[1:] for phase in PHASES))
HORIZON_M = 0.5
TURN_DEG = 20.0
STRAIGHT_DEG = 5.0
LOW_TURN_FRACTION = 0.5
METRICS = ("abs_heading_error_deg", "low_turn_rate", "opposite_direction_rate")


@dataclass(frozen=True)
class Frame:
    phase: str
    expert_heading: float | None
    estimates: tuple

    @property
    def turn(self):
        return self.expert_heading is not None and abs(self.expert_heading) >= TURN_DEG - 1e-10

    @property
    def straight(self):
        return self.expert_heading is not None and abs(self.expert_heading) <= STRAIGHT_DEG + 1e-10


def _signed_degrees(angle_rad):
    return float(np.rad2deg((angle_rad + np.pi) % (2 * np.pi) - np.pi))


def _heading(path, arc, yaw=0.0):
    if path is None:
        return None
    sample = _sample(path, arc, [HORIZON_M])
    if sample is None:
        return None
    chord = sample[0] - path[0]
    if not np.isfinite(chord).all() or np.linalg.norm(chord) <= 1e-6:
        return None
    return _signed_degrees(np.arctan2(chord[1], chord[0]) - yaw)


def _predictions(recording, configured, adaptive_config=None):
    resets = np.zeros(len(recording.indices), dtype=bool)
    if recording.sensor_stride is not None:
        resets[1:] = np.diff(recording.indices) > recording.sensor_stride
    config = adaptive_config if adaptive_config is not None else AdaptivePrefixConfig(max_blend=0.0)
    methods = ("default_mean", "adaptive_prefix") if adaptive_config is not None else ("default_mean",)
    for paths in _plans(recording.deltas, recording.poses, resets, configured, config):
        estimates = []
        for method in methods:
            path = paths[method]
            estimates.append(_heading(path, _arc(path)) if path is not None else None)
        yield tuple(estimates)


def _phase(a, b, position_a, position_b, index):
    if a.plan_sources is None or b.plan_sources is None:
        return "unknown_plan_phase"
    starts = (a.plan_sources[position_a] == index, b.plan_sources[position_b] == index)
    if starts[0] != starts[1]:
        return "boundary_mismatch"
    if not starts[0]:
        return "within_plan"
    return "initial" if index == 0 else "replan"


def _route_rows(a, b, configured, adaptive_config, same_directory):
    if not _same_poses(a.expert_poses, b.expert_poses):
        raise ValueError(f"{a.scene_id}/{a.route_id} has different expert observation trajectories")
    indices, ia, ib = np.intersect1d(a.indices, b.indices, assume_unique=True, return_indices=True)
    if not _same_poses(a.poses[ia], b.poses[ib]):
        raise ValueError(f"{a.scene_id}/{a.route_id} has different sensor poses on common observations")
    if not len(indices):
        return []
    predictions_b = list(_predictions(b, configured, adaptive_config))
    predictions_a = ([estimates[:1] for estimates in predictions_b] if same_directory
                     else list(_predictions(a, configured)))
    expert = b.expert_poses[:, :2]
    arc = _arc(expert)
    return [
        Frame(
            _phase(a, b, position_a, position_b, index),
            _heading(expert[index:], arc[index:] - arc[index], b.poses[position_b, 2]),
            (*predictions_a[position_a], *predictions_b[position_b]),
        )
        for index, position_a, position_b in zip(indices, ia, ib, strict=True)
    ]


def _groups(rows):
    groups = {name: [] for name in STRATA}
    for frame in rows:
        groups["all"].append(frame)
        groups[frame.phase].append(frame)
        motion = "turn" if frame.turn else "straight" if frame.straight else None
        if motion is not None:
            groups[motion].append(frame)
            groups[f"{motion}/{frame.phase}"].append(frame)
    return groups


def _score(estimates, reference, metric):
    if metric == "abs_heading_error_deg":
        return np.abs((estimates - reference + 180.0) % 360.0 - 180.0)
    if metric == "low_turn_rate":
        return np.abs(estimates) < LOW_TURN_FRACTION * abs(reference)
    return np.sign(reference) * estimates < -1e-10


def _metric(routes, metric, rng, replicates):
    by_scene = defaultdict(list)
    events = np.zeros(len(METHODS), dtype=np.int64)
    matched_frames = 0
    for scene, rows in routes:
        matched = [
            _score(np.asarray(frame.estimates), frame.expert_heading, metric)
            for frame in rows
            if frame.expert_heading is not None and all(value is not None for value in frame.estimates)
            and (metric == "abs_heading_error_deg" or frame.turn)
        ]
        if matched:
            matched_frames += len(matched)
            by_scene[scene].append(np.mean(matched, axis=0))
            if metric != "abs_heading_error_deg":
                events += np.sum(matched, axis=0)
    scenes = np.asarray([np.mean(values, axis=0) for values in by_scene.values()]).reshape(-1, len(METHODS))
    means = scenes.mean(axis=0).tolist() if len(scenes) else [None] * len(METHODS)
    result = {
        "matched_frames": matched_frames,
        "matched_routes": sum(len(values) for values in by_scene.values()),
        "matched_scenes": len(scenes),
        "means": dict(zip(METHODS, means)),
        "paired_differences": _paired_comparisons(scenes, rng, replicates, METHODS),
    }
    if metric != "abs_heading_error_deg":
        result["events"] = dict(zip(METHODS, events.tolist()))
    return result


def _summarize(routes, rng, replicates):
    rows = [frame for _, frames in routes for frame in frames]
    return {
        "common_frames": len(rows),
        "reference_heading_frames": sum(frame.expert_heading is not None for frame in rows),
        "turn_frames": sum(frame.turn for frame in rows),
        "straight_frames": sum(frame.straight for frame in rows),
        "available_heading_frames": {
            method: sum(frame.expert_heading is not None and frame.estimates[column] is not None for frame in rows)
            for column, method in enumerate(METHODS)
        },
        **{metric: _metric(routes, metric, rng, replicates) for metric in METRICS},
    }


def compare(directory_a, directory_b, *, bootstrap_replicates=2000, seed=0, bearing_limit_deg=None,
            bearing_mode='scale'):
    """Score common frames after causal replay, with no time-lag inference."""
    if type(bootstrap_replicates) is not int or bootstrap_replicates < 0 or type(seed) is not int or seed < 0:
        raise ValueError("Bootstrap replicates and seed must be nonnegative integers")
    adaptive_config = AdaptivePrefixConfig(bearing_limit_deg=bearing_limit_deg, bearing_mode=bearing_mode)
    same_directory = Path(directory_a).resolve() == Path(directory_b).resolve()
    paths_a = _recording_paths(directory_a)
    paths_b = paths_a if same_directory else _recording_paths(directory_b)
    shared = sorted(paths_a.keys() & paths_b.keys())
    if not shared:
        raise ValueError("The directories have no common scene/route pairs")
    configured = TrajectorySelector.from_settings({"continuity": {}}, "cpu")
    rng = np.random.default_rng(seed)
    groups = {name: [] for name in STRATA}
    routes = []
    for scene, route in shared:
        a = _read_recording(paths_a[scene, route])
        b = a if same_directory else _read_recording(paths_b[scene, route])
        route_groups = _groups(_route_rows(a, b, configured, adaptive_config, same_directory))
        for name, rows in route_groups.items():
            groups[name].append((scene, rows))
        routes.append({
            "scene_id": scene,
            "route_id": route,
            "retained_frames_a": len(a.indices),
            "retained_frames_b": len(b.indices),
            "strata": {name: _summarize([(scene, rows)], rng, 0) for name, rows in route_groups.items()},
        })
    return {
        "horizon_m": HORIZON_M,
        "turn_threshold_deg": TURN_DEG,
        "straight_threshold_deg": STRAIGHT_DEG,
        "low_turn_fraction": LOW_TURN_FRACTION,
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_seed": seed,
        **({"bearing_limit_deg": bearing_limit_deg} if bearing_limit_deg is not None else {}),
        **({"bearing_mode": bearing_mode} if bearing_mode != 'scale' else {}),
        "methods": list(METHODS),
        "definitions": {
            "heading": "Signed chord angle from the current body yaw to the 0.5 m arc-length station; experts start at the matching observation index.",
            "abs_heading_error_deg": "Shortest circular absolute difference between the predicted and recorded signed heading.",
            "turn": "Absolute recorded heading is at least 20 degrees.",
            "straight": "Absolute recorded heading is at most 5 degrees.",
            "low_turn_rate": "Among matched turn frames, the magnitude of predicted heading is below half the magnitude of the recorded heading.",
            "opposite_direction_rate": "Among matched turn frames, the predicted nonzero signed heading is opposite to the recorded signed heading.",
            "plan_phase": "Replan requires both plan source indices to equal the current index above zero; within_plan requires both sources to precede it.",
            "matching": "Reconstruct each native stream before filtering; all methods and the reference must have a direction on the common index.",
            "aggregation": "Average within route, then equally across routes within scene, then equally across scenes. Paired intervals resample whole scenes.",
            "scope": "Offline geometric turn response on fixed recorded observations.",
        },
        "common_route_count": len(shared),
        "common_scene_count": len({scene for scene, _ in shared}),
        "only_a_routes": [list(key) for key in sorted(paths_a.keys() - paths_b.keys())],
        "only_b_routes": [list(key) for key in sorted(paths_b.keys() - paths_a.keys())],
        "strata": {name: _summarize(groups[name], rng, bootstrap_replicates) for name in STRATA},
        "routes": routes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path, required=True)
    parser.add_argument("--b", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bearing-limit-deg", type=float, help="Maximum adaptive bearing change at 0.5 m")
    parser.add_argument("--bearing-mode", choices=("scale", "rotate"), default="scale")
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        report = compare(args.a, args.b, bootstrap_replicates=args.bootstrap_replicates, seed=args.seed,
                         bearing_limit_deg=args.bearing_limit_deg, bearing_mode=args.bearing_mode)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
