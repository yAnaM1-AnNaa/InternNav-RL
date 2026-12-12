"""Compare NextDiT candidate selection variants on identical recorded S1 inputs."""

import argparse
import copy
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from internnav.model.utils.trajectory_selection import TrajectorySelector, _rotation


def _until(path, distance):
    arcs = np.r_[0.0, np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]
    return arcs, np.stack([np.interp(distance, arcs, value) for value in path.T], axis=-1)


def _cross_frame_error(previous_world, current, pose, horizon):
    old = (previous_world - pose[:2]) @ _rotation(pose[2])
    old_arc, _ = _until(old, [0])
    segments = np.diff(old, axis=0)
    fraction = np.clip(-np.sum(old[:-1] * segments, axis=1) / np.maximum(np.sum(segments**2, axis=1), 1e-12), 0, 1)
    nearest = old[:-1] + fraction[:, None] * segments
    index = np.argmin(np.linalg.norm(nearest, axis=1))
    cursor = old_arc[index] + fraction[index] * (old_arc[index + 1] - old_arc[index])
    if np.linalg.norm(nearest[index]) > 0.4 or cursor + horizon > old_arc[-1]:
        return None
    stations = np.linspace(horizon / 10, horizon, 10)
    current_arc, current_prefix = _until(current, stations)
    if current_arc[-1] < horizon:
        return None
    _, old_prefix = _until(old, cursor + stations)
    return float(np.linalg.norm(old_prefix - current_prefix, axis=1).mean())


def _read_recording(path, risk_enabled):
    with np.load(path, allow_pickle=False) as source:
        deltas, poses = source["deltas"], source["poses"]
        tokens = source["tokens"] if "tokens" in source else None
        labels = source["labels"] if "labels" in source else None
    if (deltas.ndim != 4 or deltas.shape[-1] != 3 or min(deltas.shape[:3]) < 1
            or poses.shape != (len(deltas), 3) or not np.isfinite(poses).all()):
        raise ValueError(f"{path} must provide deltas [frame, sample, step, 3] and finite poses [frame, 3]")
    if risk_enabled and (tokens is None or tokens.shape != (len(deltas), 256, 384) or not np.isfinite(tokens).all()):
        raise ValueError(f"{path} must provide finite current-frame tokens [frame, 256, 384] for risk")
    if labels is not None and (labels.shape != (len(deltas), 16, 16) or not np.isin(labels, [-1, 0, 1]).all()):
        raise ValueError(f"{path} labels must be [frame, 16, 16] with values -1, 0 and 1")
    return deltas, poses, tokens, labels


def _variants(configured):
    neutral = copy.copy(configured)
    neutral.head = neutral.risk = neutral.continuity = None
    variants = {"default_mean": None, "medoid": neutral}
    if configured.risk is not None:
        risk_only = copy.copy(configured)
        risk_only.continuity = None
        variants["risk_only"] = risk_only
    if configured.continuity is not None:
        continuity_only = copy.copy(configured)
        continuity_only.head = continuity_only.risk = None
        variants["continuity_only"] = continuity_only
    if configured.risk is not None and configured.continuity is not None:
        variants["combined"] = configured
    return variants


def _average(values):
    return float(np.mean(values)) if values else None


def replay(recordings, configured, horizon=0.5):
    variants = _variants(configured)
    totals = {
        name: {"blocked": Counter(), "selection_ms": [], "successive_prefix_errors": [], "endpoints_m": [],
               "peak_cost": [], "unknown": [], "would_block": 0, "weak_label_obstacle": 0, "weak_label_coverage": []}
        for name in variants
    }
    frames = 0
    jointly_measured = {name: [] for name in variants}
    head_ms = []
    for path in recordings:
        deltas, poses, tokens, labels = _read_recording(path, configured.risk is not None)
        frames += len(deltas)
        previous = dict.fromkeys(variants)
        for selector in variants.values():
            if selector is not None:
                selector.reset()

        for index, (frame, pose) in enumerate(zip(deltas, poses)):
            grid = None
            if configured.risk is not None:
                start = perf_counter()
                grid = configured.predict_grid(torch.from_numpy(tokens[index]))
                head_ms.append(1000 * (perf_counter() - start))
            paths = np.pad((frame[..., :2].astype(np.float64) / 4.0).cumsum(axis=1), ((0, 0), (1, 0), (0, 0)))
            candidates = paths.copy()
            candidates[~np.isfinite(frame).all(axis=(1, 2))] = np.nan
            partial_errors = {}
            for name, selector in variants.items():
                stats = totals[name]
                start = perf_counter()
                if selector is None:
                    chosen = paths.mean(axis=0)
                    chosen = chosen if np.isfinite(chosen).all() else None
                    reason = "nonfinite_default_mean"
                else:
                    chosen = selector.choose(candidates, pose, grid)
                    reason = selector.stats["reason"]
                stats["selection_ms"].append(1000 * (perf_counter() - start))
                if chosen is None:
                    stats["blocked"][reason] += 1
                    previous[name] = None
                    continue
                stats["endpoints_m"].append(np.linalg.norm(chosen[-1]))
                if previous[name] is not None:
                    error = _cross_frame_error(previous[name], chosen, pose, horizon)
                    if error is not None:
                        partial_errors[name] = error
                        stats["successive_prefix_errors"].append(error)
                previous[name] = chosen @ _rotation(pose[2]).T + pose[:2]

                if grid is not None:
                    peak, _, unknown = configured._risk_metrics(chosen[None], grid)
                    stats["peak_cost"].append(peak[0])
                    stats["unknown"].append(unknown[0])
                    stats["would_block"] += int(
                        peak[0] >= configured.risk.threshold or unknown[0] > configured.risk.max_unknown_fraction
                    )
                    if labels is not None:
                        label = labels[index]
                        obstacle, _, unlabelled = configured._risk_metrics(chosen[None], label, label >= 0)
                        stats["weak_label_obstacle"] += int(obstacle[0] > 0)
                        stats["weak_label_coverage"].append(1 - unlabelled[0])
            if len(partial_errors) == len(variants):
                for name, error in partial_errors.items():
                    jointly_measured[name].append(error)

    return {
        "frames": frames,
        "recordings": [str(path) for path in recordings],
        "prefix_horizon_m": horizon,
        "head_ms_mean": _average(head_ms),
        "variants": {
            name: {
                "proposals_returned": len(stats["endpoints_m"]),
                "blocked": dict(stats["blocked"]),
                "selection_ms_mean": _average(stats["selection_ms"]),
                "selection_ms_p95": float(np.percentile(stats["selection_ms"], 95)),
                "endpoint_distance_m": _average(stats["endpoints_m"]),
                "successive_prefix_pair_count": len(stats["successive_prefix_errors"]),
                "successive_prefix_error_m": _average(stats["successive_prefix_errors"]),
                "joint_prefix_pair_count": len(jointly_measured[name]),
                "joint_prefix_error_m": _average(jointly_measured[name]),
                "head_peak_cost": _average(stats["peak_cost"]),
                "head_unknown_fraction": _average(stats["unknown"]),
                "would_be_rejected_by_head": stats["would_block"] if stats["peak_cost"] else None,
                "weak_label_obstacle_encounters": (
                    stats["weak_label_obstacle"] if stats["weak_label_coverage"] else None
                ),
                "weak_label_observed_fraction": _average(stats["weak_label_coverage"]),
            }
            for name, stats in totals.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", required=True, type=Path, help="One NPZ per episode")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--horizon-m", default=0.5, type=float)
    parser.add_argument("--threads", default=1, type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not np.isfinite(args.horizon_m) or args.horizon_m <= 0 or args.threads < 1:
        parser.error("--horizon-m and --threads must be positive")
    torch.set_num_threads(args.threads)
    configured = TrajectorySelector.from_file(args.config, "cpu")
    if configured is None:
        parser.error("Configure at least one selector branch")
    report = replay(args.input, configured, args.horizon_m)
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
