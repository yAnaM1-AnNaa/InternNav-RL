"""Export paired N1 world-frame trajectory traces for a local replay viewer."""

import argparse
import json
import sys
from contextlib import nullcontext, redirect_stdout
from dataclasses import dataclass
from pathlib import Path

import numpy as np

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

with redirect_stdout(sys.stderr) if __name__ == "__main__" else nullcontext():
    from scripts.eval.compare_prefix import AdaptivePrefixConfig, _plans
    from scripts.eval.compare_recordings import _same_poses
    from scripts.eval.moving_replay import (
        STATION_COUNT,
        TrajectorySelector,
        _arc,
        _distance,
        _prefix_error,
        _read_recording,
        _sample,
        _world_path,
    )
    from scripts.eval.paired_prefix import _recording_paths, _recording_times


REPLAY_HZ = 6
HORIZON_M = 0.5
STATIONS = np.linspace(HORIZON_M / STATION_COUNT, HORIZON_M, STATION_COUNT)


@dataclass(frozen=True)
class PathFrame:
    path: np.ndarray | None
    raw: np.ndarray | None
    previous_index: int | None
    expert_error: float | None
    prefix_error: float | None


def _input_files(directory):
    directory = Path(directory)
    recordings = _recording_paths(directory) if any(directory.glob("*.npz")) else {}
    sidecars = {key: path.with_suffix(".json") for key, path in recordings.items() if path.with_suffix(".json").is_file()}
    matched = set(sidecars.values())
    for path in sorted(directory.glob("*.json")):
        if path in matched:
            continue
        metadata = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(metadata, dict) or not {"scene_id", "route_id", "events"} <= metadata.keys():
            continue
        key = (str(metadata["scene_id"]), str(metadata["route_id"]))
        if key in sidecars:
            raise ValueError(f"{directory} contains duplicate plan logs for {key!r}")
        sidecars[key] = path
    if not recordings and not sidecars:
        raise ValueError(f"{directory} contains no route recordings or plan logs")
    return recordings, sidecars


def _events(path, frame_count):
    if path is None:
        return {}
    metadata = json.loads(path.read_text(encoding="utf-8"))
    events = {}
    for entry in metadata.get("events", []):
        index = entry["index"]
        stamp = entry.get("source_time")
        reply = entry.get("answer", entry.get("first"))
        if type(index) is not int or not 0 <= index < frame_count or index in events:
            raise ValueError(f"{path} contains an invalid or duplicate plan index {index!r}")
        if stamp is not None and (type(stamp) not in (int, float) or not np.isfinite(stamp)):
            raise ValueError(f"{path} contains an invalid sensor timestamp at frame {index}")
        if reply is not None and not isinstance(reply, str):
            raise ValueError(f"{path} contains a non-text reply at frame {index}")
        events[index] = (reply, stamp)
    return events


def _timeline(recording_path_a, a, events_a, recording_path_b, b, events_b, frame_count):
    measured = {}
    for path, recording, events in ((recording_path_a, a, events_a), (recording_path_b, b, events_b)):
        stamps, _ = _recording_times(path, recording) if recording is not None else ({}, None)
        event_stamps = {index: stamp for index, (_, stamp) in events.items() if stamp is not None}
        for index, stamp in [*event_stamps.items(), *stamps.items()]:
            if index in measured and abs(measured[index] - stamp) > 1e-5:
                raise ValueError(f"Different capture timestamps at frame {index} in {recording_path_a} and {recording_path_b}")
            measured[index] = float(stamp)
    if not measured:
        return [index / REPLAY_HZ for index in range(frame_count)]
    first = min(measured)
    origin = measured[first] - first / REPLAY_HZ
    return [measured[index] - origin if index in measured else index / REPLAY_HZ for index in range(frame_count)]


def _path_frames(recording, method, configured, adaptive_config):
    if recording is None:
        return {}
    resets = np.zeros(len(recording.indices), dtype=bool)
    if recording.sensor_stride is not None:
        resets[1:] = np.diff(recording.indices) > recording.sensor_stride
    choices = _plans(recording.deltas, recording.poses, resets, configured, adaptive_config)
    expert = recording.expert_poses[:, :2]
    expert_arc = _arc(expert)
    previous_index = previous_world = None
    frames = {}
    for index, pose, reset, options in zip(recording.indices, recording.poses, resets, choices, strict=True):
        index = int(index)
        if reset:
            previous_index = previous_world = None
        path = options[method]
        world = _world_path(path, pose)
        reference = _sample(expert[index:], expert_arc[index:] - expert_arc[index], STATIONS)
        predicted = None if world is None else _sample(world, _arc(world), STATIONS)
        frames[index] = PathFrame(
            world,
            _world_path(options["default_mean"], pose),
            previous_index,
            _distance(reference, predicted),
            _prefix_error(previous_world, path, pose, STATIONS),
        )
        previous_index, previous_world = index, world
    return frames


def _paired_errors(first, second):
    if first is None or second is None:
        return None, None, None, None
    expert = (first.expert_error, second.expert_error)
    prefix = (first.prefix_error, second.prefix_error)
    if any(value is None or not np.isfinite(value) for value in expert):
        expert = (None, None)
    if (first.previous_index is None or first.previous_index != second.previous_index
            or any(value is None or not np.isfinite(value) for value in prefix)):
        prefix = (None, None)
    return (*expert, *prefix)


def _reply_trace(recording, events, frame_count):
    positions = {} if recording is None else {int(index): position for position, index in enumerate(recording.indices)}
    active_source = active_reply = None
    for index in range(frame_count):
        if index in events:
            active_source = index
            active_reply = events[index][0]
        source, reply = active_source, active_reply
        if index in positions:
            position = positions[index]
            if recording.plan_sources is not None:
                source = int(recording.plan_sources[position])
                if source in events:
                    reply = events[source][0]
                elif source != active_source:
                    reply = None
            if recording.replies is not None:
                reply = str(recording.replies[position])
        yield source, reply


def _coordinates(path):
    return None if path is None else np.round(path, 4).tolist()


def _route(scene, route, recording_path_a, sidecar_a, recording_path_b, sidecar_b, configured):
    a = None if recording_path_a is None else _read_recording(recording_path_a)
    b = None if recording_path_b is None else _read_recording(recording_path_b)
    if a is not None and b is not None:
        if not _same_poses(a.expert_poses, b.expert_poses):
            raise ValueError(f"{recording_path_a} and {recording_path_b} have different expert observation trajectories")
        _, ia, ib = np.intersect1d(a.indices, b.indices, assume_unique=True, return_indices=True)
        if not _same_poses(a.poses[ia], b.poses[ib]):
            raise ValueError(f"{recording_path_a} and {recording_path_b} have different sensor poses on common observations")
    poses = (b if b is not None else a).expert_poses
    events_a, events_b = _events(sidecar_a, len(poses)), _events(sidecar_b, len(poses))
    times = _timeline(recording_path_a, a, events_a, recording_path_b, b, events_b, len(poses))
    frames_a = _path_frames(a, "default_mean", configured, AdaptivePrefixConfig(max_blend=0.0))
    frames_b = _path_frames(b, "adaptive_prefix", configured, AdaptivePrefixConfig())
    replies = _reply_trace(b, events_b, len(poses))
    frames = []
    for index, (pose, stamp, (source, reply)) in enumerate(zip(poses, times, replies, strict=True)):
        frame_a, frame_b = frames_a.get(index), frames_b.get(index)
        a_expert, b_expert, a_prefix, b_prefix = _paired_errors(frame_a, frame_b)
        frames.append({
            "i": index,
            "t": stamp,
            "pose": _coordinates(pose),
            "a": _coordinates(frame_a.path) if frame_a is not None else None,
            "b": _coordinates(frame_b.path) if frame_b is not None else None,
            "raw": _coordinates(frame_b.raw) if frame_b is not None else None,
            "source": source,
            "reply": reply,
            "aExpert": a_expert,
            "bExpert": b_expert,
            "aPrefix": a_prefix,
            "bPrefix": b_prefix,
        })
    return {"scene": scene, "route": route, "frames": frames}


def export(directory_a, directory_b):
    """Keep every recorded pose and each policy's original history."""
    recordings_a, sidecars_a = _input_files(directory_a)
    recordings_b, sidecars_b = _input_files(directory_b)
    known_a = recordings_a.keys() | sidecars_a.keys()
    known_b = recordings_b.keys() | sidecars_b.keys()
    shared = sorted(known_a & known_b & (recordings_a.keys() | recordings_b.keys()))
    if not shared:
        raise ValueError("The directories have no common scene/route pairs with a recorded pose timeline")
    configured = TrajectorySelector.from_settings({"continuity": {}}, "cpu")
    return {
        "routes": [_route(*key, recordings_a.get(key), sidecars_a.get(key), recordings_b.get(key),
                          sidecars_b.get(key), configured) for key in shared],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path, required=True)
    parser.add_argument("--b", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        traces = export(args.a, args.b)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(traces, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            stream.write("\n")
        temporary.replace(args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
