"""Compare per-path and batched interpolation on identical recorded float32 DiT outputs."""
import argparse
import time
from pathlib import Path

import numpy as np

from internnav.model.utils.adaptive_prefix import _arc, _sample, _spread
from scripts.eval.moving_replay import _read_recording
from scripts.eval.paired_prefix import _recording_paths
from scripts.eval.run_interactive import write_record


def reference(candidates, stations):
    """Measure proposal dispersion at equal travel distances, accounting for short proposals."""
    finite = (np.isfinite(candidates).all(axis=(1, 2)) & (candidates[:, 0] == 0).all(axis=1))
    samples = []
    for candidate in candidates[finite]:
        arc = _arc(candidate)
        samples.append(_sample(candidate, arc, stations))
    if len(samples) < 2:
        return np.zeros(len(stations))
    samples = np.asarray(samples)
    center = np.median(samples, axis=0)
    return np.median(np.linalg.norm(samples - center, axis=-1), axis=0)


def benchmark(directories):
    times = {'separate': [], 'batched': []}
    routines = [('separate', reference), ('batched', _spread)]
    stations = .9 * np.array([.15, .35, .60, .90])
    routes = frames = 0
    for directory in directories:
        files = _recording_paths(directory)
        if not files:
            raise ValueError('Missing trajectory data')
        routes += len(files)
        for _, path in sorted(files.items()):
            for frame in _read_recording(path).deltas:
                steps = frame[..., :2].astype(np.float64) / 4.
                candidates = np.pad(steps.cumsum(axis=1), ((0, 0), (1, 0), (0, 0)))
                if not frames:
                    for _, routine in routines:
                        routine(candidates, stations)
                samples = []
                for label, routine in routines:
                    start = time.perf_counter_ns()
                    result = routine(candidates, stations)
                    times[label].append((time.perf_counter_ns() - start) / 1000.)
                    samples.append(result)
                if not np.array_equal(*samples):
                    raise ValueError('Interpolation differs on a recorded frame')
                routines.reverse()
                frames += 1
    return dict(recordings=routes, frames=frames, exact=frames, numpy=np.__version__, stations_m=stations.tolist(),
                microseconds={k: dict(mean=float(np.mean(v)), median=float(np.median(v)),
                                      p95=float(np.percentile(v, 95))) for k, v in times.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recordings', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = benchmark(args.recordings)
    write_record(args.output, result)
    print(result)
