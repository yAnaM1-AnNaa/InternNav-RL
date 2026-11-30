"""Shared, offline dataset contract for the three WalkRisk experiments."""

import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np


@contextmanager
def exclusive_writer(directory, name=".prepare.lock"):
    """An OS lock releases automatically if the laptop or the training process stops."""
    with (directory / name).open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"another process is writing {directory}") from exc
        yield


def cache_signature(index: Path):
    index = Path(index)
    metadata = index.parent / "metadata.json"
    return {
        "index_sha256": hashlib.sha256(index.read_bytes()).hexdigest(),
        "metadata_sha256": hashlib.sha256(metadata.read_bytes()).hexdigest() if metadata.is_file() else None,
    }


def read_index(path: Path) -> list[dict]:
    path = Path(path).resolve(strict=True)
    rows = []
    groups = {}
    ids = set()
    files = set()
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not all(
                isinstance(row.get(key), str) and row[key].strip() for key in ("id", "group", "split", "path")
            ):
                raise ValueError(f"{path}:{line_no}: expected string id, group, split and path")
            sample_id, group, split = row["id"], row["group"], row["split"]
            if split not in {"train", "val", "test"}:
                raise ValueError(f"{sample_id}: invalid split {split}")
            if groups.setdefault(group, split) != split:
                raise ValueError(f"{group}: group occurs in multiple splits")
            cache_path = (path.parent / row["path"]).resolve(strict=True)
            if sample_id in ids or cache_path in files:
                raise ValueError(f"{sample_id}: duplicate id or feature file")
            ids.add(sample_id)
            files.add(cache_path)
            rows.append(dict(row, _path=cache_path))
    if not rows:
        raise ValueError(f"{path}: empty cache index")
    return rows


def read_frame(row):
    with np.load(row["_path"], allow_pickle=False) as data:
        features = data["features"]
        valid = data["valid"]
        if features.ndim != 3 or features.dtype not in (np.float16, np.float32):
            raise ValueError(f"{row['id']}: expected floating H x W x C features")
        shape = features.shape[:2]
        if valid.shape != shape or not np.isin(valid, [0, 1]).all():
            raise ValueError(f"{row['id']}: invalid feature validity mask")
        result = dict(features=features, valid=valid.astype(bool, copy=False))
        for key in ("risk_grade", "weak_grade", "geom_grade", "teacher_risk", "depth_target", "depth_gt"):
            is_grade = key.endswith("grade")
            if key in data:
                plane = data[key]
            else:
                plane = np.zeros(shape, np.uint8) if is_grade else np.full(shape, np.nan, np.float32)
            if plane.shape != shape:
                raise ValueError(f"{row['id']}: {key} shape {plane.shape} != {shape}")
            if is_grade:
                allowed = (0, 1, 3) if key == "geom_grade" else (0, 1, 2, 3)
                if not np.isin(plane, allowed).all():
                    raise ValueError(f"{row['id']}: invalid {key} class ID")
                plane = plane.astype(np.uint8, copy=False)
            else:
                plane = plane.astype(np.float32, copy=False)
                if np.isinf(plane).any():
                    raise ValueError(f"{row['id']}: {key} contains infinity")
                if key == "teacher_risk" and ((plane < 0) | (plane > 1)).any():
                    raise ValueError(f"{row['id']}: teacher risk outside [0, 1]")
                if key.startswith("depth_") and (plane <= 0).any():
                    raise ValueError(f"{row['id']}: missing depth must be NaN")
            result[key] = plane
    return result


class CachedFrames:
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        import torch

        row = self.rows[index]
        frame = {key: torch.from_numpy(value) for key, value in read_frame(row).items()}
        return dict(frame, id=row["id"], group=row["group"])
