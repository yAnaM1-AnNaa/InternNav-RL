"""Fit a DualVLN STEPP PatchHead from scene-labeled arrays of paired RGB tokens and teacher costs."""

import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.nn import functional as F

from internnav.model.utils.trajectory_selection import _PATCH_GRID, _TOKEN_DIM, PatchHead


_PATCH_COUNT = int(np.prod(_PATCH_GRID))


@dataclass(frozen=True)
class _Shard:
    path: Path
    scenes: np.ndarray
    tokens: np.ndarray
    costs: np.ndarray
    valid: np.ndarray
    labels: np.ndarray


def _read_shard(path):
    with np.load(path, allow_pickle=False) as data:
        tokens = data["tokens"]
        costs = data["costs"]
        scenes = data["scenes"]
        valid = data["valid"] if "valid" in data else np.isfinite(costs)
        labels = data["labels"] if "labels" in data else np.full(costs.shape, -1, dtype=np.int8)
    if costs.ndim != 3 or costs.shape[1:] != _PATCH_GRID or not len(costs):
        raise ValueError(f"{path}: costs must have shape [frame, 16, 16]")
    frames = len(costs)
    expected_tokens = ((frames, _PATCH_COUNT, _TOKEN_DIM), (frames, *_PATCH_GRID, _TOKEN_DIM))
    if tokens.shape not in expected_tokens or tokens.dtype.kind != "f" or not np.isfinite(tokens).all():
        raise ValueError(f"{path}: expected finite floating point tokens of shape [frame, 256, 384]")
    if (valid.shape != costs.shape or valid.dtype.kind != "b" or costs.dtype.kind != "f"
            or not np.isfinite(costs[valid]).all() or ((costs[valid] < 0) | (costs[valid] > 1)).any()):
        raise ValueError(f"{path}: valid must be a boolean mask and valid costs must be finite and in [0, 1]")
    if labels.shape != costs.shape or labels.dtype.kind not in "iu" or not np.isin(labels, (-1, 0, 1)).all():
        raise ValueError(f"{path}: labels must be integer grids with -1 (unknown), 0 (free), or 1 (obstacle)")
    if scenes.shape != (frames,) or scenes.dtype.kind != "U" or (np.char.strip(scenes) == "").any():
        raise ValueError(f"{path}: scenes must give a nonempty Unicode scene ID for each frame")
    return _Shard(
        path=path,
        scenes=np.char.strip(scenes),
        tokens=tokens.astype(np.float32, copy=False).reshape(frames, _PATCH_COUNT, _TOKEN_DIM),
        costs=np.where(valid, costs, 0).astype(np.float32).reshape(frames, _PATCH_COUNT),
        valid=valid.reshape(frames, _PATCH_COUNT),
        labels=labels.reshape(frames, _PATCH_COUNT),
    )


def _indices(shard, scenes):
    return np.flatnonzero(np.isin(shard.scenes, tuple(scenes)))


def _predict_frames(model, shard, indices, batch_size, device):
    for start in range(0, len(indices), batch_size):
        batch = indices[start : start + batch_size]
        features = torch.as_tensor(shard.tokens[batch], device=device)
        yield batch, model(features).squeeze(-1)


@torch.inference_mode()
def _predictions(model, shards, scenes, batch_size, device):
    predicted, costs, valid, labels = [], [], [], []
    frames = 0
    for shard in shards:
        indices = _indices(shard, scenes)
        for batch, scores in _predict_frames(model, shard, indices, batch_size, device):
            predicted.append(scores.flatten().cpu().numpy())
            costs.append(shard.costs[batch].ravel())
            valid.append(shard.valid[batch].ravel())
            labels.append(shard.labels[batch].ravel())
        frames += len(indices)
    return frames, *(np.concatenate(values) for values in (predicted, costs, valid, labels))


def _fit_threshold(scores, labels):
    if not ((labels == 0).any() and (labels == 1).any()):
        raise ValueError("Validation calibration requires both free and obstacle patches")
    order = np.argsort(scores, kind="stable")
    scores, labels = scores[order], labels[order]
    distinct = np.unique(scores)
    successor = np.nextafter(distinct, np.float32(np.inf))
    middle = ((distinct[:-1].astype(np.float64) + distinct[1:]) / 2).astype(np.float32)
    middle = np.maximum(middle, successor[:-1])
    thresholds = np.r_[distinct[0], middle, successor[-1]]
    thresholds = thresholds[(thresholds > 0) & (thresholds <= 1)]
    pass_count = np.searchsorted(scores, thresholds, side="left")
    free_before = np.r_[0, np.cumsum(labels == 0)]
    obstacle_before = np.r_[0, np.cumsum(labels == 1)]
    free_rate = free_before[pass_count] / free_before[-1]
    obstacle_rate = 1.0 - obstacle_before[pass_count] / obstacle_before[-1]
    objective = free_rate + obstacle_rate
    tied = np.flatnonzero(objective == objective.max())
    selected = tied[np.argmin(np.abs(thresholds[tied] - 0.5))]
    return float(thresholds[selected])


def _calibration_labels(costs, valid, geometry, teacher_threshold):
    if teacher_threshold is None:
        return geometry
    return np.where(valid, costs >= teacher_threshold, -1).astype(np.int8)


def _calibration_source(shards, val_scenes, teacher_threshold):
    allowed_classes = set()
    for shard in shards:
        allowed_classes.update(np.unique(shard.labels[_indices(shard, val_scenes)]))
    if {0, 1} <= allowed_classes:
        return "validation_geometry_labels", None
    if teacher_threshold is None:
        raise ValueError("Validation geometry lacks both classes. Supply --teacher-threshold for proxy calibration.")
    return "validation_teacher_cost_proxy", teacher_threshold


def _metrics(values, threshold, teacher_threshold, train_mean):
    frames, predicted, costs, valid, geometry = values
    labels = _calibration_labels(costs, valid, geometry, teacher_threshold)
    free, obstacle = labels == 0, labels == 1
    false_pass = int(np.sum(obstacle & (predicted < threshold)))
    false_block = int(np.sum(free & (predicted >= threshold)))
    free_count, obstacle_count = int(free.sum()), int(obstacle.sum())
    return {
        "frames": frames,
        "teacher_patches": int(valid.sum()),
        "teacher_mae": float(np.abs(predicted[valid] - costs[valid]).mean()) if valid.any() else None,
        "train_mean_teacher_mae": float(np.abs(train_mean - costs[valid]).mean()) if valid.any() else None,
        "scored_free_patches": free_count,
        "scored_obstacle_patches": obstacle_count,
        "false_pass_count": false_pass,
        "false_pass_rate": false_pass / obstacle_count if obstacle_count else None,
        "false_block_count": false_block,
        "false_block_rate": false_block / free_count if free_count else None,
    }


def _write_atomic(path, writer):
    with NamedTemporaryFile(dir=path.parent, delete=False) as staging:
        temporary = Path(staging.name)
    try:
        writer(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _file_description(shard):
    digest = hashlib.sha256()
    with shard.path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return {"path": str(shard.path), "sha256": digest.hexdigest(), "frames": len(shard.scenes)}


def train(
    inputs, output, val_scenes, *, test_scenes=(), teacher_threshold=None, seed=0, epochs=10, batch_size=16,
    hidden_dim=128, learning_rate=0.001, device="cpu",
):
    paths = [Path(path).resolve(strict=True) for path in inputs]
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("Provide one or more unique NPZ input paths")
    if min(epochs, batch_size, hidden_dim) < 1 or hidden_dim > 4096 or seed < 0:
        raise ValueError("Epochs and batch size must be positive, hidden size within [1, 4096] and seed nonnegative")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning rate must be finite and positive")
    if teacher_threshold is not None and not (0 < teacher_threshold <= 1):
        raise ValueError("teacher threshold must be within (0, 1]")
    shards = [_read_shard(path) for path in paths]
    all_scenes = {str(scene) for shard in shards for scene in shard.scenes}
    val_scenes, test_scenes = set(val_scenes), set(test_scenes)
    train_scenes = all_scenes - val_scenes - test_scenes
    if not train_scenes or not val_scenes or val_scenes & test_scenes or (val_scenes | test_scenes) - all_scenes:
        raise ValueError(f"Specify disjoint and present scene groups with nonempty train and validation: {sorted(all_scenes)}")
    threshold_source, teacher_threshold = _calibration_source(shards, val_scenes, teacher_threshold)

    training_indices = [_indices(shard, train_scenes) for shard in shards]
    train_patch_count = sum(int(shard.valid[indices].sum()) for shard, indices in zip(shards, training_indices))
    if not train_patch_count:
        raise ValueError("Training scenes contain no valid teacher patches")
    train_mean = sum(float(shard.costs[indices].sum(dtype=np.float64))
                     for shard, indices in zip(shards, training_indices)) / train_patch_count

    rng = np.random.default_rng(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        head = PatchHead(hidden_dim).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=learning_rate)
    history = []
    for epoch in range(epochs):
        loss_sum = 0.0
        for number in rng.permutation(len(shards)):
            shard = shards[number]
            indices = rng.permutation(training_indices[number])
            for batch, scores in _predict_frames(head, shard, indices, batch_size, device):
                valid = torch.as_tensor(shard.valid[batch], device=device)
                patch_count = int(valid.sum().item())
                if not patch_count:
                    continue
                costs = torch.as_tensor(shard.costs[batch], device=device)
                loss = F.huber_loss(scores[valid], costs[valid], delta=0.1)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.item()) * patch_count
        history.append({"epoch": epoch + 1, "teacher_huber": loss_sum / train_patch_count})

    head.eval()
    validation = _predictions(head, shards, val_scenes, batch_size, device)
    _, predictions, costs, valid, geometry = validation
    if not np.isfinite(predictions).all():
        raise ValueError("Training produced nonfinite predictions")
    labels = _calibration_labels(costs, valid, geometry, teacher_threshold)
    labeled = labels >= 0
    threshold = _fit_threshold(predictions[labeled], labels[labeled])
    metrics = {"validation": _metrics(validation, threshold, teacher_threshold, train_mean)}
    if test_scenes:
        test = _predictions(head, shards, test_scenes, batch_size, device)
        metrics["test"] = _metrics(test, threshold, teacher_threshold, train_mean)

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "inputs": [_file_description(shard) for shard in shards],
        "train_scenes": sorted(train_scenes),
        "validation_scenes": sorted(val_scenes),
        "test_scenes": sorted(test_scenes),
        "train_teacher_patches": train_patch_count,
        "train_teacher_mean": train_mean,
        "threshold": threshold,
        "threshold_source": threshold_source,
        "teacher_threshold": teacher_threshold,
        "config": {
            "seed": seed, "epochs": epochs, "batch_size": batch_size, "hidden_dim": hidden_dim,
            "learning_rate": learning_rate, "device": str(device), "numpy": np.__version__, "torch": str(torch.__version__),
        },
        "history": history,
        "metrics": metrics,
    }
    checkpoint = {
        "model": "PatchHead",
        "hidden_dim": hidden_dim,
        "token_dim": _TOKEN_DIM,
        "grid": _PATCH_GRID,
        "threshold": threshold,
        "threshold_source": threshold_source,
        "state_dict": {name: value.detach().cpu() for name, value in head.state_dict().items()},
    }
    _write_atomic(output / "head.pt", lambda path: torch.save(checkpoint, path))
    _write_atomic(output / "metrics.json",
                  lambda path: path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--val-scenes", nargs="+", required=True)
    parser.add_argument("--test-scenes", nargs="+", default=())
    parser.add_argument("--teacher-threshold", type=float)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    report = train(
        args.input, args.output, args.val_scenes, test_scenes=args.test_scenes, teacher_threshold=args.teacher_threshold,
        seed=args.seed, epochs=args.epochs, batch_size=args.batch_size, hidden_dim=args.hidden_dim,
        learning_rate=args.learning_rate, device=args.device,
    )
    print(json.dumps(report["metrics"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
