"""Compare direct STEPP reconstruction and a trained PatchHead on identical cached S1 patches."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

from internnav.model.utils.direct_stepp import load_direct_stepp
from internnav.model.utils.trajectory_selection import _PATCH_GRID, _TOKEN_DIM, PatchHead
from scripts.dataset_converters.iros_routes import file_digest
from scripts.train.train_stepp_head import _fit_threshold, _read_shard, _write_atomic


METHODS = ('direct_stepp', 'trained_patch_head')


def _load_patch_head(path):
    weights = torch.load(path, map_location='cpu', weights_only=True)
    hidden = weights.get('hidden_dim') if isinstance(weights, dict) else None
    if (
        type(hidden) is not int
        or not 1 <= hidden <= 4096
        or weights.get('model') != 'PatchHead'
        or weights.get('token_dim') != _TOKEN_DIM
        or tuple(weights.get('grid', ())) != _PATCH_GRID
    ):
        raise ValueError(f'Expected a trained DualVLN STEPP PatchHead at {path}')
    with torch.random.fork_rng(devices=[]):
        head = PatchHead(hidden).float()
    head.load_state_dict(weights['state_dict'], strict=True)
    return head.float().requires_grad_(False).eval()


def _shard_paths(inputs):
    paths = []
    for entry in inputs:
        entry = entry.resolve(strict=True)
        paths.extend(path.resolve(strict=True) for path in (entry.rglob('*.npz') if entry.is_dir() else [entry]))
    if not paths or len(set(paths)) != len(paths) or any(path.suffix != '.npz' for path in paths):
        raise ValueError('Provide a split directory or one or more unique NPZ shards for each split')
    return sorted(paths)


@dataclass(frozen=True)
class SplitPredictions:
    files: int
    frames: Counter
    unverified_teacher_shards: int
    by_scene: dict


@torch.inference_mode()
def _predict(paths, models, batch_size, direct_sha256):
    frames = Counter()
    by_scene = defaultdict(list)
    unverified = 0
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            provenance = json.loads(data['provenance'].item()) if 'provenance' in data else {}
        teacher_sha256 = provenance.get('extraction', {}).get('stepp_sha256')
        if teacher_sha256 is None:
            unverified += 1
        elif teacher_sha256 != direct_sha256:
            raise ValueError(f'STEPP checkpoint does not match teacher shard {path}')
        shard = _read_shard(path)
        frames.update(shard.scenes.tolist())
        for start in range(0, len(shard.scenes), batch_size):
            batch = slice(start, start + batch_size)
            features = torch.from_numpy(shard.tokens[batch])
            predictions = []
            for name, model in zip(METHODS, models, strict=True):
                scores = model(features).squeeze(-1).numpy()
                if (
                    scores.shape != shard.costs[batch].shape
                    or not np.isfinite(scores).all()
                    or ((scores < 0) | (scores > 1)).any()
                ):
                    raise ValueError(f'{name} produced invalid costs for {path}, batch starting at {start}')
                predictions.append(scores)
            scenes = shard.scenes[batch]
            # One row per teacher-valid patch, with both predictions on that exact patch.
            for scene in np.unique(scenes):
                mask = shard.valid[batch] & (scenes[:, None] == scene)
                if mask.any():
                    by_scene[str(scene)].append(
                        np.column_stack((shard.costs[batch][mask], *(p[mask] for p in predictions)))
                    )
    groups = {
        scene: np.concatenate(by_scene[scene]) if by_scene[scene] else np.empty((0, 3), dtype=np.float32)
        for scene in sorted(frames)
    }
    return SplitPredictions(len(paths), frames, unverified, groups)


def _classification(scores, positives, threshold):
    if threshold is None:
        return None
    high = scores >= threshold
    fp = int((high & ~positives).sum())
    fn = int((~high & positives).sum())
    positive = int(positives.sum())
    negative = len(positives) - positive
    fpr, fnr = (fp / negative if negative else None), (fn / positive if positive else None)
    return {
        'threshold': threshold,
        'false_positives': fp,
        'false_negatives': fn,
        'false_positive_rate': fpr,
        'false_negative_rate': fnr,
        'balanced_accuracy': 1 - (fpr + fnr) / 2 if fpr is not None and fnr is not None else None,
    }


def _dev_threshold(scores, positives):
    if not positives.any() or positives.all():
        return None
    fitted = _fit_threshold(scores, positives)
    fixed = _classification(scores, positives, 0.5)['balanced_accuracy']
    fitted_score = _classification(scores, positives, fitted)['balanced_accuracy']
    return 0.5 if fixed >= fitted_score - 1e-12 else fitted


def _summary(rows, frames, teacher_threshold, thresholds):
    teacher = rows[:, 0]
    positives = teacher >= teacher_threshold
    positive = int(positives.sum())
    negative = len(teacher) - positive
    result = {
        'frames': frames,
        'valid_teacher_patches': len(teacher),
        'teacher_positive_patches': positive,
        'teacher_negative_patches': negative,
    }
    teacher_ranks = rankdata(teacher) if len(teacher) and np.ptp(teacher) > 0 else None
    for col, name in enumerate(METHODS, start=1):
        scores = rows[:, col]
        ranks = rankdata(scores)
        spearman = (
            float(np.corrcoef(teacher_ranks, ranks)[0, 1]) if teacher_ranks is not None and np.ptp(ranks) > 0 else None
        )
        auroc = (
            (float(ranks[positives].sum()) - positive * (positive + 1) / 2) / (positive * negative)
            if positive and negative
            else None
        )
        result[name] = {
            'mae': float(np.abs(scores - teacher).mean(dtype=np.float64)) if len(teacher) else None,
            'spearman': spearman,
            'auroc': auroc,
            'fixed_0_5': _classification(scores, positives, 0.5),
            'dev_balanced': _classification(scores, positives, thresholds[name]),
        }
    return result


def evaluate(dev_paths, test_paths, stepp_path, head_path, *, teacher_threshold=0.5, batch_size=16):
    if not 0 < teacher_threshold <= 1 or batch_size < 1:
        raise ValueError('Expected teacher threshold in (0, 1] and positive batch size')
    if set(dev_paths) & set(test_paths):
        raise ValueError('Dev and test must use disjoint shard files')
    stepp_sha256 = file_digest(stepp_path)
    models = (load_direct_stepp(stepp_path), _load_patch_head(head_path))
    dev = _predict(dev_paths, models, batch_size, stepp_sha256)
    dev_rows = np.concatenate(list(dev.by_scene.values()))
    dev_positive = dev_rows[:, 0] >= teacher_threshold
    thresholds = {name: _dev_threshold(dev_rows[:, index], dev_positive) for index, name in enumerate(METHODS, start=1)}
    test = _predict(test_paths, models, batch_size, stepp_sha256)
    if set(dev.by_scene) & set(test.by_scene):
        raise ValueError('Dev and test must use disjoint scenes')

    report = {
        'definitions': {
            'direct_stepp': 'Released STEPP all-data MLP on individual S1 RGB patch tokens from the 224×224 encoder. '
            'Cost is feature reconstruction MSE divided by 10 and clipped to [0, 1].',
            'trained_patch_head': 'Frozen learned PatchHead on the same cached 224×224 S1 RGB features.',
            'teacher': 'Cached 16×16 costs from 700×700 vanilla DINOv2 and SLIC superpixel reconstruction, '
            'area-aggregated onto the S1 patch grid.',
            'binary_reference': 'Valid teacher costs at or above teacher_threshold are positive STEPP proxy labels.',
            'balanced_threshold': 'Selected independently for each model to maximize balanced accuracy on pooled dev '
            'patches, with 0.5 preferred when equally accurate. Reused across test scenes.',
        },
        'teacher_threshold': teacher_threshold,
        'dev_balanced_thresholds': thresholds,
        'dev_threshold_status': 'fit_on_dev'
        if all(t is not None for t in thresholds.values())
        else 'dev_requires_both_classes',
        'weights': {'direct_stepp_sha256': stepp_sha256, 'trained_patch_head_sha256': file_digest(head_path)},
    }
    for name, split, rows in (('dev', dev, dev_rows), ('test', test, np.concatenate(list(test.by_scene.values())))):
        report[name] = {
            'shards': split.files,
            'shards_without_teacher_checkpoint_hash': split.unverified_teacher_shards,
            'overall': _summary(rows, sum(split.frames.values()), teacher_threshold, thresholds),
            'scenes': {
                scene: _summary(patches, split.frames[scene], teacher_threshold, thresholds)
                for scene, patches in split.by_scene.items()
            },
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stepp', required=True, type=Path, help='Released STEPP all-data MLP checkpoint')
    parser.add_argument('--head', required=True, type=Path, help='Trained PatchHead head.pt')
    parser.add_argument('--dev', required=True, nargs='+', type=Path, help='Dev directory or NPZ shards')
    parser.add_argument('--test', required=True, nargs='+', type=Path, help='Test directory or NPZ shards')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--teacher-threshold', type=float, default=0.5)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
    dev, test = _shard_paths(args.dev), _shard_paths(args.test)
    if args.output.resolve() in {*dev, *test, args.stepp.resolve(), args.head.resolve()}:
        parser.error('--output must be separate from the input weights and shards')
    torch.set_num_threads(args.threads)
    report = evaluate(
        dev, test, args.stepp, args.head, teacher_threshold=args.teacher_threshold, batch_size=args.batch_size
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic(
        args.output, lambda path: path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf8')
    )
    print(f"Compared {report['test']['overall']['valid_teacher_patches']} test patches on CPU. Wrote {args.output}")


if __name__ == '__main__':
    main()
