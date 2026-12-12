"""Distill official STEPP all-data RGB costs into scene-grouped IROS S1 training shards."""

import argparse
import json
import os
import re
import subprocess
from importlib import metadata
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import cv2
import numpy as np
import torch
from PIL import Image

from internnav.model.encoder.depth_anything.depth_anything_v2.dinov2 import DINOv2
from scripts.dataset_converters.cache_stepp_targets import patch_costs, rgb_backbone
from scripts.dataset_converters.iros_routes import file_digest
from scripts.eval.record_irostraj import eligible


SPLITS = ('train', 'dev', 'test')
DEFAULT_SPLITS = Path(__file__).resolve().parents[1] / 'eval/configs/iros_scene_split.json'
RGB_SIZE = 256
TEACHER_SIZE = 700
STUDENT_SIZE = 224
PATCH_SIZE = 14
FEATURE_DIM = 384
SLIC_COMPONENTS = 400
SLIC_COMPACTNESS = 15
SLIC_VERSION = '0.4.0'
STUDENT_GRID = STUDENT_SIZE // PATCH_SIZE


def make_segmenter(executable):
    if executable is None:
        try:
            from fast_slic import Slic

            version = metadata.version('fast-slic')
        except (ImportError, metadata.PackageNotFoundError) as error:
            raise RuntimeError(f'Install fast-slic=={SLIC_VERSION} or supply its native driver') from error
        if version != SLIC_VERSION:
            raise RuntimeError(f'Expected fast-slic=={SLIC_VERSION}, found {version}')

        # Reset centers for every image so batching and resume do not change the labels.
        return lambda bgr: Slic(num_components=SLIC_COMPONENTS, compactness=SLIC_COMPACTNESS).iterate(bgr)

    executable = executable.resolve(strict=True)

    def native(bgr):
        with TemporaryDirectory(prefix='iros-stepp-') as directory:
            root = Path(directory)
            bgr.tofile(root / 'frame.bgr')
            subprocess.run([str(executable), 'frame.bgr', 'labels.u16'], cwd=root, check=True)
            return np.fromfile(root / 'labels.u16', dtype='<u2').reshape(TEACHER_SIZE, TEACHER_SIZE)

    return native


def raw_costs(patches, labels, reconstruct):
    """Average 50×50 patch features by superpixel and project reconstruction MSE back to pixels."""
    if (
        labels.shape != (TEACHER_SIZE, TEACHER_SIZE)
        or labels.dtype.kind not in 'iu'
        or labels.min() < 0
        or labels.max() >= SLIC_COMPONENTS
    ):
        raise ValueError('fast-slic returned invalid labels')
    # STEPP uses nearest-neighbor downsampling of labels, with a sample at the top left of each tile.
    sampled = torch.as_tensor(labels[::PATCH_SIZE, ::PATCH_SIZE].ravel(), device=patches.device, dtype=torch.long)
    ids, members, counts = sampled.unique(return_inverse=True, return_counts=True)
    sums = patches.new_zeros((len(ids), FEATURE_DIM))
    sums.index_add_(0, members, patches)
    averages = sums / counts[:, None]
    mse = (reconstruct(averages) - averages).square().mean(dim=1)
    if not torch.isfinite(mse).all():
        raise ValueError('STEPP produced nonfinite reconstruction costs')
    mapping = np.full(SLIC_COMPONENTS, np.nan, dtype=np.float32)
    mapping[ids.cpu().numpy()] = mse.cpu().numpy()
    return mapping[labels]


class SteppFeatures:
    def __init__(self, dinov2, stepp, checkpoint, device, executable=None):
        self.segment = make_segmenter(executable)
        self.device = torch.device(device)
        self.teacher = DINOv2(model_name='vits')
        self.teacher.load_state_dict(torch.load(dinov2, map_location='cpu', weights_only=True), strict=True)

        # Published STEPP big_nn parameter names are model.0, model.2, and so on.
        widths = (FEATURE_DIM, 256, 128, 64, 32, 64, 128, 256, FEATURE_DIM)
        layers = []
        for in_features, out_features in zip(widths, widths[1:]):
            layers.extend([torch.nn.Linear(in_features, out_features), torch.nn.ReLU()])
        reconstructor = torch.nn.Module()
        reconstructor.model = torch.nn.Sequential(*layers[:-1])
        reconstructor.load_state_dict(torch.load(stepp, map_location='cpu', weights_only=True), strict=True)
        self.reconstruct = reconstructor.model
        for model in (self.teacher, self.reconstruct):
            model.float().eval().requires_grad_(False).to(self.device)
        self.student = rgb_backbone(checkpoint, self.device)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device, dtype=torch.float32)[None, :, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device, dtype=torch.float32)[None, :, None, None]

    def normalized(self, rgb):
        values = torch.as_tensor(rgb, device=self.device).permute(0, 3, 1, 2).float() / 255.0
        return (values - self.mean) / self.std

    @torch.inference_mode()
    def teacher_maps(self, rgb):
        images = np.stack(
            [cv2.resize(frame, (TEACHER_SIZE, TEACHER_SIZE), interpolation=cv2.INTER_LINEAR) for frame in rgb]
        )
        patches = self.teacher.get_intermediate_layers(self.normalized(images))[0]
        # STEPP feeds BGR to SLIC and RGB to DINOv2.
        return [
            raw_costs(tokens, self.segment(cv2.cvtColor(image, cv2.COLOR_RGB2BGR)), self.reconstruct)
            for image, tokens in zip(images, patches, strict=True)
        ]

    @torch.inference_mode()
    def __call__(self, rgb):
        images = np.stack([np.array(Image.fromarray(frame).resize((STUDENT_SIZE, STUDENT_SIZE))) for frame in rgb])
        tokens = self.student.get_intermediate_layers(self.normalized(images))[0].cpu().numpy()
        costs = np.stack([patch_costs(raw) for raw in self.teacher_maps(rgb)]).astype(np.float32)
        return tokens, costs


def _student_weight_paths(checkpoint):
    if checkpoint.is_file():
        return [checkpoint]
    index = checkpoint / 'model.safetensors.index.json'
    weights = json.loads(index.read_text(encoding='utf8'))['weight_map']
    files = {checkpoint / value for key, value in weights.items() if key.startswith('model.rgb_model.')}
    if not files:
        raise ValueError(f'No S1 RGB encoder in {index}')
    return sorted(files)


def _recipe(args):
    return {
        'protocol': 1,
        'dinov2_sha256': file_digest(args.dinov2),
        'stepp_sha256': file_digest(args.stepp),
        'student_sha256': [file_digest(path) for path in _student_weight_paths(args.checkpoint)],
        'slic': SLIC_VERSION,
        'slic_driver_sha256': file_digest(args.fast_slic_executable) if args.fast_slic_executable else None,
        'opencv': cv2.__version__,
        'torch': str(torch.__version__),
        'frame_stride': args.frame_stride,
        'batch_size': args.batch_size,
        'device': args.device,
    }


def _routes(routes, splits, split, scenes, limit):
    groups = json.loads(splits.read_text(encoding='utf8'))
    scene_ids = [scene for name in SPLITS for scene in groups.get(name, [])]
    if len(scene_ids) != len(set(scene_ids)) or any(not re.fullmatch(r'[A-Za-z0-9_]+', scene) for scene in scene_ids):
        raise ValueError('Expected distinct, valid scene IDs in the IROS splits')
    records = list(eligible(routes, splits, split, limit=limit, scenes=scenes))
    keys = [(row['scene_id'], row['route_id']) for row, _, _ in records]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate eligible IROS routes')
    if not records:
        raise ValueError('No eligible IROS routes')
    return records


def _publish(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False) as out:
        temporary = Path(out.name)
    try:
        with temporary.open('wb') as out:
            np.savez_compressed(out, **arrays)
        if os.name == 'nt':
            temporary.rename(path)
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def extract_route(row, folder, target, features, recipe, *, frame_stride, batch_size, resume):
    rgb = np.load(folder / 'rgb.npy', mmap_mode='r', allow_pickle=False)
    if rgb.shape != (row['frames'], RGB_SIZE, RGB_SIZE, 3) or rgb.dtype != np.uint8 or not len(rgb):
        raise ValueError(f'Invalid IROS uint8 RGB recording at {folder}: {rgb.shape} {rgb.dtype}')
    indices = np.arange(0, len(rgb), frame_stride, dtype=np.int64)
    provenance = json.dumps(
        {
            'extraction': recipe,
            'scene_id': row['scene_id'],
            'route_id': row['route_id'],
            'episode_id': str(row['capture_episode_id']),
            'archive_sha256': row['archive_sha256'],
            'route_frames': len(rgb),
        },
        sort_keys=True,
    )
    token_shape = (len(indices), STUDENT_GRID**2, FEATURE_DIM)
    cost_shape = (len(indices), STUDENT_GRID, STUDENT_GRID)
    if target.exists():
        if resume:
            with np.load(target, allow_pickle=False) as previous:
                if (
                    previous['provenance'].item() == provenance
                    and np.array_equal(previous['indices'], indices)
                    and previous['tokens'].shape == token_shape
                    and previous['costs'].shape == cost_shape
                    and previous['valid'].shape == cost_shape
                    and np.array_equal(previous['scenes'], np.repeat(row['scene_id'], len(indices)))
                ):
                    print(f'SKIP {target}', flush=True)
                    return
        raise ValueError(f'Existing shard at {target} requires --resume and the same extraction settings')

    tokens = np.empty(token_shape, dtype=np.float32)
    costs = np.empty(cost_shape, dtype=np.float32)
    for start in range(0, len(indices), batch_size):
        batch = indices[start : start + batch_size]
        token_batch, cost_batch = features(rgb[batch])
        if token_batch.shape != (len(batch), *token_shape[1:]) or not np.isfinite(token_batch).all():
            raise ValueError(f'Invalid S1 RGB tokens at {folder}, frame {batch[0]}')
        finite = np.isfinite(cost_batch)
        if (
            cost_batch.shape != (len(batch), *cost_shape[1:])
            or np.isinf(cost_batch).any()
            or ((cost_batch[finite] < 0) | (cost_batch[finite] > 1)).any()
        ):
            raise ValueError(f'Invalid STEPP costs at {folder}, frame {batch[0]}')
        tokens[start : start + len(batch)] = token_batch
        costs[start : start + len(batch)] = cost_batch

    valid = np.isfinite(costs)
    if not valid.any():
        raise ValueError(f'No valid STEPP patches at {folder}')
    _publish(
        target,
        tokens=tokens,
        costs=costs,
        valid=valid,
        scenes=np.repeat(row['scene_id'], len(indices)),
        indices=indices,
        provenance=provenance,
    )
    print(f'EXTRACTED {target} frames={len(indices)} valid_patches={valid.sum()}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--routes', type=Path, required=True, help='Output directory of iros_routes.py')
    parser.add_argument('--splits', type=Path, default=DEFAULT_SPLITS)
    parser.add_argument('--split', choices=SPLITS, required=True)
    parser.add_argument('--scenes', nargs='+')
    parser.add_argument('--limit-per-scene', type=int)
    parser.add_argument('--frame-stride', type=int, default=5, help='Use every Nth captured frame starting at zero')
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--dinov2', type=Path, required=True, help='Official dinov2_vits14_pretrain.pth')
    parser.add_argument('--stepp', type=Path, required=True, help='Official STEPP all-data big_nn checkpoint')
    parser.add_argument('--checkpoint', type=Path, required=True, help='DualVLN checkpoint directory or S1 RGB extract')
    parser.add_argument('--fast-slic-executable', type=Path, help='Native fast-slic 0.4.0 BGR-to-label driver')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true', help='Reuse completed shards with matching provenance')
    args = parser.parse_args()
    if min(args.frame_stride, args.batch_size, args.threads) < 1 or (
        args.limit_per_scene is not None and args.limit_per_scene < 1
    ):
        parser.error('Expected positive stride, batch size, thread count and route limit')

    records = _routes(args.routes, args.splits, args.split, args.scenes, args.limit_per_scene)
    torch.set_num_threads(args.threads)
    recipe = _recipe(args)
    features = SteppFeatures(args.dinov2, args.stepp, args.checkpoint, args.device, args.fast_slic_executable)
    for row, folder, _ in records:
        target = args.output / args.split / row['scene_id'] / f"{row['route_id']}.npz"
        extract_route(
            row,
            folder,
            target,
            features,
            recipe,
            frame_stride=args.frame_stride,
            batch_size=args.batch_size,
            resume=args.resume,
        )


if __name__ == '__main__':
    main()
