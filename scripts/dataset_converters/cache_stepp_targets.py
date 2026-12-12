"""Cache DualVLN's current-frame tokens with aligned, normalized STEPP teacher costs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open

from internnav.model.encoder.depth_anything.depth_anything_v2.dinov2 import DINOv2


def rgb_backbone(checkpoint, device):
    prefix = 'model.rgb_model.'
    if checkpoint.is_dir():
        weights = json.loads((checkpoint / 'model.safetensors.index.json').read_text())['weight_map']
        files = sorted({checkpoint / value for key, value in weights.items() if key.startswith(prefix)})
    else:
        files = [checkpoint]
    state = {}
    for path in files:
        with safe_open(path, framework='pt', device='cpu') as shard:
            state.update({k[len(prefix):]: shard.get_tensor(k) for k in shard.keys() if k.startswith(prefix)})
    model = DINOv2(model_name='vits')
    model.load_state_dict(state, strict=True)
    return model.float().eval().requires_grad_(False).to(device)


def area_weights(length, tiles=16):
    """Exact overlap of source pixels and uniform patch cells, including fractional edges."""
    edges = np.linspace(0, length, tiles + 1)[:, None]
    origin = np.arange(length)[None, :]
    overlap = np.minimum(origin + 1, edges[1:]) - np.maximum(origin, edges[:-1])
    return np.maximum(0, overlap) * (tiles / length)


def patch_costs(raw):
    if raw.ndim != 2 or min(raw.shape) < 16:
        raise ValueError('Expected an aligned 2D STEPP MSE map at least 16 by 16')
    y, x = map(area_weights, raw.shape)
    observed = np.isfinite(raw)
    coverage = y @ observed.astype(float) @ x.T
    values = y @ np.where(observed, np.clip(raw, 0, 10) / 10, 0.) @ x.T
    return np.divide(values, coverage, out=np.full_like(values, np.nan), where=coverage >= .8)


@torch.inference_mode()
def cache(manifest, checkpoint, output, device):
    model = rgb_backbone(checkpoint, device)
    mean = torch.tensor([.485, .456, .406], device=device)[:, None, None]
    std = torch.tensor([.229, .224, .225], device=device)[:, None, None]
    tokens, costs, scenes = [], [], []
    with manifest.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            scene = row['scene_id'].strip()
            if not scene:
                raise ValueError('Each row needs a split group in scene_id')
            with Image.open(manifest.parent / row['rgb']) as image:
                pixels = np.array(image.convert('RGB').resize((224, 224)))
            rgb = torch.as_tensor(pixels, device=device).float().permute(2, 0, 1) / 255.
            features = model.get_intermediate_layers(((rgb - mean) / std)[None])[0][0]
            if features.shape != (256, 384) or not torch.isfinite(features).all():
                raise ValueError('Invalid DualVLN output features')
            tokens.append(features.cpu().numpy())
            costs.append(patch_costs(np.load(manifest.parent / row['teacher_mse'], allow_pickle=False)))
            scenes.append(scene)
    if not scenes:
        raise ValueError('No frames in manifest')
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output, tokens=np.stack(tokens), costs=np.stack(costs).astype(np.float32),
                        valid=np.isfinite(costs), scenes=np.array(scenes))
    print(f'frames={len(scenes)} valid_patches={np.isfinite(costs).sum()} groups={sorted(set(scenes))}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True, help='CSV columns rgb,teacher_mse,scene_id')
    parser.add_argument('--checkpoint', type=Path, required=True, help='DualVLN directory or its RGB safetensors')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    cache(args.manifest, args.checkpoint, args.output, args.device)
