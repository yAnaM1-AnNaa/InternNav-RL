"""Hold the released STEPP MLP fixed and cross backbone, input grid and pooling."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.stats import rankdata, spearmanr

from scripts.dataset_converters.cache_stepp_targets import patch_costs
from scripts.dataset_converters.iros_stepp import SteppFeatures, raw_costs


def scores(y, x):
    y, x = np.asarray(y), np.asarray(x)
    positive = y >= .5
    n, m = positive.sum(), (~positive).sum()
    auc = None if not n or not m else (rankdata(x)[positive].sum() - n * (n + 1) * .5) / (n * m)
    return dict(mae=float(np.abs(x - y).mean()), spearman=float(spearmanr(y, x).statistic)
                if np.ptp(x) and np.ptp(y) else None, auc=float(auc) if auc is not None else None)


def same_grid_error(tokens, reconstructor):
    error = (tokens - reconstructor(tokens)).square().mean(-1).cpu().numpy()
    dim = int(np.sqrt(len(error)))
    return patch_costs(error.reshape(dim, dim))


@torch.inference_mode()
def variants(feature, rgb):
    inputs = np.stack([cv2.resize(im, (700, 700), interpolation=cv2.INTER_LINEAR) for im in rgb])
    small = np.stack([np.array(Image.fromarray(im).resize((224, 224))) for im in rgb])
    labels = [feature.segment(cv2.cvtColor(im, cv2.COLOR_RGB2BGR)) for im in inputs]
    result = {}
    for arch, encoder in [('dino', feature.teacher), ('sys1', feature.student)]:
        for size, batch in [(224, small), (700, inputs)]:
            tokens = encoder.get_intermediate_layers(feature.normalized(batch))[0]
            name = f'{arch}_{size}'
            result[name + '_patch'] = np.stack([same_grid_error(x, feature.reconstruct) for x in tokens])
            if size == 700:
                result[name + '_slic'] = np.stack([
                    patch_costs(raw_costs(x, m, feature.reconstruct)) for x, m in zip(tokens, labels, strict=True)
                ])
    return result


def evaluate(args):
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    feature = SteppFeatures(args.dinov2, args.stepp, args.checkpoint, args.device)
    rows, manifest = [], []
    for shard in sorted(args.shards.glob('*/*.npz')):
        scene, route = shard.parent.name, shard.stem
        rgb = np.load(args.routes / scene / route / 'rgb.npy', mmap_mode='r', allow_pickle=False)
        with np.load(shard, allow_pickle=False) as data:
            indices = data['indices']
            chosen = np.unique(np.linspace(0, len(indices) - 1, args.frames_per_route).round().astype(int))
            batch = indices[chosen]
            predictions = variants(feature, rgb[batch])
            reference = data['costs'][chosen]
            valid = data['valid'][chosen] & np.isfinite(reference)
            for maps in predictions.values():
                valid &= np.isfinite(maps)
            if not np.any(valid):
                raise ValueError(f'No shared support at {shard}')
            rows.append({k: x[valid] for k, x in dict(teacher=reference, **predictions).items()})
            manifest.append(dict(scene=scene, route=route, frames=batch.tolist(), patches=int(valid.sum())))
        print(f'{scene}/{route} {len(rows)}', flush=True)

    def pooled(subset):
        truth = np.concatenate([r['teacher'] for r in subset])
        return {name: scores(truth, np.concatenate([r[name] for r in subset])) for name in subset[0] if name != 'teacher'}

    if not rows:
        raise ValueError('No STEPP test shards')
    return dict(analysis='Released weights only. Pooled shared patches vs cached 700 DINO + SLIC proxy.',
                frames=sum(len(item['frames']) for item in manifest), patches=sum(x['patches'] for x in manifest),
                overall=pooled(rows), routes=manifest,
                scenes={s: pooled([row for row, item in zip(rows, manifest, strict=True) if item['scene'] == s])
                        for s in sorted({item['scene'] for item in manifest})})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('dinov2', 'stepp', 'checkpoint', 'routes', 'shards', 'output'):
        parser.add_argument('--' + option, type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--frames-per-route', type=int, default=3)
    parser.add_argument('--threads', type=int, default=4)
    options = parser.parse_args()
    if not 1 <= options.frames_per_route <= 32 or options.threads < 1:
        parser.error('Expected 1–32 frames per route and positive CPU thread count')
    report = evaluate(options)
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf8')
