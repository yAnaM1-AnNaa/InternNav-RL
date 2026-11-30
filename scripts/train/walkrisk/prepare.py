"""Cache frozen Depth Anything V2 features and aligned supervision from a local JSONL manifest.

Each row needs a unique id, group (site/session), split (train/val/test), and rgb.
Paths are relative to the manifest. Optional single-channel images or .npy arrays:
risk_grade (reviewed), weak_grade, geom_grade (0=unknown, 1=safe, 3=hazard);
depth with depth_unit=m or mm; valid_mask (0/1 or 0/255). All share the raw RGB
pixel grid. Calibrated teacher_risk is a float map in [0,1] with NaN for unknown.
Use teacher_space=stepp_700_letterbox for a 50x50 score grid on the same RGB
letterboxed to 700 square; default rgb assumes registered source resolution.
Without geom_grade, calibrated optical-Z depth plus intrinsics (3x3 K), up_camera,
camera_height_m and a binary walk_roi raster enable measured geometry labels.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from zipfile import BadZipFile

import numpy as np

from .cache_inputs import GRID, HEIGHT, PATCH, WIDTH, geometry_source, prepare_frame, read_manifest
from .data import exclusive_writer
from .metrics import depth_totals


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_json(path, value):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def source_hash(row):
    paths = ("rgb", "valid_mask", "risk_grade", "weak_grade", "geom_grade", "walk_roi", "depth", "teacher_risk")
    digests = {key: sha256_file(row[key]) for key in paths if row.get(key) is not None}
    return json_hash(digests), digests["rgb"]


def sample_pilot(rows, limit, seed):
    if limit is None:
        return rows
    if limit <= 0:
        raise ValueError("--pilot-frames-per-split must be a positive integer")
    selected = set()
    for split in ("train", "val", "test"):
        subset = (r for r in rows if r["split"] == split)
        ordered = sorted(subset, key=lambda r: json_hash([seed, split, r["id"]]))
        selected.update(r["id"] for r in ordered[:limit])
    return [row for row in rows if row["id"] in selected]


def validate_supervision(rows):
    """Count usable patches, including the label priority used by offline_loss."""
    counts = {s: Counter() for s in ("train", "val", "test")}
    groups = {s: set() for s in counts}
    for row in rows:
        try:
            _, fields, _ = prepare_frame(row)
        except (OSError, ValueError) as exc:
            raise ValueError(f"{row['id']}: {exc}") from exc
        split = row["split"]
        groups[split].add(row["group"])
        count = counts[split]
        count["frames"] += 1
        grade, weak, geom = (fields[k] for k in ("risk_grade", "weak_grade", "geom_grade"))
        valid = fields["valid"]
        trusted = valid & (grade > 0)
        pseudo = valid & np.isfinite(fields["teacher_risk"])
        geometric = valid & ~trusted & (geom > 0)
        count["valid"] += int(valid.sum())
        for label, title in ((1, "trusted_low"), (2, "trusted_mid"), (3, "trusted_high")):
            count[title] += int((valid & (grade == label)).sum())
        count["weak"] += int((valid & (weak > 0)).sum())
        count["teacher"] += int(pseudo.sum())
        count["baseline_risk"] += int((trusted | (valid & (weak > 0)) | pseudo).sum())
        count["geometry_after_trusted"] += int(geometric.sum())
        count["geometry_high_after_trusted"] += int((geometric & (geom == 3)).sum())
        depth = depth_totals(fields["depth_gt"], valid, None, near_m=3.5, edge_m=0.12)
        for region, value in zip(("depth_gt", "depth_gt_near", "depth_gt_near_edge"), depth[:, 0]):
            count[region] += int(value)
    needed = {
        "train": ("baseline_risk", "geometry_high_after_trusted"),
        "val": ("trusted_low",),
        "test": ("trusted_low", "trusted_high", "depth_gt"),
    }
    gaps = [f"{split}.{key}" for split in needed for key in needed[split] if counts[split][key] == 0]
    return {
        "frames": {s: c["frames"] for s, c in counts.items()},
        "groups": {s: len(g) for s, g in groups.items()},
        "patches_by_split": counts,
        "comparison_inputs_ready": not gaps, "missing": gaps,
        "near_edge_metrics_available": counts["test"]["depth_gt_near_edge"] > 0,
    }


def load_local_encoder(path, encoder, torch):
    """Read only the requested encoder tensors from local safetensors shards."""
    expected = set(encoder.state_dict())
    weights = {}

    def name(key):
        if key in expected:
            return key
        for prefix in ("model.rgb_model.", "rgb_model.", "module.model.rgb_model.", "pretrained."):
            if key.startswith(prefix):
                return key[len(prefix):]
        return None

    if path.is_dir():
        index = path / "model.safetensors.index.json"
        if index.is_file():
            mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            shards = sorted({path / filename for key, filename in mapping.items() if name(key) in expected})
            if not shards:
                raise ValueError(f"{index}: no rgb_model encoder tensors")
        else:
            shards = [path / "model.safetensors"]
    else:
        shards = [path]
    for shard in shards:
        if shard.suffix == ".safetensors":
            from safetensors import safe_open

            with safe_open(str(shard), framework="pt", device="cpu") as fd:
                for key in fd.keys():
                    if (local_name := name(key)) in expected:
                        weights[local_name] = fd.get_tensor(key)
        else:
            state = torch.load(shard, map_location="cpu", weights_only=True)
            for key, tensor in state.get("state_dict", state).items():
                if (local_name := name(key)) in expected:
                    weights[local_name] = tensor
    encoder.load_state_dict(weights, strict=True)
    # Fingerprint the selected tensors rather than the entire language-model shards.
    digest = hashlib.sha256()
    for key, tensor in sorted(encoder.state_dict().items()):
        digest.update(key.encode())
        digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy())
    return digest.hexdigest()


class FrozenExtractor:
    def __init__(self, hypersim, override, device):
        import torch

        # Import the local DA package directly. internnav.model.encoder.__init__
        # imports unrelated CLIP, language and Habitat model dependencies.
        vendor = Path(__file__).resolve().parents[3] / "internnav/model/encoder/depth_anything"
        sys.path.insert(0, str(vendor))
        from depth_anything_v2.dinov2 import DINOv2
        from depth_anything_v2.dinov2_layers import attention
        from depth_anything_v2.dpt import DepthAnythingV2
        from depth_anything_v2.util.transform import NormalizeImage, PrepareForNet

        self.torch = torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type != "cuda":
            # The vendored xFormers path has no CPU/MPS kernel.
            attention.XFORMERS_AVAILABLE = False
        self.normalize = NormalizeImage([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        self.to_chw = PrepareForNet()
        self.oracle = DepthAnythingV2(encoder="vits", features=64, out_channels=[48, 96, 192, 384])
        self.oracle.load_state_dict(torch.load(hypersim, map_location="cpu", weights_only=True), strict=True)
        self.oracle.requires_grad_(False).eval().to(self.device)
        self.encoder = None
        self.origin = {"hypersim_weights": str(hypersim.resolve()), "hypersim_sha256": sha256_file(hypersim)}
        if override is not None:
            self.encoder = DINOv2("vits")
            self.origin["dualvln_encoder"] = str(override.resolve())
            self.origin["dualvln_encoder_sha256"] = load_local_encoder(override, self.encoder, torch)
            self.encoder.requires_grad_(False).eval().to(self.device)

    def __call__(self, rgb, valid, pixel_weight):
        sample = self.to_chw(self.normalize({"image": rgb.astype(np.float32) / 255.0}))
        x = self.torch.from_numpy(sample["image"]).unsqueeze(0).to(self.device)
        with self.torch.inference_mode():
            levels = self.oracle.pretrained.get_intermediate_layers(x, [2, 5, 8, 11], return_class_token=True)
            depth = self.oracle.depth_head(levels, *GRID) * self.oracle.max_depth
            # Keep the reference backbone paired with its trained DPT decoder.
            last = levels[-1][0] if self.encoder is None else self.encoder.get_intermediate_layers(x, n=1)[0]
            features = last.reshape(*GRID, 384).cpu().float().numpy().astype(np.float16)
            depths = depth.reshape(HEIGHT, WIDTH).cpu().float().numpy()
        if not np.isfinite(features).all() or not np.isfinite(depths).all():
            raise ValueError("nonfinite frozen encoder or DPT output")
        axes = (1, 3)
        shape = (GRID[0], PATCH, GRID[1], PATCH)
        numer = (depths * pixel_weight).reshape(shape).sum(axis=axes)
        denom = pixel_weight.reshape(shape).sum(axis=axes)
        target = np.divide(numer, denom, out=np.full(GRID, np.nan, np.float32), where=valid)
        return {"features": features, "depth_target": target}


def cache_rows(rows, args, extractor):
    directory = args.output
    source_dir = Path(__file__).resolve().parent
    protocol_files = ("cache_inputs.py", "geometry.py", "prepare.py")
    run_spec = {
        "format_version": 1, "grid_hw": list(GRID), "canvas_wh": [WIDTH, HEIGHT],
        "patch_size": PATCH, "encoder_layer": 11, "depth_target": "original Hypersim DPT, metres",
        "preprocessing": "center letterbox, cubic RGB, ImageNet normalization",
        "manifest_sha256": sha256_file(args.manifest),
        "weights": {k: v for k, v in extractor.origin.items() if k.endswith("_sha256")},
        "code": {k: sha256_file(source_dir / k) for k in protocol_files},
        "device": str(extractor.device),
    }
    if args.pilot_frames_per_split is not None:
        run_spec["pilot"] = {
            "max_frames_per_split": args.pilot_frames_per_split, "seed": args.pilot_seed,
            "selected_ids": [row["id"] for row in rows],
        }
    state = directory / ".prepare.json"
    if state.exists():
        if json.loads(state.read_text(encoding="utf-8")) != run_spec:
            raise ValueError("cache manifest, model, device or preparation protocol changed; use a new output")
    else:
        if any(p.name not in (".prepare.lock", ".prepare.json.tmp") for p in directory.iterdir()):
            raise ValueError("directory contains files but no matching preparation metadata")
        write_json(state, run_spec)
    (directory / "frames").mkdir(exist_ok=True)
    dataset_hash = hashlib.sha256(json_hash(run_spec).encode())
    pending_index = directory / "index.jsonl.tmp"
    reused = 0
    rgb_splits = {}
    with pending_index.open("w", encoding="utf-8") as index:
        for i, row in enumerate(rows):
            relative = f"frames/{i:08d}.npz"
            frame = directory / relative
            try:
                digest, rgb_digest = source_hash(row)
                prior_split, prior_id = rgb_splits.setdefault(rgb_digest, (row["split"], row["id"]))
                if prior_split != row["split"]:
                    raise ValueError(f"RGB bytes identical to {prior_id!r} in different split {prior_split!r}")
                dataset_hash.update(digest.encode())
                if frame.exists():
                    with np.load(frame, allow_pickle=False) as existing:
                        if existing["source_sha256"].item() != digest:
                            raise ValueError("source data changed since caching; use a new output")
                    reused += 1
                else:
                    rgb, fields, weight = prepare_frame(row)
                    fields.update(extractor(rgb, fields["valid"], weight))
                    temp = frame.with_suffix(".npz.tmp")
                    with temp.open("wb") as out:
                        np.savez(out, **fields, source_sha256=digest)
                    temp.replace(frame)
            except (OSError, RuntimeError, ValueError, KeyError, BadZipFile) as exc:
                raise RuntimeError(f"{row['id']}: {exc}") from exc
            entry = {key: row[key] for key in ("id", "group", "split")}
            entry.update(path=relative, geom_source=geometry_source(row))
            index.write(json.dumps(entry, ensure_ascii=False) + "\n")
            if (i + 1) % 250 == 0:
                print(f"{i + 1}/{len(rows)} frames ({reused} reused)", flush=True)
    counts = dict(Counter(row["split"] for row in rows))
    identity = dataset_hash.hexdigest()
    write_json(directory / "metadata.json", {
        **run_spec, **extractor.origin, "cache_identity": identity,
        "manifest": str(args.manifest.resolve()), "frames_by_split": counts,
    })
    pending_index.replace(directory / "index.jsonl")
    print(json.dumps({"cache": str(directory.resolve()), "frames": counts, "reused": reused, "cache_identity": identity}))


def run(args):
    # Validate IDs and split isolation globally; a pilot only reads selected rasters.
    rows = read_manifest(args.manifest, check_files=args.pilot_frames_per_split is None)
    rows = sample_pilot(rows, args.pilot_frames_per_split, args.pilot_seed)
    if args.validate_only or args.require_comparison:
        report = validate_supervision(rows)
        print(json.dumps({"validated": report}, ensure_ascii=False), flush=True)
        if args.require_comparison and not report["comparison_inputs_ready"]:
            raise SystemExit("insufficient inputs for three-way comparison: " + ", ".join(report["missing"]))
        if args.validate_only:
            return
    if args.output is None or args.hypersim_weights is None or not args.hypersim_weights.is_file():
        raise ValueError("caching requires --output and an existing local --hypersim-weights file")
    if args.output.exists() and not args.resume:
        raise FileExistsError(f"{args.output} exists; use --resume for the same inputs or select a new cache directory")
    extractor = FrozenExtractor(args.hypersim_weights, args.dualvln_encoder, args.device)
    args.output.mkdir(parents=True, exist_ok=args.resume)
    with exclusive_writer(args.output):
        cache_rows(rows, args, extractor)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="new cache directory")
    parser.add_argument("--hypersim-weights", type=Path, help="local metric Hypersim ViT-S .pth")
    parser.add_argument("--dualvln-encoder", type=Path, help="local DualVLN safetensors file/directory or extracted encoder .pth")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--resume", action="store_true", help="reuse atomically completed frames for identical sources and model")
    parser.add_argument("--pilot-frames-per-split", type=int, help="sample at most N frames in each split for a separate pilot cache")
    parser.add_argument("--pilot-seed", type=int, default=42, help="seed for deterministic pilot sampling")
    parser.add_argument("--validate-only", action="store_true", help="validate all rasters without PyTorch or weights")
    parser.add_argument("--require-comparison", action="store_true", help="preflight risk, geometry, calibration and held-out depth support before feature extraction")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
