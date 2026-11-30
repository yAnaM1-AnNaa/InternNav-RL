"""Generate STEPP teacher scores using existing local source and checkpoints.

Runs the official all-data ReconstructMLP on SLIC segment means of frozen
DINOv2-S/14 tokens. The offline contract uses a 700-square letterbox, masked
segment means, patch-grid export and a training-safe Q95 calibration. The ROS
demo stretches RGB to a square and rescales the error in each frame separately.
"""

import argparse
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from .cache_inputs import letterbox, read_manifest, read_plane
from .prepare import exclusive_writer, sha256_file, write_json


ALL_DATA_FILE = "all_ViT_small_input_700_big_nn_checkpoint_20240827-1935.pth"
DINO_FILE = "dinov2_vits14_pretrain.pth"


def input_grid(row):
    with Image.open(row["rgb"]) as image:
        rgb = np.array(image.convert("RGB"))
    shape = rgb.shape[:2]
    y, x, h, w = letterbox(shape, (700, 700))
    roi = np.s_[y:y + h, x:x + w]
    pixels = np.ones(shape, dtype=bool)

    def read_mask(key, allowed):
        plane = read_plane(row[key])
        if plane.shape != shape or not np.isin(plane, allowed).all():
            raise ValueError(f"{row['id']}: invalid {key} values or alignment to source RGB")
        return plane

    def coverage(mask):
        full = np.zeros((700, 700), dtype=np.float32)
        full[roi] = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
        return full.reshape(50, 14, 50, 14).mean(axis=(1, 3))

    if row.get("valid_mask") is not None:
        pixels = read_mask("valid_mask", [0, 1, 255]) != 0
    canvas = np.zeros((700, 700, 3), dtype=np.uint8)
    rgb[~pixels] = 0
    canvas[roi] = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
    valid = coverage(pixels) >= 0.5
    if not valid.any():
        raise ValueError(f"{row['id']}: teacher grid has no valid RGB patches")
    safe = np.zeros_like(valid)
    if row["split"] == "train" and row.get("risk_grade") is not None:
        reviewed = read_mask("risk_grade", [0, 1, 2, 3])
        # Allow only fully reviewed low-risk patches. Padding and void cannot
        # contribute to the percentile, even at the border of a labeled region.
        safe = coverage(pixels & (reviewed == 1)) >= 1.0 - 1e-6
    return canvas, valid, safe


def local_class(path, name):
    spec = importlib.util.spec_from_file_location(f"_offline_stepp_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name)


class SteppTeacher:
    def __init__(self, root, dino, device):
        import torch

        mlp_weights = root / "checkpoints" / ALL_DATA_FILE
        mlp_source = root / "STEPP/model/mlp.py"
        slic_source = root / "STEPP/SLIC/slic_segmentation.py"
        if dino.name != DINO_FILE:
            raise ValueError(f"Expected the original Meta {DINO_FILE}, received {dino}")
        self.sources = {
            "dino_weights": dino, "mlp_weights": mlp_weights,
            "mlp_source": mlp_source, "slic_source": slic_source,
        }
        for path in self.sources.values():
            if not path.is_file():
                raise FileNotFoundError(path)
        for path in (mlp_weights, dino):
            with path.open("rb") as stream:
                if b"git-lfs" in stream.read(128):
                    raise ValueError(f"{path} contains a Git LFS pointer instead of weights")
        vendor = Path(__file__).resolve().parents[3] / "internnav/model/encoder/depth_anything"
        sys.path.insert(0, str(vendor))
        from depth_anything_v2.dinov2 import DINOv2
        from depth_anything_v2.dinov2_layers import attention

        self.device = torch.device(device)
        if self.device.type == "cpu":
            attention.XFORMERS_AVAILABLE = False
        self.backbone = DINOv2("vits")
        self.backbone.load_state_dict(torch.load(dino, map_location="cpu", weights_only=True), strict=True)
        mlp_cls = local_class(mlp_source, "ReconstructMLP")
        self.mlp = mlp_cls(384, [256, 128, 64, 32, 64, 128, 256])
        self.mlp.load_state_dict(torch.load(mlp_weights, map_location="cpu", weights_only=True), strict=True)
        self.backbone.eval().requires_grad_(False).to(self.device)
        self.mlp.eval().requires_grad_(False).to(self.device)
        self.slic = local_class(slic_source, "SLIC")(crop_x=0, crop_y=0)
        self.slic.device = str(self.device)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    def __call__(self, rgb, valid):
        import torch

        with torch.inference_mode():
            image = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.device, torch.float32)
            features = self.backbone.get_intermediate_layers((image / 255.0 - self.mean) / self.std)[0]
            features = features.reshape(50, 50, 384)
            ids, full_segments = self.slic.Slic_segmentation_for_all_pixels_torch(rgb)
            segments, _ = self.slic.make_masks_smaller_torch(ids, full_segments, 50, return_dict=False)
            mask = torch.from_numpy(valid).to(self.device)
            ids, inverse, count = torch.unique(segments[mask].long(), return_inverse=True, return_counts=True)
            sums = features.new_zeros(len(ids), 384)
            means = sums.index_add_(0, inverse, features[mask]) / count[:, None]
            mse = (self.mlp(means) - means).square().mean(dim=-1)
            if not torch.isfinite(mse).all():
                raise ValueError("Nonfinite STEPP output; check source, weights and imagery")
            result = features.new_full((50, 50), float("nan"))
            result[mask] = mse[inverse]
            return result.cpu().numpy()


def domain_of(row, policy):
    if policy == "global":
        return "all"
    domain = row.get("domain", "all")
    if not isinstance(domain, str) or not domain.strip():
        raise ValueError(f"{row['id']}: expected a nonempty domain name")
    return domain


def raw_file(directory, index):
    return directory / "raw" / f"{index:08d}.npz"


def fit_cutoffs(directory, rows, policy):
    domains = {domain_of(row, policy) for row in rows}
    counts = defaultdict(int)
    cutoffs = {}
    # Exact linear quantiles with disk-backed scratch space for large datasets.
    with TemporaryDirectory(dir=directory) as scratch:
        files = {d: Path(scratch) / str(i) for i, d in enumerate(sorted(domains))}
        for i, row in enumerate(rows):
            if row["split"] != "train" or row.get("risk_grade") is None:
                continue
            domain = domain_of(row, policy)
            with np.load(raw_file(directory, i), allow_pickle=False) as raw:
                values = raw["mse"][raw["reviewed_safe"]]
            if values.size:
                with files[domain].open("ab") as out:
                    values.astype(np.float32, copy=False).tofile(out)
                counts[domain] += values.size
        for domain, path in files.items():
            if not counts[domain]:
                raise ValueError(f"{domain}: no fully reviewed low-risk training patches for calibration")
            values = np.memmap(path, dtype=np.float32, mode="r+")
            q95 = float(np.quantile(values, 0.95, overwrite_input=True))
            del values
            if not np.isfinite(q95) or q95 <= 0:
                raise ValueError(f"{domain}: invalid training-safe Q95 {q95}")
            cutoffs[domain] = {"safe_q95": q95, "training_safe_patches": int(counts[domain])}
    return cutoffs


def generate(rows, args, teacher):
    directory = args.output
    signature = {
        "manifest_sha256": sha256_file(args.manifest), "sources": {k: sha256_file(v) for k, v in teacher.sources.items()},
        "generator_sha256": sha256_file(Path(__file__)), "inputs_sha256": sha256_file(Path(__file__).with_name("cache_inputs.py")),
        "device": str(teacher.device), "calibration": args.calibration,
    }
    state = directory / "teacher.json"
    if state.exists():
        if json.loads(state.read_text(encoding="utf-8")) != signature:
            raise ValueError("Teacher sources, manifest or settings changed; choose a new output")
    else:
        if any(p.name not in (".prepare.lock", "teacher.json.tmp") for p in directory.iterdir()):
            raise ValueError("Teacher output directory already contains unrelated files")
        write_json(state, signature)
    for child in ("raw", "risk"):
        (directory / child).mkdir(exist_ok=True)
    for i, row in enumerate(rows):
        frame = raw_file(directory, i)
        keys = ["rgb", "valid_mask"]
        if row["split"] == "train":
            keys.append("risk_grade")
        digest = json.dumps({k: sha256_file(row[k]) for k in keys if row.get(k)}, sort_keys=True)
        if frame.exists():
            with np.load(frame, allow_pickle=False) as saved:
                if saved["source_digest"].item() != digest:
                    raise ValueError(f"{row['id']}: source content changed; choose a new output")
        else:
            rgb, valid, safe = input_grid(row)
            mse = teacher(rgb, valid)
            temp = frame.with_suffix(".npz.tmp")
            with temp.open("wb") as out:
                np.savez(out, mse=mse, reviewed_safe=safe, source_digest=digest)
            temp.replace(frame)
        if (i + 1) % 250 == 0:
            print(f"STEPP errors {i+1}/{len(rows)}", flush=True)

    cutoffs = fit_cutoffs(directory, rows, args.calibration)
    pending = directory / "manifest.jsonl.tmp"
    with pending.open("w", encoding="utf-8") as manifest:
        for i, row in enumerate(rows):
            relative = f"risk/{i:08d}.npy"
            target = directory / relative
            with np.load(raw_file(directory, i), allow_pickle=False) as raw:
                q95 = cutoffs[domain_of(row, args.calibration)]["safe_q95"]
                calibrated = np.clip(raw["mse"] * (0.33 / q95), 0, 1).astype(np.float32)
            temp = target.with_suffix(".npy.tmp")
            with temp.open("wb") as out:
                np.save(out, calibrated, allow_pickle=False)
            temp.replace(target)
            entry = {key: str(value) if isinstance(value, Path) else value for key, value in row.items()}
            entry.update(teacher_risk=relative, teacher_space="stepp_700_letterbox")
            manifest.write(json.dumps(entry, ensure_ascii=False) + "\n")
    write_json(directory / "calibration.json", {
        "cutoffs": cutoffs, "target_at_q95": 0.33, "policy": args.calibration,
        "calibration_set": "train only, patches fully covered by valid and reviewed risk_grade=1",
        "teacher": "Official all-data STEPP MLP; mean of valid final-layer DINOv2-S/14 features per SLIC segment",
        "offline_changes": "700-square letterbox, masked pooling, 50x50 grid output, training-safe Q95 instead of frame min-max",
    })
    pending.replace(directory / "manifest.jsonl")
    print(f"Generated {len(rows)} teacher maps in {directory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stepp-root", type=Path, required=True, help="Existing official STEPP-Code checkout")
    parser.add_argument("--dino-weights", type=Path, required=True, help=f"Existing raw Meta {DINO_FILE}")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--calibration", choices=("domain", "global"), default="domain",
                        help="Fit per manifest domain (unspecified domain is 'all') or pool all training-safe patches")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    rows = read_manifest(args.manifest)
    domains = {domain_of(row, args.calibration) for row in rows}
    calibration_domains = {domain_of(row, args.calibration) for row in rows if row["split"] == "train" and row.get("risk_grade")}
    if domains - calibration_domains:
        parser.error(f"Missing independently reviewed training grades for domains {sorted(domains-calibration_domains)}")
    teacher = SteppTeacher(args.stepp_root, args.dino_weights, args.device)
    args.output.mkdir(parents=True, exist_ok=args.resume)
    with exclusive_writer(args.output):
        generate(rows, args, teacher)


if __name__ == "__main__":
    main()
