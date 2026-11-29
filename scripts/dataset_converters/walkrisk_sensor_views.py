"""Reproject existing SAM annotations onto fixed-size RGB views built from source-resolution images."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from scripts.dataset_converters.prepare_sam_risk import file_digest, neutral_overlay


VERSION = "walkrisk-sensor-views-v2"


def read_index(path, field):
    records = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row[field]
            if not isinstance(key, str) or not key or key in records:
                raise ValueError(f"Invalid or repeated {field} in {path}")
            records[key] = row
    return records


def asset(root, filename):
    relative = Path(filename)
    path = (root / relative).resolve(strict=True)
    if relative.is_absolute() or not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Invalid relative asset path: {filename}")
    return path


def valid_box(box, size):
    w, h = size
    if len(box) != 4 or not (0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h):
        raise ValueError(f"Invalid crop {box} in {size}")
    return box


def safe_stem(value):
    if not value or Path(value).name != value or value in {".", ".."} or "\\" in value:
        raise ValueError(f"Invalid frame/job name: {value!r}")
    return value


def write_record(stream, record):
    stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


def projection(source, region_map, sam_box, original_box, canvas_size):
    # Both transforms map pixel edges. Preserve the source crop's physical aspect;
    # the SAM thumbnail can have a different ratio due to integer rounding.
    x, y, right, bottom = original_box
    sx, sy = (right - x) / region_map.width, (bottom - y) / region_map.height
    left, top, end_x, end_y = sam_box
    raw = (x + left * sx, y + top * sy, x + end_x * sx, y + end_y * sy)
    rw, rh = raw[2] - raw[0], raw[3] - raw[1]
    width, height = canvas_size
    scale = min(width / rw, height / rh)
    fitted = (max(1, min(width, round(rw * scale))), max(1, min(height, round(rh * scale))))
    pad = ((width - fitted[0]) // 2, (height - fitted[1]) // 2)
    rgb = Image.new("RGB", canvas_size)
    rgb.paste(source.resize(fitted, Image.Resampling.LANCZOS, box=raw), pad)
    ids = Image.new("I;16", canvas_size)
    ids.paste(region_map.resize(fitted, Image.Resampling.NEAREST, box=sam_box), pad)
    return rgb, ids, dict(source_crop_xyxy=raw, sam_crop_xyxy=sam_box, output_size=canvas_size,
                          content_size=fitted, scale_xy=[fitted[0] / rw, fitted[1] / rh],
                          pad_ltrb=[*pad, width - fitted[0] - pad[0], height - fitted[1] - pad[1]])


def output_intrinsics(calibration, transform):
    intrinsic = calibration.get("source_intrinsics_px")
    if intrinsic is None:
        return None
    x, y = transform["source_crop_xyxy"][:2]
    px, py = transform["pad_ltrb"][:2]
    sx, sy = transform["scale_xy"]
    return dict(fx=intrinsic["fx"] * sx, fy=intrinsic["fy"] * sy,
                cx=(intrinsic["cx"] + 0.5 - x) * sx - 0.5 + px,
                cy=(intrinsic["cy"] + 0.5 - y) * sy - 0.5 + py)


def build(stage, root, frames, jobs, raw_images, size):
    bundle = root / "bundle"
    for folder in ("rgb", "region_map", "jobs"):
        (stage / folder).mkdir()
    seen_jobs = set()
    seen_names = set()
    with (stage / "frames.jsonl").open("w", encoding="utf-8") as fout, (stage / "jobs.jsonl").open("w", encoding="utf-8") as jout:
        for fid, frame in frames.items():
            safe_stem(fid)
            raw = raw_images[fid]
            path = asset(root, raw["filename"])
            with Image.open(path) as image:
                source = ImageOps.exif_transpose(image).convert("RGB")
            if list(source.size) != list(frame["original_size"]):
                raise ValueError(f"{fid}: EXIF-corrected source size differs from bundle")
            previous = frame["transform"]
            raw_box = valid_box(previous["crop_xyxy"], source.size)
            with Image.open(asset(bundle, frame["region_map"])) as old:
                labels = np.array(old)
            if labels.ndim != 2 or labels.dtype.kind not in "ui" or labels.min() < 0 or labels.max() > 65535:
                raise ValueError(f"{fid}: invalid region ID map")
            region_map = Image.fromarray(labels.astype(np.uint16, copy=False))
            if region_map.size != (frame["width"], frame["height"]):
                raise ValueError(f"{fid}: invalid region map shape")
            full = (0, 0, region_map.width, region_map.height)
            rgb, mapped, transform = projection(source, region_map, full, raw_box, size)
            expected = {r["frame_region_id"]: r["mask_uid"] for r in frame["regions"]}
            if len(expected) != len(frame["regions"]) or len(set(expected.values())) != len(expected) or 0 in expected:
                raise ValueError(f"{fid}: duplicate/void entries in full-frame region inventory")
            source_ids, source_counts = np.unique(labels, return_counts=True)
            area = dict(zip(source_ids.tolist(), source_counts.tolist()))
            if set(area) - {0} != set(expected) or any(
                    area[r["frame_region_id"]] != r["area_px"] for r in frame["regions"]):
                raise ValueError(f"{fid}: source mask pixel counts disagree with frame metadata")
            visible = set(np.unique(mapped).tolist()) - {0}
            if visible != set(expected):
                raise ValueError(f"{fid}: selected output resolution did not preserve every region")
            rgb_name = f"rgb/{fid}.png"
            map_name = f"region_map/{fid}.png"
            rgb.save(stage / rgb_name)
            mapped.save(stage / map_name)
            write_record(fout, dict(frame_id=fid, original_rgb=raw["filename"], original_size=source.size,
                                    rgb=rgb_name, region_map=map_name, void_id=0, source_transform=previous,
                                    projection=transform, output_intrinsics_px=output_intrinsics(previous, transform),
                                    region_count=len(expected), custom_ids=frame["custom_ids"]))
            used = set()
            for key in frame["custom_ids"]:
                job = jobs[key]
                if key in seen_jobs or job["frame_id"] != fid:
                    raise ValueError(f"{key}: duplicate or mismatched source frame")
                seen_jobs.add(key)
                local = job["regions"]
                required = {r["frame_region_id"] for r in local}
                if len(required) != len(local) or used.intersection(required):
                    raise ValueError(f"{key}: duplicate region in job groups")
                if {r["region_id"] for r in local} != set(range(1, len(local) + 1)):
                    raise ValueError(f"{key}: invalid display IDs")
                if any(expected.get(r["frame_region_id"]) != r["mask_uid"] for r in local):
                    raise ValueError(f"{key}: region ID mismatch")
                used.update(required)
                crop = valid_box(job["marked_crop_xyxy"], region_map.size)
                for region in local:
                    x0, y0, x1, y1 = region["bbox_xyxy"]
                    if not (crop[0] <= x0 < x1 <= crop[2] and crop[1] <= y0 < y1 <= crop[3]):
                        raise ValueError(f"{key}: job crop excludes part of a requested region")
                if tuple(crop) == full:
                    job_rgb, job_ids, job_transform = rgb, mapped, transform
                else:
                    job_rgb, job_ids, job_transform = projection(source, region_map, crop, raw_box, size)
                arr = np.asarray(job_ids)
                if not required.issubset(np.unique(arr)):
                    raise ValueError(f"{key}: job crop or resolution dropped a requested region")
                name = "jobs/" + safe_stem(Path(job["marked"]).name)
                if name in seen_names:
                    raise ValueError(f"{key}: repeated job basename")
                seen_names.add(name)
                neutral_overlay(job_rgb, arr, local).save(stage / name)
                write_record(jout, dict(custom_id=key, frame_id=fid, marked=name, projection=job_transform,
                                        regions=[{k: r[k] for k in ("region_id","frame_region_id","mask_uid")} for r in local]))
            if used != set(expected):
                raise ValueError(f"{fid}: incomplete job coverage")
    if seen_jobs != set(jobs):
        raise ValueError("Pending manifest contains orphan requests")


def file_hashes(root):
    return {p.relative_to(root).as_posix(): file_digest(p) for p in sorted(root.rglob("*"))
            if p.is_file() and p.relative_to(root).as_posix() != "manifest.json"}


def verify(root, signature):
    metadata = json.loads((root / "manifest.json").read_text())
    if metadata["signature"] != signature or metadata["files_sha256"] != file_hashes(root):
        raise ValueError(f"Output {root} differs from requested inputs/options or failed integrity checks")


def prepare(root, size):
    root = root.resolve()
    bundle = root / "bundle"
    raw_path = root / "rgb-index.jsonl"
    frames_path, jobs_path = bundle / "frames.jsonl", bundle / "pending.jsonl"
    frames = read_index(frames_path, "frame_id")
    jobs = read_index(jobs_path, "custom_id")
    raws = read_index(raw_path, "frame_id")
    if not frames or set(frames) != set(raws):
        raise ValueError("Original RGB index and SAM frame index must contain the same frames")
    digest = hashlib.sha256()
    for path in (raw_path, frames_path, jobs_path):
        digest.update(bytes.fromhex(file_digest(path)))
    for fid, frame in frames.items():
        raw = raws[fid]
        filename = Path(raw["filename"])
        if (filename.parent != Path("rgb") or filename.stem != fid
                or filename.suffix.lower() not in {".jpg", ".jpeg", ".png"}):
            raise ValueError(f"{fid}: expected rgb/<frame_id>.<source extension> in the raw RGB index")
        checksum = file_digest(asset(root, raw["filename"]))
        if checksum != raw["sha256"] or checksum != frame["source_sha256"]:
            raise ValueError(f"{fid}: source bytes differ from original archive")
        digest.update(bytes.fromhex(file_digest(asset(bundle, frame["region_map"]))))
    signature = dict(version=VERSION, input_sha256=digest.hexdigest(), size=list(size),
                     frames=len(frames), jobs=len(jobs))
    output = root / "realsense"
    if output.is_symlink():
        raise ValueError("realsense must be a dataset directory")
    if output.exists():
        verify(output, signature)
    else:
        with tempfile.TemporaryDirectory(prefix=".sensor-stage-", dir=root) as scratch:
            stage = Path(scratch) / "realsense"
            stage.mkdir()
            build(stage, root, frames, jobs, raws, size)
            metadata = dict(signature=signature, files_sha256=file_hashes(stage))
            (stage / "manifest.json").write_text(json.dumps(metadata, separators=(",", ":")) + "\n")
            try:
                stage.rename(output)
            except OSError:
                if not output.exists():
                    raise
                verify(output, signature)
    print(json.dumps(dict(output=str(output), **signature)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--width", default=640, type=int)
    parser.add_argument("--height", default=480, type=int)
    args = parser.parse_args()
    if min(args.width, args.height) < 1:
        parser.error("width and height must be positive")
    prepare(args.root, (args.width, args.height))
