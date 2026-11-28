"""Render a completed WalkRisk Qwen checkpoint in the aligned RealSense image coordinates."""
import argparse
import filecmp
import io
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

if __package__:
    from .walkrisk_qwen import COLOR_RISK, GO2_RGB_SIZE, asset, decode_object, sha256
else:
    from walkrisk_qwen import COLOR_RISK, GO2_RGB_SIZE, asset, decode_object, sha256


CLASS_IDS = {"void": 0, "low": 1, "mid": 2, "high": 3}
RGBA = np.array([[0, 0, 0, 0], [0, 0, 255, 255], [255, 255, 0, 255], [255, 0, 0, 255]], dtype=np.uint8)


def verified_png(root, frame, field):
    data = asset(root, frame[field]).read_bytes()
    if sha256(data) != frame[field + "_sha256"]:
        raise ValueError(f"Geometry checksum mismatch: {frame[field]}")
    with Image.open(io.BytesIO(data)) as image:
        if image.format != "PNG" or image.size != GO2_RGB_SIZE:
            raise ValueError(f"Expected native-size RealSense PNG: {frame[field]}")
        return image.copy()


def render_frame(root, target, frame, opacity):
    labels = frame["regions"]
    rgb = verified_png(root, frame, "rgb").convert("RGBA")
    region_image = verified_png(root, frame, "region_map")
    if region_image.mode not in {"I", "I;16", "I;16B", "I;16L"}:
        raise ValueError(f"Expected an integer SAM region map: {frame['region_map']}")
    region_ids = np.asarray(region_image)
    lookup = np.zeros(65536, dtype=np.uint8)
    for key, risk in labels.items():
        number = int(key)
        if str(number) != key or not 1 <= number < len(lookup) or risk not in ("low", "mid", "high"):
            raise ValueError(f"Invalid region {key} or risk {risk!r} in {frame['frame_id']}")
        lookup[number] = CLASS_IDS[risk]
    if region_ids.min() < 0 or region_ids.max() >= len(lookup):
        raise ValueError(f"SAM IDs outside uint16 in {frame['frame_id']}")
    class_ids = lookup[region_ids]
    if np.any((region_ids != 0) & (class_ids == 0)):
        raise ValueError(f"Visible positive SAM ID lacks a rating in {frame['frame_id']}")
    name = frame["frame_id"] + ".png"
    Image.fromarray(class_ids).save(target / "class_ids" / name)
    colors = RGBA[class_ids]
    Image.fromarray(colors).save(target / "colors" / name)
    colors[..., 3] = np.rint(colors[..., 3] * opacity).astype(np.uint8)
    overlay = Image.alpha_composite(rgb, Image.fromarray(colors)).convert("RGB")
    overlay.save(target / "overlays" / name)


def render(root, target, opacity):
    raw = asset(root, "annotations.json").read_bytes()
    state = decode_object(raw)
    protocol, progress, files = state["protocol"], state["progress"], state["files"]
    if (protocol["schema"] != "walkrisk-qwen-color-v1" or protocol["colors"] != COLOR_RISK
            or protocol["void_id"] != 0 or protocol["realsense_input_shape"] != list(GO2_RGB_SIZE)):
        raise ValueError("Unsupported Qwen risk protocol or sensor dimensions")
    if (not files or progress["completed_frames"] != len(files) or progress["total_frames"] != len(files)
            or progress["failed_chunks"] or progress["completed_chunks"] != progress["total_chunks"]):
        raise ValueError("The annotations checkpoint is incomplete; finish or resume labeling first")
    for folder in ("class_ids", "colors", "overlays"):
        (target / folder).mkdir()
    seen = set()
    with (target / "index.jsonl").open("w", encoding="utf-8") as index:
        for original, frame in files.items():
            fid = frame["frame_id"]
            if (Path(original).parent != Path("rgb") or Path(original).stem != fid or fid in seen
                    or frame["rgb"] != f"realsense/rgb/{fid}.png"
                    or frame["region_map"] != f"realsense/region_map/{fid}.png"):
                raise ValueError(f"Inconsistent frame identity: {fid}")
            seen.add(fid)
            render_frame(root, target, frame, opacity)
            row = {"frame_id": fid, "original": original, "source_filename": frame["source_filename"],
                   "rgb": frame["rgb"], "region_map": frame["region_map"],
                   **{d: f"{d}/{fid}.png" for d in ("class_ids", "colors", "overlays")}}
            index.write(json.dumps(row, ensure_ascii=False) + "\n")
    metadata = {"annotations_sha256": sha256(raw), "frame_count": len(files), "width": GO2_RGB_SIZE[0],
                "height": GO2_RGB_SIZE[1], "overlay_opacity": opacity, "classes": {
                    risk: {"class_id": i, "rgba": RGBA[i].tolist()} for risk, i in CLASS_IDS.items()}}
    (target / "legend.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return len(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="WalkRisk-RGB directory")
    parser.add_argument("--output", type=Path, help="Defaults to ROOT/risk_maps")
    parser.add_argument("--opacity", type=float, default=0.55)
    args = parser.parse_args()
    if not 0 < args.opacity <= 1:
        parser.error("Expected opacity in (0, 1]")
    try:
        root = args.root.resolve(strict=True)
        target = (args.output or root / "risk_maps").absolute()
        if target.is_symlink() or (target.exists() and not target.is_dir()):
            raise ValueError(f"Expected an output directory: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
            stage = Path(temporary) / "risk_maps"
            stage.mkdir()
            count = render(root, stage, args.opacity)
            try:
                stage.rename(target)
            except OSError:
                if not target.is_dir():
                    raise
                generated = {f.relative_to(stage) for f in stage.rglob("*") if f.is_file()}
                existing = {f.relative_to(target) for f in target.rglob("*") if f.is_file()}
                if existing != generated or any(not filecmp.cmp(stage / f, target / f, shallow=False) for f in generated):
                    raise ValueError(f"Existing output differs; choose another --output: {target}")
        print(f"Rendered {count} frames in {target}")
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
