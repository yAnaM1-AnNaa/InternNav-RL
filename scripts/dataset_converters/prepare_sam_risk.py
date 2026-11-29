"""Segment local walking images with SAM ViT-B and prepare offline region-risk annotation requests."""

import argparse
import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path

FORMAT = "internnav-sam-risk-v2"
LEVELS = ("low", "medium", "high", "unknown")


def json_text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(value).hexdigest()


def frame_key(image):
    rgb = image.convert("RGB")
    header = f"RGB:{rgb.width}x{rgb.height}:".encode("ascii")
    return hashlib.sha256(header + rgb.tobytes()).hexdigest()


def load_sam_generator(checkpoint, device):
    from transformers import SamImageProcessor, SamModel
    from transformers.pipelines import MaskGenerationPipeline

    path = Path(checkpoint)
    if not path.is_dir():
        raise FileNotFoundError(path)
    model = SamModel.from_pretrained(path, local_files_only=True).eval()
    vision = model.config.vision_config
    if (vision.hidden_size, vision.num_hidden_layers) != (768, 12):
        raise ValueError("Expected a SAM ViT-B vision encoder.")
    processor = SamImageProcessor.from_pretrained(path, local_files_only=True)
    return MaskGenerationPipeline(model=model, image_processor=processor, device=device, framework="pt")


def file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_inputs(manifests):
    rows = []
    ids = set()
    groups = {}
    for manifest in manifests:
        with manifest.open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                where = f"{manifest}:{line_no}"
                row = json.loads(line)
                fields = ("id", "dataset", "domain", "group", "split", "rgb")
                if (not isinstance(row, dict)
                        or not all(isinstance(row.get(k), str) and row[k].strip() for k in fields)):
                    raise ValueError(f"{where}: missing or empty field, expected {fields}")
                if row["id"] in ids:
                    raise ValueError(f"{where}: duplicate frame id {row['id']}")
                ids.add(row["id"])
                if row["domain"] not in ("indoor", "outdoor") or row["split"] not in ("train", "val", "test"):
                    raise ValueError(f"{where}: invalid domain or split")
                location = (row["domain"], row["split"])
                if groups.setdefault(row["group"], location) != location:
                    raise ValueError(f"{where}: group {row['group']} occurs in multiple domains or splits")
                path = (manifest.parent / row["rgb"]).resolve(strict=True)
                if not path.is_file():
                    raise ValueError(f"{where}: expected a local image file: {path}")
                if "source" in row and not isinstance(row["source"], (str, dict)):
                    raise ValueError(f"{where}: source must be a string or object")
                rows.append((dict(row, source_sha256=file_digest(path)), path))
    if not rows:
        raise ValueError("Input manifests contain no images")
    return rows


def make_prompt(robot, numbers):
    return (
        f"Evaluate physical traversal risk for this robot: {robot}\n"
        f"The image has numbered mask outlines. Rate each of these region IDs once: {numbers}. "
        "Use the visible surface, surroundings, and robot constraints. The white region outlines and numbers have no risk meaning. "
        "Rate physical risk independently of route preference. Low = visible evidence supports passage; "
        "medium = visible difficulty warrants caution; high = visible obstacle or hazard exceeds the robot's "
        "capability; unknown = insufficient visual evidence, scale, clearance, or step height to judge. "
        "Unmarked areas are unassessed. Return only a JSON object with a regions array. "
        'Each item has an integer "region_id" and a string "risk" chosen from low, medium, high, unknown.'
    )


def verify_package(output, build_id):
    if not output.is_dir() or output.is_symlink():
        raise ValueError(f"Expected a package directory: {output}")
    metadata = json.loads((output / "bundle.json").read_text(encoding="utf-8"))
    if metadata.get("build_id") != build_id:
        raise ValueError(f"Output belongs to different inputs/settings. Choose a new directory: {output}")
    hashes = metadata["files_sha256"]
    if not {"frames.jsonl", "pending.jsonl"}.issubset(hashes):
        raise ValueError(f"Incomplete package inventory: {output}")
    for name, checksum in hashes.items():
        target = (output / name).resolve(strict=True)
        if not target.is_relative_to(output.resolve()) or file_digest(target) != checksum:
            raise ValueError(f"Invalid packaged asset: {name}")
    return metadata["counts"]


def make_view(image, source, args):
    from PIL import Image

    w, h = image.size
    box = (0, 0, w, h)
    method = "original_view"
    info = {"requested_fov_deg": [args.target_hfov_deg, args.target_vfov_deg]}
    if args.target_hfov_deg is not None:
        src = source if isinstance(source, dict) else {}
        camera = src.get("intrinsics", src.get("camera", {}))
        if camera.get("model") not in (None, "pinhole", "rectified_pinhole") or any(camera.get("distortion", [])):
            raise ValueError("Camera calibration must describe a rectified pinhole image")
        if src.get("projection", "pinhole") not in ("pinhole", "rectilinear", "perspective"):
            raise ValueError("Rectify panoramic or distorted input to a perspective view before using FOV cropping.")
        tx, ty = (math.tan(math.radians(a)/2) for a in (args.target_hfov_deg, args.target_vfov_deg))
        camera = dict(camera)
        for field, half in (("hfov_deg",w/2), ("vfov_deg",h/2)):
            if field in src:
                deg = float(src[field])
                if not 0 < deg < 180:
                    raise ValueError(f"Invalid {field}: {deg}")
                camera.setdefault("fx" if field == "hfov_deg" else "fy", half/math.tan(math.radians(deg)/2))
        if "fx" in camera and "fy" in camera:
            cw, ch = camera.get("width", camera.get("image_width", w)), camera.get("height", camera.get("image_height", h))
            if cw <= 0 or ch <= 0 or abs(cw/ch-w/h) > 0.01:
                raise ValueError("Intrinsics dimensions do not match the decoded view")
            fx, fy = float(camera["fx"])*w/cw, float(camera["fy"])*h/ch
            cx = (float(camera.get("cx", (cw-1)/2)) + 0.5)*w/cw
            cy = (float(camera.get("cy", (ch-1)/2)) + 0.5)*h/ch
            if not (fx > 0 and fy > 0 and 0 < cx < w and 0 < cy < h):
                raise ValueError("Invalid source intrinsics")
            hx, hy = fx*tx, fy*ty
            box = (max(0, round(cx-hx)), max(0, round(cy-hy)), min(w, round(cx+hx)), min(h, round(cy+hy)))
            def span(a,b,f):
                return math.degrees(math.atan(a/f) + math.atan(b/f))
            info["achieved_fov_deg"] = [span(cx-box[0],box[2]-cx,fx),span(cy-box[1],box[3]-cy,fy)]
            info["source_intrinsics_px"] = {"fx": fx, "fy": fy, "cx": cx-0.5, "cy": cy-0.5}
            info["limited_by_source"] = hx>cx or hx>w-cx or hy>cy or hy>h-cy
            method = "pinhole_intrinsics_crop"
        else:
            # Unknown focal length: only the requested aspect and centre crop can be reproduced.
            aspect = tx/ty
            crop_h = max(1, round(min(h,w/aspect)*args.fallback_crop_fraction))
            crop_w = max(1, min(w, round(crop_h*aspect)))
            left, top = (w-crop_w)//2, (h-crop_h)//2
            box = (left,top,left+crop_w,top+crop_h)
            method = "approximate_center_crop_uncalibrated"
            info["achieved_fov_deg"] = None
            info["fallback_crop_fraction"] = args.fallback_crop_fraction
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError("Requested field of view is smaller than one pixel")
    rgb = image.crop(box)
    rgb.thumbnail((args.max_side,args.max_side), Image.Resampling.LANCZOS)
    info.update(method=method,crop_xyxy=box,input_size=image.size,output_size=rgb.size)
    return rgb, info


def partition_masks(generator, rgb, key, args):
    import numpy as np
    import torch

    with torch.autocast(device_type=generator.device.type, enabled=False):
        prediction = generator(rgb, points_per_crop=args.points_per_side, points_per_batch=32, crops_n_layers=0)
    masks, scores = prediction["masks"], prediction["scores"]
    if len(masks) != len(scores):
        raise ValueError("SAM mask count differs from predicted IoU count")
    candidates = []
    for raw, score in zip(masks, scores):
        mask = np.asarray(raw, dtype=bool)
        if mask.shape != (rgb.height,rgb.width):
            raise ValueError("SAM returned a mask whose shape differs from the processed RGB")
        area = int(mask.sum())
        if area >= args.min_region_area:
            candidates.append((area,-float(score),digest(np.packbits(mask).tobytes()),mask))
    occupied = np.zeros((rgb.height,rgb.width), dtype=bool)
    kept = []
    for area, negative_score, _, candidate in sorted(candidates,key=lambda c:c[:3]):
        mask = candidate & ~occupied
        remaining = int(mask.sum())
        if remaining < args.min_region_area or remaining < args.min_retained_fraction*area:
            continue
        occupied |= mask
        uid = digest(key.encode() + np.packbits(mask).tobytes())
        kept.append((uid,mask,-negative_score,area))
    kept.sort(key=lambda item: digest((key+item[0]).encode()))
    region_map = np.zeros(occupied.shape, dtype=np.uint16)
    if len(kept)>np.iinfo(np.uint16).max:
        raise ValueError("Too many frame regions for uint16")
    regions = []
    for idx,(uid,mask,score,original_area) in enumerate(kept,1):
        region_map[mask] = idx
        ys,xs=np.nonzero(mask)
        regions.append(dict(region_id=idx,frame_region_id=idx,mask_uid=uid,area_px=len(xs),
                            bbox_xyxy=[int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1],
                            sam_candidate_area_px=original_area,sam_pred_iou=score))
    stats = dict(sam_candidates=len(masks),qualified_candidates=len(candidates),retained=len(regions),
                 void_px=int((~occupied).sum()),total_px=occupied.size)
    return region_map,regions,stats


def neutral_overlay(rgb, region_map, regions):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter

    line = np.zeros(region_map.shape, dtype=bool)
    labels = []
    for region in regions:
        mask = region_map == region["frame_region_id"]
        binary = Image.fromarray(mask.astype("uint8")*255)
        inside = np.asarray(binary.filter(ImageFilter.MinFilter(3))) != 0
        line |= mask & ~inside
        ys,xs = np.nonzero(mask)
        center = np.argmin((xs-xs.mean())**2+(ys-ys.mean())**2)
        labels.append((str(region["region_id"]),int(xs[center]),int(ys[center])))
    edges = Image.fromarray(line.astype("uint8")*255)
    out = rgb.copy()
    out.paste("black",(0,0),edges.filter(ImageFilter.MaxFilter(3)))
    out.paste("white",(0,0),edges)
    draw = ImageDraw.Draw(out)
    for label,x,y in labels:
        bounds = draw.textbbox((0,0),label)
        x = max(0,min(rgb.width-bounds[2]-2,x))
        y = max(0,min(rgb.height-bounds[3]-2,y))
        bounds = draw.textbbox((x,y),label)
        draw.rectangle((bounds[0]-1,bounds[1]-1,bounds[2]+1,bounds[3]+1),fill="black")
        draw.text((x,y),label,fill="white")
    return out


def segment(args, rows, stage, signature):
    import numpy as np
    import torch
    from PIL import Image, ImageOps

    generator = load_sam_generator(args.checkpoint, torch.device(args.device))
    for folder in ("original", "rgb", "marked", "masks", "region_map", "jobs"):
        (stage / folder).mkdir()
    counts = Counter(frames=0, requests=0, regions=0)
    seen_pixels = {}
    with (stage / "frames.jsonl").open("w", encoding="utf-8") as frames, (
            stage / "pending.jsonl").open("w", encoding="utf-8") as pending, torch.inference_mode():
        for row, path in rows:
            if file_digest(path) != row["source_sha256"]:
                raise ValueError(f"Input changed while building package: {path}")
            with Image.open(path) as image:
                original = ImageOps.exif_transpose(image).convert("RGB")
            rgb, transform = make_view(original,row.get("source"),args)
            key = frame_key(rgb)
            partition = (row["domain"], row["split"])
            for pixel_hash in (key,frame_key(original)):
                if seen_pixels.setdefault(pixel_hash,partition) != partition:
                    raise ValueError(f"Duplicate decoded RGB crosses domains or splits: {row['id']}")
            stem = digest(row["id"].encode())[:32]
            rgb_name = f"rgb/{stem}.png"
            marked_name = f"marked/{stem}.png"
            mask_name = f"masks/{key}.npz"
            map_name = f"region_map/{stem}.png"
            rgb.save(stage / rgb_name)
            original_name = rgb_name
            if original.size != rgb.size or transform["crop_xyxy"] != (0,0,*original.size):
                original_name = f"original/{stem}.png"
                original.save(stage / original_name)
            label_map,regions,stats = partition_masks(generator,rgb,key,args)
            mask_tensor = np.empty((len(regions),rgb.height,rgb.width),dtype=bool)
            for idx in range(len(regions)):
                mask_tensor[idx] = label_map == idx+1
            np.savez_compressed(stage / mask_name,rgb_sha256=key,masks=mask_tensor)
            del mask_tensor
            Image.fromarray(label_map).save(stage / map_name)
            neutral_overlay(rgb,label_map,regions).save(stage / marked_name)
            item = {k: row[k] for k in ("dataset","domain","group","split")}
            item.update(frame_id=row["id"],filename=path.name,rgb=rgb_name,marked=marked_name,
                        masks=mask_name,region_map=map_name,void_id=0)
            frame = dict(item,regions=regions,source=row.get("source"),source_sha256=row["source_sha256"],
                         frame_sha256=key,original_rgb=original_name,original_size=original.size,
                         width=rgb.width,height=rgb.height,transform=transform,partition_stats=stats,custom_ids=[])
            # Keep spatial neighbours together, then assign arbitrary labels within each question.
            spatial_order = sorted(regions,key=lambda r:(sum(r["bbox_xyxy"][0::2]),sum(r["bbox_xyxy"][1::2])))
            for start in range(0,len(regions),args.regions_per_request):
                batch = sorted(spatial_order[start:start+args.regions_per_request],key=lambda r:r["region_id"])
                batch = [dict(r,region_id=i) for i,r in enumerate(batch,1)]
                boxes = [r["bbox_xyxy"] for r in batch]
                margin_x,margin_y = round(rgb.width*0.14),round(rgb.height*0.14)
                crop = (max(0,min(b[0] for b in boxes)-margin_x), max(0,min(b[1] for b in boxes)-margin_y),
                        min(rgb.width,max(b[2] for b in boxes)+margin_x), min(rgb.height,max(b[3] for b in boxes)+margin_y))
                job_img = f"jobs/{stem}-{start:04d}.png"
                neutral_overlay(rgb,label_map,batch).crop(crop).save(stage / job_img)
                prompt = make_prompt(args.robot,[r["region_id"] for r in batch])
                request_key = [FORMAT,row["id"],key,[r["mask_uid"] for r in batch],crop,args.model,prompt]
                custom_id = "risk-" + digest(json_text(request_key).encode())[:48]
                job = dict(item,regions=batch,custom_id=custom_id,robot=args.robot,model=args.model,prompt=prompt,
                           marked=job_img,marked_crop_xyxy=crop)
                pending.write(json_text(job)+"\n")
                frame["custom_ids"].append(custom_id)
            counts["requests"] += len(frame["custom_ids"])
            frames.write(json_text(frame) + "\n")
            counts.update({"frames":1,row["domain"]:1,"regions":len(regions)})
    files = {p.relative_to(stage).as_posix(): file_digest(p) for p in sorted(stage.rglob("*")) if p.is_file()}
    summary = dict(signature, counts=dict(counts), files_sha256=files)
    (stage / "bundle.json").write_text(json_text(summary)+"\n",encoding="utf-8")
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", action="append", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Local Transformers SAM ViT-B directory")
    parser.add_argument("--output", type=Path, required=True, help="New directory or identical completed package")
    parser.add_argument("--robot", required=True, help="Target platform and physical traversal constraints")
    parser.add_argument("--model", default="Qwen3.5-9B", help="Intended annotation model, never loaded here")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-side", type=int, default=640, help="Maximum processed RGB side, aspect preserved")
    parser.add_argument("--target-hfov-deg", type=float)
    parser.add_argument("--target-vfov-deg", type=float)
    parser.add_argument("--fallback-crop-fraction", type=float, default=0.8)
    parser.add_argument("--points-per-side", type=int, default=32)
    parser.add_argument("--min-region-area", type=int, default=64, help="Minimum area in processed pixels")
    parser.add_argument("--min-retained-fraction", type=float, default=0.15)
    parser.add_argument("--regions-per-request", type=int, default=8)
    args = parser.parse_args()
    angles = (args.target_hfov_deg,args.target_vfov_deg)
    if any(a is not None for a in angles) and not all(a is not None and 0<a<180 for a in angles):
        parser.error("provide horizontal and vertical target FOV together, each between 0 and 180 degrees")
    if not (0<args.fallback_crop_fraction<=1 and 0<=args.min_retained_fraction<=1):
        parser.error("invalid crop or retained fraction")
    if min(args.points_per_side,args.min_region_area)<1 or not 1<=args.regions_per_request<=12:
        parser.error("positive SAM resolution/area and between 1 and 12 regions per request required")
    if not args.robot.strip() or not args.model.strip() or args.max_side < 1:
        parser.error("robot/model must be nonempty and max-side positive")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    rows = read_inputs(args.manifest)
    if not args.checkpoint.is_dir():
        parser.error("checkpoint must be an existing local directory")
    model_files = [p for p in sorted(args.checkpoint.iterdir()) if p.suffix in (".json", ".bin", ".safetensors")]
    if not any(p.suffix in (".safetensors", ".bin") for p in model_files):
        parser.error("checkpoint has no local model weights")
    settings = dict(dataset_name="WalkRisk-RGB v1", release="walkrisk-rgb-v1", format=FORMAT, robot=args.robot, model=args.model, device=args.device, max_side=args.max_side,
                    target_fov_deg=angles, fallback_crop_fraction=args.fallback_crop_fraction,
                    points_per_side=args.points_per_side, min_region_area=args.min_region_area,
                    min_retained_fraction=args.min_retained_fraction, regions_per_request=args.regions_per_request,
                    checkpoint_sha256={p.name: file_digest(p) for p in model_files})
    build_id = digest(json_text([settings, [row for row, _ in rows]]).encode())
    output = args.output.absolute()
    if output.exists() or output.is_symlink():
        counts = verify_package(output, build_id)
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".sam-stage-", dir=output.parent) as temp:
            stage = Path(temp) / "bundle"
            stage.mkdir()
            counts = segment(args, rows, stage, dict(settings, build_id=build_id))
            try:
                stage.rename(output)
            except OSError:
                if not output.exists():
                    raise
                counts = verify_package(output, build_id)
    print(json_text(dict(output=str(output), build_id=build_id, counts=counts)))


if __name__ == "__main__":
    main()
