"""Color a WalkRisk-RGB region map from completed region labels, without model inference."""
import argparse
import filecmp
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

# RGBA alpha zero leaves every unsegmented pixel transparent.
COLORS = {
    "void": (0, 0, 0, 0),
    "low": (0, 176, 80, 255),
    "medium": (255, 215, 0, 255),
    "high": (255, 0, 0, 255),
    "unknown": (128, 128, 128, 255),
}
CODES = {risk: index for index, risk in enumerate(COLORS)}


def colorize(region_map, labels):
    values = set(int(n) for n in np.unique(region_map)) - {0}
    if values != set(labels):
        raise ValueError("Risk labels must cover exactly the nonzero IDs in the region map")
    if any(risk not in CODES or risk == "void" for risk in labels.values()):
        raise ValueError("Expected low, medium, high or unknown for each nonzero region")
    lut = np.zeros(max(values, default=0) + 1, dtype=np.uint8)
    for region_id, risk in labels.items():
        lut[region_id] = CODES[risk]
    codes = lut[region_map]
    rgba = np.asarray(list(COLORS.values()), dtype=np.uint8)[codes]
    return codes, rgba


def render(frames, labels_file, target, opacity):
    records = json.loads(labels_file.read_text(encoding="utf-8"))
    if records["status"] != "pseudo_labeled" or records["dataset_name"] != "WalkRisk-RGB v1":
        raise ValueError("Risk images require imported WalkRisk-RGB v1 labels")
    root = frames.resolve().parent
    with frames.open(encoding="utf-8") as stream:
        geometry = {row["frame_id"]: row for row in map(json.loads, stream)}
    seen = set()
    for folder in ("class_ids", "colors", "overlays"):
        (target / folder).mkdir()
    with (target / "index.jsonl").open("w", encoding="utf-8") as index:
        for frame in records["frames"]:
            key = frame["frame_id"]
            if key in seen or key not in geometry:
                raise ValueError(f"Duplicate or unknown frame: {key}")
            seen.add(key)
            original = geometry[key]
            if (frame["source_dataset"] != original["dataset"] or frame["filename"] != original["rgb"]
                    or frame["source_filename"] != original["filename"] or frame["custom_ids"] != original["custom_ids"]):
                raise ValueError(f"Frame identity mismatch: {key}")
            with Image.open(root / original["region_map"]) as image:
                region_map = np.asarray(image).copy()
            if region_map.ndim != 2 or region_map.dtype.kind not in "ui" or region_map.min() < 0:
                raise ValueError(f"Invalid region map for {key}")
            if frame["regions"].get("0") != "unknown":
                raise ValueError(f"Void ID 0 must remain unassessed: {key}")
            labels = {int(number): value for number, value in frame["regions"].items() if number != "0"}
            codes, rgba = colorize(region_map, labels)
            filename = Path(original["rgb"]).stem + ".png"
            with Image.open(root / original["rgb"]) as image:
                source = image.convert("RGBA")
            if source.size != (region_map.shape[1], region_map.shape[0]):
                raise ValueError(f"RGB/region map size mismatch: {key}")
            Image.fromarray(codes).save(target / "class_ids" / filename)
            Image.fromarray(rgba).save(target / "colors" / filename)
            rgba[..., 3] = np.rint(rgba[..., 3] * opacity).astype(np.uint8)
            overlay = Image.alpha_composite(source, Image.fromarray(rgba)).convert("RGB")
            overlay.save(target / "overlays" / filename)
            index.write(json.dumps(dict(frame_id=key, filename=filename, source=frame["source_filename"])) + "\n")
    legend = {risk: dict(class_id=CODES[risk], rgba=color) for risk, color in COLORS.items()}
    (target / "legend.json").write_text(json.dumps(legend, indent=2) + "\n", encoding="utf-8")
    return len(seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True, help="Simple JSON produced by risk_label_io import")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--opacity", type=float, default=0.55)
    args = parser.parse_args()
    target = args.output.absolute()
    if target.is_symlink() or (target.exists() and not target.is_dir()) or not 0 < args.opacity <= 1:
        parser.error("Expected an output directory and opacity in (0,1]")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
        stage = Path(temporary) / "risk-maps"
        stage.mkdir()
        count = render(args.frames, args.labels, stage, args.opacity)
        try:
            stage.rename(target)
        except OSError:
            if not target.is_dir():
                raise
            generated = {item.relative_to(stage) for item in stage.rglob("*") if item.is_file()}
            previous = {item.relative_to(target) for item in target.rglob("*") if item.is_file()}
            if generated != previous or any(not filecmp.cmp(stage / f, target / f, shallow=False) for f in generated):
                raise ValueError(f"Existing output differs; choose a new directory: {target}")
    print(f"{count} labeled frames rendered in {target}")


if __name__ == "__main__":
    main()
