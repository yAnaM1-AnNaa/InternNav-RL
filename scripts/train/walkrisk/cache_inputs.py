"""Read registered frame labels and pool them on the same grid as the RGB encoder."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


WIDTH, HEIGHT, PATCH = 448, 336, 14
GRID = (HEIGHT // PATCH, WIDTH // PATCH)
GRADES = ("risk_grade", "weak_grade", "geom_grade")
GEOMETRY = ("intrinsics", "up_camera", "camera_height_m", "walk_roi")


def read_manifest(path, *, check_files=True):
    rows, ids, group_splits, rgb_splits = [], set(), {}, {}
    for line_num, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            for key in ("id", "group", "split", "rgb"):
                if not isinstance(row[key], str) or not row[key].strip():
                    raise ValueError(f"{key} must be a nonempty string")
            frame_id, group, split = row["id"], row["group"], row["split"]
            if frame_id in ids:
                raise ValueError(f"duplicate id {frame_id!r}")
            if split not in ("train", "val", "test") or group_splits.setdefault(group, split) != split:
                raise ValueError(f"invalid split or group crossing splits: {group!r}, {split!r}")
            ids.add(frame_id)
            for key in ("rgb", *GRADES, "valid_mask", "depth", "teacher_risk", "walk_roi"):
                if row.get(key) is not None:
                    filename = (path.parent / row[key]).resolve()
                    if check_files and not filename.is_file():
                        raise FileNotFoundError(filename)
                    row[key] = filename
            if rgb_splits.setdefault(row["rgb"], split) != split:
                raise ValueError(f"same RGB file occurs in multiple splits: {row['rgb']}")
            if row.get("depth") is not None and row.get("depth_unit") not in ("m", "mm"):
                raise ValueError("depth requires explicit depth_unit 'm' or 'mm'")
            if row.get("depth") is not None and row.get("depth_type", "optical_z") != "optical_z":
                raise ValueError("depth must be optical-axis Z in the aligned RGB camera frame")
            if row.get("geom_grade") is None and any(row.get(k) is not None for k in GEOMETRY):
                missing = [k for k in ("depth", *GEOMETRY) if row.get(k) is None]
                if missing:
                    raise ValueError(f"incomplete geometry supervision, missing {', '.join(missing)}")
            if row.get("teacher_space", "rgb") not in ("rgb", "stepp_700_letterbox"):
                raise ValueError("teacher_space must be rgb or stepp_700_letterbox")
            rows.append(row)
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"{path}:{line_num}: {exc}") from exc
    if not rows:
        raise ValueError(f"empty manifest: {path}")
    return rows


def read_plane(path):
    if path.suffix.lower() == ".npy":
        array = np.load(path, allow_pickle=False)
    else:
        with Image.open(path) as img:
            array = np.array(img)
    if array.ndim != 2 or array.dtype.kind not in "bufi":
        raise ValueError(f"{path}: expected a numeric single-channel raster")
    return array


def letterbox(src_hw, dst_hw):
    h, w = src_hw
    dh, dw = dst_hw
    scale = min(dh / h, dw / w)
    fh, fw = max(1, round(h * scale)), max(1, round(w * scale))
    return (dh - fh) // 2, (dw - fw) // 2, fh, fw


class PatchGrid:
    def __init__(self, src_hw):
        self.src_hw = src_hw
        self.y, self.x, self.h, self.w = letterbox(src_hw, (HEIGHT, WIDTH))

    def canvas(self, array, interpolation):
        out = np.zeros((HEIGHT, WIDTH, *array.shape[2:]), dtype=array.dtype)
        out[self.y:self.y + self.h, self.x:self.x + self.w] = cv2.resize(
            array, (self.w, self.h), interpolation=interpolation
        )
        return out

    def mean(self, array):
        canvas = self.canvas(np.asarray(array, dtype=np.float32), cv2.INTER_AREA)
        return canvas.reshape(GRID[0], PATCH, GRID[1], PATCH).mean(axis=(1, 3))

    def peak(self, array):
        # Nearest covers upsampling; source pixel centres retain thin peaks under downsampling.
        canvas = self.canvas(array, cv2.INTER_NEAREST)
        out = canvas.reshape(GRID[0], PATCH, GRID[1], PATCH).max(axis=(1, 3))
        h, w = self.src_hw
        ys = ((self.y + (np.arange(h) + 0.5) * self.h / h) / PATCH).astype(int)
        xs = ((self.x + (np.arange(w) + 0.5) * self.w / w) / PATCH).astype(int)
        np.maximum.at(out, (ys[:, None], xs[None, :]), array)
        return out


def mean_known(grid, values, known):
    mass = grid.mean(known)
    numer = grid.mean(np.where(known, values, 0.0))
    return np.divide(numer, mass, out=np.full(GRID, np.nan, np.float32), where=mass > 1e-6)


def geometry_source(row):
    if row.get("geom_grade") is not None:
        return "provided"
    return "calibrated_depth" if row.get("walk_roi") is not None else "none"


def prepare_frame(row):
    with Image.open(row["rgb"]) as img:
        rgb = np.array(img.convert("RGB"))
    src_hw = rgb.shape[:2]
    grid = PatchGrid(src_hw)

    def aligned(key):
        data = read_plane(row[key])
        if data.shape != src_hw:
            raise ValueError(f"{key}: shape {data.shape} differs from RGB {src_hw}; register to RGB first")
        return data

    pixels = np.ones(src_hw, dtype=bool)
    def binary_mask(key):
        mask = aligned(key)
        if not np.isin(mask, [0, 1, 255]).all():
            raise ValueError(f"{key} must use 0 for invalid and 1 or 255 for valid")
        return mask != 0

    if row.get("valid_mask") is not None:
        pixels = binary_mask("valid_mask")
    coverage = grid.mean(pixels)
    valid = coverage >= 0.5
    if not valid.any():
        raise ValueError("frame has no patch with at least 50% valid RGB content")
    fields = {"valid": valid}
    depth = np.full(GRID, np.nan, dtype=np.float32)
    geometry = None
    if row.get("depth") is not None:
        values = aligned("depth").astype(np.float32)
        if row["depth_unit"] == "mm":
            values *= 0.001
        known = pixels & np.isfinite(values) & (values >= 0.1) & (values <= 20)
        depth = mean_known(grid, values, known)
        depth[~valid] = np.nan
        if geometry_source(row) == "calibrated_depth":
            from .geometry import hazard_grades

            geometry = hazard_grades(
                values, known, np.asarray(row["intrinsics"]), np.asarray(row["up_camera"]),
                float(row["camera_height_m"]), binary_mask("walk_roi") & pixels,
            )
    fields["depth_gt"] = depth
    for key in GRADES:
        result = np.zeros(GRID, dtype=np.uint8)
        source = aligned(key) if row.get(key) is not None else None
        if key == "geom_grade" and source is None:
            source = geometry
        if source is not None:
            levels = [1, 3] if key == "geom_grade" else [1, 2, 3]
            if not np.isin(source, [0, *levels]).all():
                raise ValueError(f"{key}: allowed values are {[0, *levels]}")
            mass = np.stack([grid.mean((source == level) & pixels) for level in levels])
            # Geometric boundaries can be only 1-2 source pixels wide. Require
            # 1% coverage there; region labels need 10% to override the vote.
            high_area = 0.01 if key == "geom_grade" else 0.1
            winner = np.asarray(levels, dtype=np.uint8)[mass.argmax(axis=0)]
            known = (mass.sum(axis=0) >= 0.5 * coverage) & valid
            result[known] = winner[known]
            result[(mass[-1] >= high_area * coverage) & valid] = 3
        fields[key] = result

    teacher = np.full(GRID, np.nan, dtype=np.float32)
    if row.get("teacher_risk") is not None:
        values = read_plane(row["teacher_risk"])
        if values.dtype.kind != "f" or np.isinf(values).any() or ((values < 0) | (values > 1)).any():
            raise ValueError("teacher_risk needs calibrated float scores in [0,1], NaN for unknown")
        values = values.astype(np.float32)
        if row.get("teacher_space", "rgb") == "stepp_700_letterbox":
            if values.shape != (50, 50):
                raise ValueError("stepp_700_letterbox expects a 50x50 patch grid")
            y, x, h, w = letterbox(src_hw, (700, 700))
            roi = values.repeat(14, axis=0).repeat(14, axis=1)[y:y + h, x:x + w]
            values = cv2.resize(roi, src_hw[::-1], interpolation=cv2.INTER_NEAREST)
        if values.shape != src_hw:
            raise ValueError("teacher_risk needs RGB-aligned scores or explicit stepp_700_letterbox")
        known = pixels & np.isfinite(values)
        mean = mean_known(grid, values, known)
        peak = grid.peak(np.where(known, values, 0.0))
        teacher = 0.5 * (mean + peak)
        teacher[~valid] = np.nan
    fields["teacher_risk"] = teacher
    rgb[~pixels] = 0
    pixel_weight = grid.canvas(pixels.astype(np.float32), cv2.INTER_AREA)
    return grid.canvas(rgb, cv2.INTER_CUBIC), fields, pixel_weight
