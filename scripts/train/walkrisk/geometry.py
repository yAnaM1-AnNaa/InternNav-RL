"""Positive-only near-ground hazard labels from calibrated optical-axis depth."""

import numpy as np


def hazard_grades(depth_m, valid, intrinsics, up_camera, camera_height_m, walk_roi):
    """Return uint8 grades on the original registered depth grid: high=3, unknown=0.

    Depth is optical Z in metres. Pass a rectified pinhole K (or fx, fy, cx, cy),
    the world-up direction in camera coordinates and the camera's height above
    the nominal local floor. A level OpenCV camera has up_camera=(0,-1,0).
    walk_roi is an independent calibrated candidate travel corridor with body,
    sky and unreliable image regions excluded. These labels do not certify
    traversability. A depth hole supplies no evidence of the height below it.
    """
    depth = np.asarray(depth_m, dtype=np.float64)
    valid = np.asarray(valid)
    corridor = np.asarray(walk_roi)
    if depth.ndim != 2 or valid.shape != depth.shape or corridor.shape != depth.shape:
        raise ValueError("Expected registered H x W depth, validity and walk corridor")
    if not np.isin(valid, (0, 1)).all() or not np.isin(corridor, (0, 1)).all():
        raise ValueError("Validity and walk corridor must be binary masks")
    height = float(camera_height_m)
    up = np.asarray(up_camera, dtype=np.float64)
    if up.shape != (3,) or not np.isfinite(up).all() or np.linalg.norm(up) < 1e-8:
        raise ValueError("Expected a finite, nonzero camera-frame world-up vector")
    if not np.isfinite(height) or height <= 0:
        raise ValueError("Camera height above the floor must be finite and positive")
    up = up / np.linalg.norm(up)
    k = np.asarray(intrinsics, dtype=np.float64)
    if k.shape == (4,):
        fx, fy, cx, cy = k
        k = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
    if (k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0
            or not np.allclose(k[2], (0, 0, 1)) or not np.isclose(k[1, 0], 0)):
        raise ValueError("Expected a rectified pinhole K matching the source pixels")

    # The tested optical-depth interval excludes the D455 near dead zone.
    measured = valid.astype(bool) & corridor.astype(bool) & np.isfinite(depth) & (depth >= 0.52) & (depth < 3.5)
    z = np.where(measured, depth, 0.0)
    v, u = np.ogrid[:depth.shape[0], :depth.shape[1]]
    y = (v - k[1, 2]) / k[1, 1]
    x = (u - k[0, 2] - k[0, 1] * y) / k[0, 0]
    xyz = np.stack((x * z, y * z, z), axis=-1)
    floor_height = height + xyz @ up
    # Evidence must lie within 0.50 m above/below local ground.
    near_ground = measured & (np.abs(floor_height) <= 0.50)
    dangerous = np.zeros(depth.shape, dtype=bool)
    # Reject isolated range returns. Require two neighbouring measurements
    # consistent with this point's own visible surface before labelling an edge.
    adjacent = ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:]))
    support = np.zeros(depth.shape, dtype=np.uint8)
    for a, b in adjacent:
        same = near_ground[a] & near_ground[b] & (np.abs(z[a] - z[b]) <= 0.05 + 0.05 * np.minimum(z[a], z[b]))
        support[a] += same
        support[b] += same
    supported = near_ground & (support >= 2)
    for a, b in adjacent:
        jump = supported[a] & supported[b] & (np.abs(floor_height[a] - floor_height[b]) > 0.12)
        # Anchor jumps to a return near the local travel surface.
        jump &= np.minimum(np.abs(floor_height[a]), np.abs(floor_height[b])) <= 0.12
        dangerous[a] |= jump
        dangerous[b] |= jump

    # Two oriented surface normals on opposite sides of a 5-pixel stencil
    # must agree before accepting a slope. This avoids spanning depth edges.
    c = np.s_[2:-2, 2:-2]
    left, right = np.s_[2:-2, :-4], np.s_[2:-2, 4:]
    top, bottom = np.s_[:-4, 2:-2], np.s_[4:, 2:-2]
    reliable = supported[c].copy()
    for n in (left, right, top, bottom):
        reliable &= supported[n] & (np.abs(z[c] - z[n]) <= 0.08 + 0.08 * z[c])
    # The intervening cells also need valid depth and corridor membership.
    for n in (np.s_[2:-2, 1:-3], np.s_[2:-2, 3:-1], np.s_[1:-3, 2:-2], np.s_[3:-1, 2:-2]):
        reliable &= near_ground[n]
    normal1 = np.cross(xyz[c] - xyz[left], xyz[c] - xyz[top])
    normal2 = np.cross(xyz[right] - xyz[c], xyz[bottom] - xyz[c])
    norm1 = np.linalg.norm(normal1, axis=-1)
    norm2 = np.linalg.norm(normal2, axis=-1)
    agree = (normal1 * normal2).sum(axis=-1) >= np.cos(np.deg2rad(20)) * norm1 * norm2
    slope_limit = np.cos(np.deg2rad(25))
    steep = (np.abs(normal1 @ up) < slope_limit * norm1) & (np.abs(normal2 @ up) < slope_limit * norm2)
    dangerous[c] |= reliable & agree & steep & (norm1 > 1e-10) & (norm2 > 1e-10)
    return np.where(dangerous, 3, 0).astype(np.uint8)
