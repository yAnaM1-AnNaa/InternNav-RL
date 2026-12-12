"""Render static Habitat-GS PLYs from Habitat world-space sensor poses."""
from math import isqrt, radians, tan

import numpy as np


def view_matrix(position_xyz, orientation_xyzw):
    """Return the world-to-camera matrix in gsplat's right/down/forward frame."""
    position = np.asarray(position_xyz, dtype=np.float64)
    q = np.asarray(orientation_xyzw, dtype=np.float64)
    if position.shape != (3,) or q.shape != (4,) or not (
        np.isfinite(position).all() and np.isfinite(q).all()
    ):
        raise ValueError("Expected finite xyz position and xyzw rotation")
    norm = np.linalg.norm(q)
    if not norm:
        raise ValueError("Quaternion must be nonzero")
    x, y, z, w = q / norm
    rotation = np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ])
    view_rotation = np.array([1, -1, -1])[:, None] * rotation.T
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, :3] = view_rotation
    matrix[:3, 3] = -view_rotation @ position
    return matrix


def camera_intrinsics(width, height, hfov_deg):
    """Return centered pinhole intrinsics with square pixels."""
    if width <= 0 or height <= 0 or not (0 < hfov_deg < 180):
        raise ValueError("Resolution must be positive and HFOV must be between 0 and 180")
    focal = width / (2 * tan(radians(hfov_deg) / 2))
    return np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]],
                    dtype=np.float32)


def _decode_vertices(vertices):
    def columns(names):
        return np.column_stack([vertices[name] for name in names]).astype(np.float32)

    indices = sorted(int(name[7:]) for name in vertices.dtype.names
                     if name.startswith("f_rest_"))
    coefficients = 1 + len(indices) // 3
    degree = isqrt(coefficients) - 1
    if indices != list(range(3 * (coefficients - 1))) or (degree + 1)**2 != coefficients:
        raise ValueError("Invalid PLY spherical harmonic property layout")
    if degree > 4:
        raise ValueError("gsplat supports spherical harmonic degrees up to 4")
    colors = np.empty((len(vertices), coefficients, 3), dtype=np.float32)
    colors[:, 0, :] = columns([f"f_dc_{i}" for i in range(3)])
    if indices:
        rest = columns([f"f_rest_{i}" for i in indices])
        colors[:, 1:, :] = rest.reshape(len(vertices), 3, coefficients - 1).transpose(0, 2, 1)
    return (
        columns(["x", "y", "z"]),
        columns([f"rot_{i}" for i in range(4)]),
        columns([f"scale_{i}" for i in range(3)]),
        np.asarray(vertices["opacity"], dtype=np.float32).copy(),
        colors,
        degree,
    )


class GaussianRenderer:
    """Rasterize an aligned static .gs.ply in Habitat world coordinates, in meters."""

    def __init__(self, path, width=640, height=480, hfov_deg=79., device="cuda:0",
                 *, render_depth=True, near_plane=0.01, far_plane=1000.0):
        import torch
        from gsplat import rasterization
        from plyfile import PlyData

        if not (np.isfinite(near_plane) and np.isfinite(far_plane)
                and 0 < near_plane < far_plane):
            raise ValueError("Clip planes must be finite with 0 < near_plane < far_plane")
        intrinsics = camera_intrinsics(width, height, hfov_deg)
        vertices = PlyData.read(str(path))["vertex"].data
        means, quats, scales, opacities, colors, self.sh_degree = _decode_vertices(vertices)
        self.width = width
        self.height = height
        self.device = torch.device(device)
        self.render_depth = render_depth
        self.near_plane = near_plane
        self.far_plane = far_plane
        self._torch = torch
        self._rasterization = rasterization

        def upload(array):
            return torch.as_tensor(array, dtype=torch.float32, device=self.device)

        self._intrinsics = upload(intrinsics)[None]
        self._means = upload(means)
        self._quats = torch.nn.functional.normalize(upload(quats), dim=-1)
        self._scales = upload(scales).exp()
        self._opacities = upload(opacities).sigmoid()
        self._colors = upload(colors)

    def render(self, position_xyz, orientation_xyzw):
        """Return RGB uint8 and optional expected axial depth float32 in meters.

        Pass the sensor's world pose. Pixels with opacity <= 0.01 use far_plane.
        """
        torch = self._torch
        matrix = view_matrix(position_xyz, orientation_xyzw)
        with torch.inference_mode(), torch.cuda.device(self.device):
            view = torch.as_tensor(matrix, device=self.device)[None]
            pixels, alpha, _ = self._rasterization(
                self._means, self._quats, self._scales, self._opacities,
                self._colors, view, self._intrinsics, self.width, self.height,
                near_plane=self.near_plane, far_plane=self.far_plane,
                sh_degree=self.sh_degree,
                render_mode="RGB+ED" if self.render_depth else "RGB",
            )
            rgb = pixels[0, ..., :3].clamp(0, 1).mul(255).round().to(torch.uint8).cpu().numpy()
            depth = None
            if self.render_depth:
                depth = torch.where(alpha[0, ..., 0] > 0.01, pixels[0, ..., 3], self.far_plane)
                depth = depth.float().cpu().numpy()
        return rgb, depth
