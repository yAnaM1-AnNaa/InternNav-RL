from math import sqrt

import numpy as np
import pytest

from scripts.eval.gs_camera import _decode_vertices, camera_intrinsics, view_matrix


@pytest.mark.parametrize(("orientation", "right", "ahead"), [
    ([0, 0, 0, 1], [1, 0, 0], [0, 0, -1]),
    ([0, sqrt(0.5), 0, sqrt(0.5)], [0, 0, -1], [-1, 0, 0]),
])
def test_habitat_pose_projects_camera_axes(orientation, right, ahead):
    eye = np.array([2, 5, -7])
    matrix = view_matrix(eye, orientation)
    for offset, expected in [
        ([0, 0, 0], [0, 0, 0]),
        (right, [1, 0, 0]),
        ([0, 1, 0], [0, -1, 0]),
        (ahead, [0, 0, 1]),
    ]:
        np.testing.assert_allclose(matrix @ np.r_[eye + offset, 1], [*expected, 1], atol=1e-6)


def test_hfov_preserves_square_pixels():
    np.testing.assert_allclose(
        camera_intrinsics(640, 480, 90),
        [[320, 0, 320], [0, 320, 240], [0, 0, 1]],
    )


@pytest.mark.parametrize("degree", [0, 1, 3])
def test_channel_major_sh_is_interleaved(degree):
    count = (degree + 1)**2 - 1
    fields = ["x", "y", "z", "opacity"]
    fields += [f"{prefix}_{i}" for prefix, size in
               [("rot", 4), ("scale", 3), ("f_dc", 3), ("f_rest", 3 * count)]
               for i in reversed(range(size))]
    vertices = np.zeros(1, dtype=[(name, "f4") for name in fields])
    for channel in range(3):
        vertices[f"f_dc_{channel}"] = 10 * channel
        for j in range(count):
            vertices[f"f_rest_{channel * count + j}"] = 10 * channel + j + 1
    *_, sh, detected_degree = _decode_vertices(vertices)
    assert detected_degree == degree
    np.testing.assert_array_equal(sh[0], np.arange(count + 1)[:, None] + [0, 10, 20])
