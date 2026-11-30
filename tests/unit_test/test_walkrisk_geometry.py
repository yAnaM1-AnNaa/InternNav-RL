import unittest

import numpy as np

from scripts.train.walkrisk.geometry import hazard_grades


class WalkRiskGeometryTests(unittest.TestCase):
    def setUp(self):
        self.h, self.w = 44, 48
        self.k = (80, 80, 24, -4)
        v, u = np.indices((self.h, self.w))
        self.rays = np.stack(((u - 24) / 80, (v + 4) / 80, np.ones_like(v)), axis=-1)
        self.up = (0, -1, 0)
        self.height = 0.60
        self.mask = np.ones((self.h, self.w), dtype=bool)

    def grades(self, depth, up=None, valid=None, roi=None):
        return hazard_grades(depth, self.mask if valid is None else valid, self.k,
                             self.up if up is None else up, self.height, self.mask if roi is None else roi)

    def test_level_floor_remains_unknown_at_different_camera_pitches(self):
        for pitch in (0, 0.26):
            up = (0, -np.cos(pitch), -np.sin(pitch))
            depth = -self.height / (self.rays @ up)
            self.assertFalse(self.grades(depth, up=up).any())

    def test_supported_rise_and_drop_find_two_ground_edge_pixels(self):
        boundary = self.w // 2
        for step in (0.18, -0.18):
            depth = self.height / self.rays[..., 1]
            depth[:, boundary:] = (self.height - step) / self.rays[:, boundary:, 1]
            grade = self.grades(depth)
            np.testing.assert_array_equal(grade[25, boundary-1:boundary+1], [3, 3])
            self.assertEqual(grade[25, 5], 0)
            self.assertEqual(grade[25, -5], 0)

    def test_shallow_and_steep_slopes_use_camera_calibration(self):
        for angle, expected in ((12, 0), (32, 3)):
            n = np.array([np.sin(np.deg2rad(angle)), -np.cos(np.deg2rad(angle)), 0.0])
            denominator = self.rays @ n
            depth = np.divide(n @ [0, self.height, 2], denominator,
                              out=np.full_like(denominator, np.nan), where=np.abs(denominator) > 1e-7)
            self.assertEqual(self.grades(depth)[25, 24], expected)

    def test_holes_dead_zone_outside_corridor_and_body_height_are_excluded(self):
        depth = np.full(self.mask.shape, 1.4)
        depth[15, 21] = np.nan
        depth[16, 21] = 0.45
        depth[17, 21] = 4
        valid = self.mask.copy()
        roi = self.mask.copy()
        valid[18, 21] = False
        roi[:, 8:15] = False
        grade = self.grades(depth, valid=valid, roi=roi)
        self.assertEqual(grade[28, 25], 3)
        self.assertFalse(grade[15:19, 21].any())
        self.assertFalse(grade[:, 8:15].any())
        self.assertFalse(grade[0].any())
        self.assertEqual(grade.dtype, np.uint8)

    def test_single_bad_return_cannot_create_a_step(self):
        depth = self.height / self.rays[..., 1]
        depth[25, 24] *= 0.6
        self.assertFalse(self.grades(depth).any())


if __name__ == "__main__":
    unittest.main()
