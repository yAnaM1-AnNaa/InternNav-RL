"""Test calibration geometry and tracking on synthetic data with known values."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from scripts.eval.camera_consistency import CAMERA_AXES, Tracks, analyze, calibrate, sample_depth, track_pair


class CameraConsistencyTest(unittest.TestCase):
    def test_reads_pose_columns_from_state_then_legacy_sidecar(self):
        def return_poses(rgb, depth, positions, quaternions, *, robot_positions, **settings):
            return quaternions, robot_positions

        with tempfile.TemporaryDirectory() as directory, \
                patch('scripts.eval.camera_consistency.calibrate', new=return_poses):
            root = Path(directory)
            np.save(root / 'rgb.npy', np.zeros((8, 16, 16, 3), dtype=np.uint8))
            np.save(root / 'depth.npy', np.ones((8, 16, 16), dtype=np.float32))
            camera_positions = np.ones((8, 3))
            robot_positions = np.full((8, 3), 2.0)
            orientations = np.tile([1, 0, 0, 0], (8, 1))
            np.savez(root / 'state.npz', camera_position=camera_positions, camera_orientation=orientations,
                     robot_position=robot_positions)
            np.savez(root / 'orientation.npz', camera_orientation=-orientations, robot_position=-robot_positions)
            quaternions, positions = analyze(root)
            np.testing.assert_equal(quaternions, orientations)
            np.testing.assert_equal(positions, robot_positions)

            np.savez(root / 'state.npz', camera_position=camera_positions)
            quaternions, positions = analyze(root)
            np.testing.assert_equal(quaternions, -orientations)
            np.testing.assert_equal(positions, -robot_positions)

    def test_depth_sampling_keeps_only_continuous_uncensored_interiors(self):
        depth = np.array([[0.50, 0.51, 0.52, 0.52], [0.51, 0.52, 0.52, 1.00],
                          [0.50, 0.51, 0.10, 0.12], [0.49, 0.50, 0.18, 0.12]])
        pixels = np.array([[0.5, 0.5], [2.5, 0.5], [1.4, 1.4], [-0.5, 0], [1, 3]])
        samples, valid = sample_depth(depth, pixels, clip=1.0)
        np.testing.assert_equal(valid, [True, False, False, False, False])
        self.assertAlmostEqual(samples[0], 0.51)

    def test_tracking_recovers_the_shift_of_a_textured_image(self):
        generator = np.random.default_rng(3)
        image = generator.integers(0, 256, (96, 112), dtype=np.uint8)
        shifted = cv2.warpAffine(image, np.float32([[1, 0, 4], [0, 1, 3]]), (112, 96))
        depth = np.full(image.shape, 0.5)
        pair = track_pair(image, shifted, depth, depth, 4, 1.0)
        self.assertIsNotNone(pair)
        self.assertGreater(len(pair.depth_from), 35)
        self.assertEqual((pair.frame_from, pair.frame_to), (4, 5))
        np.testing.assert_allclose(np.median(pair.pixels_to - pair.pixels_from, axis=0), [4, 3], atol=0.1)

    def test_recovers_focal_lengths_scale_and_axis_convention_with_held_out_frames(self):
        rng = np.random.default_rng(9)
        count, height, width = 16, 96, 128
        focal = np.array([70.0, 80.0])
        center = np.array([(width - 1) / 2, (height - 1) / 2])
        angles = np.linspace(-0.4, 0.5, count)
        attitudes = Rotation.from_euler('z', angles[:, None])
        xyzw = attitudes.as_quat()
        quaternions = xyzw[:, [3, 0, 1, 2]]
        world_from_camera = attitudes.as_matrix() @ CAMERA_AXES['isaac_world']
        sample = np.arange(count)
        positions = np.column_stack((sample * 0.05, np.sin(sample) * 0.04, 1.6 + 0.012 * np.cos(sample)))
        robot_positions = positions - np.array([0.0, 0.0, 0.7])
        true_scale = 10.0

        tracks = []
        for index in range(count - 1):
            first = rng.uniform([20.0, 16.0], [108.0, 80.0], (90, 2))
            z = rng.uniform(1.3, 5.0, len(first))
            source = np.column_stack(((first - center) / focal, np.ones(len(first)))) * z[:, None]
            absolute = source @ world_from_camera[index].T + positions[index]
            destination = (absolute - positions[index + 1]) @ world_from_camera[index + 1]
            second = destination[:, :2] / destination[:, 2:] * focal + center
            tracks.append(Tracks(first, second, z / true_scale, destination[:, 2] / true_scale, index, index + 1))

        rgb = np.zeros((count, height, width, 3), dtype=np.uint8)
        depth = np.zeros((count, height, width), dtype=np.float32)
        with patch('scripts.eval.camera_consistency.matching_tracks', return_value=tracks):
            report = calibrate(rgb, depth, positions, quaternions, robot_positions=robot_positions, camera_yaw=angles)
        self.assertEqual(report['best_training_axes'], 'isaac_world')
        self.assertLess(report['training_pairs'][-1][-1], report['held_out_pairs'][0][0])
        model = report['models']['isaac_world']
        self.assertAlmostEqual(model['fx_px'], focal[0], places=4)
        self.assertAlmostEqual(model['fy_px'], focal[1], places=4)
        self.assertAlmostEqual(model['depth_m_per_unit'], true_scale, places=4)
        self.assertAlmostEqual(model['held_out']['pixel_error_px']['p50'], 0, places=5)
        self.assertAlmostEqual(model['held_out']['abs_depth_error_m']['p50'], 0, places=5)
        self.assertAlmostEqual(model['camera_yaw_abs_difference_deg']['p95'], 0, places=5)
        self.assertAlmostEqual(report['camera_minus_robot_world_z_m']['median'], 0.7)
        self.assertGreater(report['models']['usd']['held_out']['pixel_error_px']['p50'], 1.0)


if __name__ == '__main__':
    unittest.main()
