"""CPU tests for paired metrics on independently filtered recording streams."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.eval.compare_recordings import _reply_type, compare


class TestCompareRecordings(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.a, self.b = self.path / "a", self.path / "b"
        self.a.mkdir()
        self.b.mkdir()
        self.expert = np.zeros((18, 3))
        self.expert[:, 0] = np.arange(18) * 0.1

    def write(self, directory, indices, sources, replies, *, scene="scene", route="route", direction=0.0,
              corrupt_frame=None):
        path = directory / f"{scene}-{route}.npz"
        poses = self.expert[indices]
        angles = direction - poses[:, 2]
        deltas = np.zeros((len(indices), 32, 32, 3), dtype=np.float32)
        deltas[..., 0] = 0.2 * np.cos(angles)[:, None, None]
        deltas[..., 1] = 0.2 * np.sin(angles)[:, None, None]
        if corrupt_frame is not None:
            deltas[indices.index(corrupt_frame), 0, 0, 0] = np.nan
        np.savez(path, scene_id=scene, route_id=route, deltas=deltas, poses=poses, indices=indices,
                 expert_poses=self.expert, plan_sources=sources, replies=replies, sensor_stride=1, plan_stride=6)
        return path

    def test_original_pairs_plan_boundaries_turns_and_reply_agreement(self):
        self.expert[6:, 2] = np.pi / 4
        self.write(self.a, [0, 1, 2, 3, 5, 6, 7, 8], [0, 0, 0, 0, 5, 5, 7, 7],
                   ["15 16"] * 4 + ["↑"] * 2 + ["← →"] * 2)
        self.write(self.b, [0, 1, 3, 4, 5, 6, 7, 8], [0, 0, 3, 3, 3, 3, 7, 8],
                   ["18 19"] * 2 + ["→"] * 4 + ["↑", "11 40"], direction=0.25)
        report = compare(self.a, self.b)
        self.assertEqual(report["common_route_count"], 1)
        subsets = report["strata"]
        self.assertEqual(subsets["all"]["common_frames"], 7)
        self.assertEqual(subsets["all"]["common_adjacent_pairs"], 4)
        self.assertEqual(subsets["unpaired_history"]["common_frames"], 3)
        self.assertEqual(subsets["unpaired_history"]["common_adjacent_pairs"], 0)
        self.assertEqual(subsets["both_pixel"]["common_adjacent_pairs"], 1)
        self.assertEqual(subsets["both_arrow"]["common_adjacent_pairs"], 2)
        self.assertEqual(subsets["mixed_or_other"]["common_adjacent_pairs"], 1)
        self.assertEqual(subsets["within_plan"]["common_adjacent_pairs"], 2)
        self.assertEqual(subsets["replan"]["common_adjacent_pairs"], 1)
        self.assertEqual(subsets["boundary_mismatch"]["common_adjacent_pairs"], 1)
        self.assertEqual(subsets["both_arrow/within_plan/turn"]["common_adjacent_pairs"], 1)

        expert = subsets["all"]["default_mean_expert_error_m"]
        self.assertEqual(expert["matched_samples"], 7)
        self.assertAlmostEqual(expert["a"], 0.0, places=6)
        self.assertGreater(expert["b_minus_a"], 0.0)
        self.assertEqual(subsets["all"]["continuity_only_prefix_error_m"]["matched_samples"], 4)

        replies = report["reply_agreement"]
        frames = replies["retained_frames"]
        self.assertEqual(frames["matched"], 7)
        self.assertEqual(frames["matching_type"], 5)
        self.assertEqual(frames["matrix_a_by_b"]["pixel"]["arrow"], 1)
        self.assertEqual(frames["matrix_a_by_b"]["arrow"]["pixel"], 1)
        self.assertEqual(frames["retained_a"]["stop"], 0)
        self.assertEqual(replies["observed_plan_sources"]["matched"], 2)
        self.assertIn("do not identify STOP", report["definitions"]["stop_coverage"])
        json.dumps(report, allow_nan=False)

    def test_bootstrap_pairs_scenes_and_excludes_unmatched_routes(self):
        for scene, angle_a, angle_b in (("a", 0.0, 0.25), ("b", 0.25, 0.0)):
            self.write(self.a, [0, 1, 2], [0] * 3, ["1 2"] * 3, scene=scene, direction=angle_a)
            self.write(self.b, [0, 1, 2], [0] * 3, ["1 2"] * 3, scene=scene, direction=angle_b)
        self.write(self.a, [0, 1, 2], [0] * 3, ["↑"] * 3, scene="extra")
        report = compare(self.a, self.b, bootstrap_replicates=1000, seed=16)
        self.assertEqual(report["only_a_routes"], [["extra", "route"]])
        expert = report["strata"]["all"]["default_mean_expert_error_m"]
        self.assertEqual(expert["matched_scenes"], 2)
        self.assertEqual(expert["matched_samples"], 6)
        self.assertAlmostEqual(expert["b_minus_a"], 0.0)
        self.assertLess(expert["ci95"][0], 0.0)
        self.assertAlmostEqual(expert["ci95"][0], -expert["ci95"][1])

    def test_metric_pairing_recovers_valid_continuity_proposals(self):
        self.write(self.a, [0, 1, 2], [0] * 3, ["1 2"] * 3)
        self.write(self.b, [0, 1, 2], [0] * 3, ["1 2"] * 3, corrupt_frame=1)
        overall = compare(self.a, self.b)["strata"]["all"]
        self.assertEqual(overall["common_adjacent_pairs"], 2)
        self.assertEqual(overall["default_mean_expert_error_m"]["matched_samples"], 2)
        self.assertEqual(overall["default_mean_prefix_error_m"]["matched_samples"], 0)
        self.assertEqual(overall["continuity_only_prefix_error_m"]["matched_samples"], 2)

    def test_rejects_mismatched_expert_recordings(self):
        self.write(self.a, [0, 1], [0, 0], ["1 2", "1 2"])
        self.expert[-1, 1] = 0.2
        self.write(self.b, [0, 1], [0, 0], ["1 2", "1 2"])
        with self.assertRaisesRegex(ValueError, "different expert observation trajectories"):
            compare(self.a, self.b)

    def test_classifies_raw_reply_syntax(self):
        self.assertEqual(_reply_type(" STOP！\n"), "stop")
        self.assertEqual(_reply_type(" 512\t930 "), "pixel")
        self.assertEqual(_reply_type("⬆"), "other")
        self.assertEqual(_reply_type("↑️ ←\n↓"), "arrow")
        self.assertEqual(_reply_type("maybe STOP"), "other")


if __name__ == "__main__":
    unittest.main()
