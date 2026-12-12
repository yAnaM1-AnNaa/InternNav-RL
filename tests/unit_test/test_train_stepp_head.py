"""Reproduce a scene-disjoint STEPP head fit and load its inference checkpoint."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from internnav.model.utils.trajectory_selection import TrajectorySelector
from scripts.train.train_stepp_head import train


class TestSTEPPHeadTraining(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)

    def write_fixture(self, *, include_labels):
        rows, cols = np.indices((16, 16))
        obstacle = (rows + cols) % 2
        labels = np.broadcast_to(obstacle, (6, 16, 16)).copy().astype(np.int8)
        self.tokens = np.zeros((6, 16, 16, 384), dtype=np.float32)
        self.tokens[..., 0] = 4 * labels - 2
        costs = (0.1 + 0.8 * labels).astype(np.float32)
        valid = np.ones(costs.shape, dtype=bool)
        valid[:, 0, 0] = False
        costs[:, 0, 0] = np.nan
        labels[:, 0, 0] = -1
        path = self.root / "paired.npz"
        np.savez(
            path, tokens=self.tokens, costs=costs, valid=valid, scenes=np.array(["train", "val", "test"] * 2),
            **({"labels": labels} if include_labels else {}),
        )
        return path

    def test_scene_heldout_training_reloads_into_selector(self):
        path = self.write_fixture(include_labels=True)
        output = self.root / "run"
        report = train(
            [path], output, ["val"], test_scenes=["test"], epochs=25, learning_rate=0.02, hidden_dim=8,
        )
        self.assertEqual(report["train_scenes"], ["train"])
        self.assertEqual(report["validation_scenes"], ["val"])
        self.assertEqual(report["test_scenes"], ["test"])
        self.assertEqual(report["train_teacher_patches"], 510)
        self.assertEqual(report["metrics"]["test"]["frames"], 2)
        self.assertEqual(report["threshold_source"], "validation_geometry_labels")
        self.assertLess(
            report["metrics"]["test"]["teacher_mae"], report["metrics"]["test"]["train_mean_teacher_mae"],
        )
        self.assertEqual(report["metrics"]["test"]["false_pass_count"], 0)

        config = output / "trajectory.json"
        config.write_text(json.dumps({"risk": {
            "head": "head.pt",
            "ground_to_patch": [[0, -4, 8], [4, 0, 2], [0, 0, 1]],
            "radius_m": 0.15,
            "horizon_m": 0.75,
            "max_unknown_fraction": 0.2,
        }}), encoding="utf-8")
        selector = TrajectorySelector.from_file(config, "cpu")
        score = selector.predict_grid(torch.as_tensor(self.tokens[0].reshape(256, 384)))
        self.assertEqual(score.shape, (16, 16))
        self.assertLess(score[0, 2], selector.risk.threshold)
        self.assertGreaterEqual(score[0, 1], selector.risk.threshold)
        self.assertEqual(json.loads((output / "metrics.json").read_text())["threshold"], selector.risk.threshold)

    def test_proxy_calibration_requires_explicit_threshold_and_disjoint_scenes(self):
        path = self.write_fixture(include_labels=False)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            train([path], self.root / "bad", ["val"], test_scenes=["val"], epochs=1)
        with self.assertRaisesRegex(ValueError, "geometry lacks both classes"):
            train([path], self.root / "bad", ["val"], epochs=1)
        report = train([path], self.root / "proxy", ["val"], teacher_threshold=0.5, epochs=1, hidden_dim=4)
        self.assertEqual(report["threshold_source"], "validation_teacher_cost_proxy")
        self.assertEqual(report["teacher_threshold"], 0.5)


if __name__ == "__main__":
    unittest.main()
