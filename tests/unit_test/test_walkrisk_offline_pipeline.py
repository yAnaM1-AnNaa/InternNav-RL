"""Checks for split isolation, calibration and the portable cached-feature workflow."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.train.walkrisk.data import read_frame, read_index
from scripts.train.walkrisk.metrics import calibrate_threshold, depth_report, depth_totals, risk_report


class OfflinePipelineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.index = self.root / "index.jsonl"
        grade = np.array([[1, 0], [2, 3]], dtype=np.uint8)
        gt = np.array([[0.8, 1.0], [1.0, 2.0]], dtype=np.float32)
        rng = np.random.default_rng(42)
        self.rows = []
        for i, split in enumerate(("train", "train", "val", "test")):
            row = {"id": str(i), "split": split, "group": f"{split}_site", "path": f"{i}.npz"}
            np.savez(self.root / row["path"], features=rng.normal(size=(2, 2, 8)).astype(np.float16),
                     valid=np.ones_like(grade, dtype=bool), risk_grade=grade, geom_grade=3 * (grade == 0),
                     depth_target=gt + 0.05, depth_gt=gt, teacher_risk=0.2 * grade)
            self.rows.append(row)
        self.write_rows()

    def write_rows(self):
        self.index.write_text("\n".join(map(json.dumps, self.rows)), encoding="utf-8")

    def test_duplicate_input_and_leaking_site(self):
        train = read_index(self.index)[0]
        self.assertEqual(read_frame(train)["features"].shape, (2, 2, 8))
        self.rows[-1]["path"] = self.rows[0]["path"]
        self.write_rows()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            read_index(self.index)
        self.rows[-1]["path"] = "3.npz"
        self.rows[-1]["group"] = "train_site"
        self.write_rows()
        with self.assertRaisesRegex(ValueError, "multiple splits"):
            read_index(self.index)

    def test_threshold_tie_and_missing_reference(self):
        threshold = calibrate_threshold(np.array([0.2, 0.5, 0.5], dtype=np.float32), 1 / 3)
        grade = np.array([1, 1, 3])
        probs = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
        result = risk_report(grade, probs, np.array([0, 0.5, 1], np.float32), threshold)
        self.assertEqual(result["validation_operating_point"]["low_fpr"], 0)
        self.assertEqual(result["validation_operating_point"]["high_recall"], 1)
        gt = np.array([[1, np.nan], [2, 2]])
        stats = depth_report(depth_totals(gt, np.ones_like(gt, bool), None, 3.5, 0.12))
        self.assertIsNone(stats["near"]["mae_m"])
        self.assertEqual(stats["near"]["gt_patches"], 3)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch required for train/resume/evaluate")
    def test_train_resume_evaluate(self):
        out = self.root / "results"
        cli = ["--device", "cpu", "--index", str(self.index), "--output", str(out)]
        train = [sys.executable, "-m", "scripts.train.walkrisk.train", *cli, "--batch-size", "2"]
        subprocess.run([*train, "--epochs", "1"], check=True)
        # Simulate interruption after the durable epoch commit but before publishing derived files.
        (out / "depth/best.pt").unlink()
        (out / "depth/history.json").unlink()
        subprocess.run([*train, "--resume", "--epochs", "2"], check=True)
        subprocess.run([sys.executable, "-m", "scripts.train.walkrisk.evaluate", *cli], check=True)
        report = json.loads((out / "evaluation.json").read_text())
        self.assertEqual(set(report["variants"]), {"baseline", "depth", "geometry"})
        for variant, result in report["variants"].items():
            self.assertEqual(len(json.loads((out / variant / "history.json").read_text())), 2)
            self.assertEqual(result["test"]["risk"]["trusted_patches"], 3)
            self.assertEqual(result["calibration"]["trusted_low_patches"], 1)
        self.assertIsNone(report["variants"]["baseline"]["test"]["depth_proxy_vs_gt"]["all"]["mae_m"])


if __name__ == "__main__":
    unittest.main()
