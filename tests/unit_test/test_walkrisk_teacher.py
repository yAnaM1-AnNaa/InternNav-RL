import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


HAS_INPUT_DEPS = all(importlib.util.find_spec(module) for module in ("numpy", "cv2", "PIL"))
if HAS_INPUT_DEPS:
    import numpy as np
    from PIL import Image

    from scripts.train.walkrisk.teacher import fit_cutoffs, input_grid, raw_file


@unittest.skipUnless(HAS_INPUT_DEPS, "Teacher raster tests need NumPy, OpenCV and Pillow")
class WalkRiskTeacherTest(unittest.TestCase):
    def test_patch_grid_excludes_padding_void_and_held_out_safe_labels(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            rgb = np.full((140, 280, 3), 220, dtype=np.uint8)
            Image.fromarray(rgb).save(root / "rgb.png")
            labels = np.ones((140, 280), dtype=np.uint8)
            labels[:, 140:] = 0
            np.save(root / "risk.npy", labels)
            row = {"id": "frame", "rgb": root / "rgb.png", "risk_grade": root / "risk.npy", "split": "train"}
            canvas, valid, safe = input_grid(row)
            self.assertEqual(canvas.shape, (700, 700, 3))
            self.assertTrue(valid[25].all())
            self.assertFalse(valid[:10].any())
            self.assertTrue(safe[25, :25].all())
            self.assertFalse(safe[:, 25:].any())
            self.assertFalse(safe[:10].any())
            _, _, held_out = input_grid({**row, "split": "val"})
            self.assertFalse(held_out.any())

    def test_q95_uses_exactly_reviewed_training_patches_per_domain(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "raw").mkdir()
            rows = [
                {"id": "a", "split": "train", "domain": "indoor", "risk_grade": "a"},
                {"id": "b", "split": "train", "domain": "outdoor", "risk_grade": "b"},
                {"id": "c", "split": "test", "domain": "indoor", "risk_grade": "c"},
                {"id": "d", "split": "train", "domain": "indoor", "weak_grade": "d"},
            ]
            for i, values in enumerate(([1, 3, 100], [2, 4, 500], [1000] * 3, [3000] * 3)):
                np.savez(raw_file(root, i), mse=np.array(values, np.float32), reviewed_safe=np.array([True, True, False]))
            result = fit_cutoffs(root, rows, "domain")
            self.assertAlmostEqual(result["indoor"]["safe_q95"], 2.9, places=5)
            self.assertAlmostEqual(result["outdoor"]["safe_q95"], 3.9, places=5)
            self.assertEqual(result["indoor"]["training_safe_patches"], 2)
            self.assertEqual(fit_cutoffs(root, rows, "global")["all"]["training_safe_patches"], 4)
            with self.assertRaisesRegex(ValueError, "no fully reviewed"):
                fit_cutoffs(root, rows + [{"id": "e", "domain": "unseen", "split": "test"}], "domain")
