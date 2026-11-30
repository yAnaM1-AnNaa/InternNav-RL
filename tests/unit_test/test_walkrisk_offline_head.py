import importlib.util
import unittest


HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch

    from internnav.model.walkrisk_offline import VARIANTS, WalkRiskOfflineHead, offline_loss


@unittest.skipUnless(HAS_TORCH, "PyTorch is required for offline head tensor tests")
class WalkRiskOfflineHeadTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.valid = torch.tensor([[[True, True, True], [True, True, False]]])
        self.features = torch.randn(1, 2, 3, 8)
        self.features[~self.valid] = float("nan")
        self.batch = {
            "valid": self.valid,
            "risk_grade": torch.tensor([[[1, 0, 0], [0, 0, 3]]]),
            "geom_grade": torch.tensor([[[3, 3, 0], [0, 0, 3]]]),
            "weak_grade": torch.tensor([[[3, 1, 2], [0, 0, 3]]]),
            "teacher_risk": torch.tensor([[[0.9, 0.0, 0.0], [0.5, float("nan"), 1.0]]]),
            "depth_target": torch.full(self.valid.shape, float("nan")),
        }

    def test_equal_capacity_score_consistency_and_frozen_features(self):
        params = []
        features = self.features.requires_grad_()
        for variant in VARIANTS:
            model = WalkRiskOfflineHead(variant, feature_dim=8)
            params.append(sum(param.numel() for param in model.parameters()))
            output = model(features, self.valid)
            probs = output["probs"]
            self.assertTrue((probs >= 0).all().item())
            torch.testing.assert_close(probs.sum(-1), self.valid.float())
            torch.testing.assert_close(output["risk"], 0.5 * probs[..., 1] + probs[..., 2])
            if variant == "baseline":
                self.assertIsNone(output["depth"])
            else:
                self.assertTrue((output["depth"][self.valid] > 0.0).all().item())
            loss, _ = offline_loss(output, self.batch, variant)
            loss.backward()
            self.assertIsNone(features.grad)
            self.assertTrue(all(torch.isfinite(p.grad).all().item() for p in model.parameters()))
        self.assertEqual(len(set(params)), 1)

    def test_conflicting_sources_only_use_the_highest_priority(self):
        for variant in VARIANTS:
            output = WalkRiskOfflineHead(variant, feature_dim=8)(self.features, self.valid)
            loss, log = offline_loss(output, self.batch, variant)
            self.assertEqual(log["verified_patches"].item(), 1)
            self.assertEqual(log["geometry_patches"].item(), int(variant == "geometry"))
            self.assertEqual(log["weak_patches"].item(), 1 if variant == "geometry" else 2)
            self.assertEqual(log["teacher_patches"].item(), 1)
            self.assertEqual(log["depth_patches"].item(), 0)
            changed_teacher = self.batch["teacher_risk"].clone()
            changed_teacher[:, 0] = 1.0 - changed_teacher[:, 0]
            changed_loss, _ = offline_loss(output, {**self.batch, "teacher_risk": changed_teacher}, variant)
            torch.testing.assert_close(loss, changed_loss)
            if variant == "geometry":
                output["ordinal_logits"].retain_grad()
                loss.backward()
                # The first two patches have trusted low and geometry high respectively.
                self.assertTrue((output["ordinal_logits"].grad[0, 0, 0] > 0).all().item())
                self.assertTrue((output["ordinal_logits"].grad[0, 0, 1] < 0).all().item())

    def test_measured_depth_overrides_teacher_and_missing_measurement_falls_back(self):
        output = WalkRiskOfflineHead("depth", feature_dim=8)(self.features, self.valid)
        oracle = torch.full(self.valid.shape, 2.0)
        measured = torch.tensor([[[3.0, float("nan"), 0.0], [30.0, 0.0, 4.0]]])
        mixed_batch = {**self.batch, "depth_target": oracle, "depth_gt": measured}
        _, mixed_log = offline_loss(output, mixed_batch, "depth")
        expected = oracle.clone()
        expected[0, 0, 0] = 3.0
        _, expected_log = offline_loss(output, {**self.batch, "depth_target": expected}, "depth")
        self.assertEqual(mixed_log["depth_patches"].item(), 5)
        torch.testing.assert_close(mixed_log["depth_loss"], expected_log["depth_loss"])

    def test_void_and_unknown_batch_has_finite_zero_gradient(self):
        batch = {**self.batch, "valid": torch.zeros_like(self.valid)}
        model = WalkRiskOfflineHead("geometry", feature_dim=8)
        output = model(self.features, batch["valid"])
        loss, _ = offline_loss(output, batch, "geometry")
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        self.assertTrue(all((p.grad == 0).all().item() for p in model.parameters()))
