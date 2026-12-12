"""Regression tests for the episode-local NextDiT selector."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from internnav.model.utils.trajectory_selection import TrajectorySelector


PROJECTION = [[0, -4, 8], [4, 0, 2], [0, 0, 1]]


def _fixture_head(path):
    head = nn.Sequential(nn.Linear(384, 1), nn.GELU(), nn.Linear(1, 1), nn.Sigmoid())
    with torch.no_grad():
        for parameter in head.parameters():
            parameter.zero_()
        head[0].weight[0, 0] = 1
        head[2].weight[0, 0] = 8
        head[2].bias[0] = -4
    torch.save(
        dict(model="PatchHead", hidden_dim=1, token_dim=384, grid=(16, 16), threshold=0.5,
             state_dict=head.state_dict()),
        path,
    )


def _risk_settings(path, **overrides):
    return {
        "head": str(path),
        "radius_m": 0.02,
        "ground_to_patch": PROJECTION,
        "horizon_m": 1.0,
        "max_unknown_fraction": 0.20,
        **overrides,
    }


def _straight(y_per_step=0):
    distance = np.arange(9) * 0.1
    return np.column_stack((distance, y_per_step * distance))


def _deltas(paths):
    xy = 4.0 * np.diff(paths, axis=1)
    return torch.from_numpy(np.pad(xy, ((0, 0), (0, 0), (0, 1)))).float()


class TestTrajectorySelection(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.checkpoint = Path(self.directory.name) / "head_b.pt"
        _fixture_head(self.checkpoint)

    def risk_selector(self, **config):
        return TrajectorySelector.from_settings({"risk": _risk_settings(self.checkpoint, **config)}, "cpu")

    def test_adaptive_mean_is_reprojected_and_encoded_as_deltas(self):
        selector = TrajectorySelector.from_settings({'adaptive_prefix': {}}, 'cpu')
        paths = np.stack((_straight(.2), _straight(-.2)))
        first = selector.select(_deltas(paths), None, np.zeros(3))
        torch.testing.assert_close(first, _deltas(_straight()[None]))
        self.assertIsNone(selector.stats['selected'])
        second = selector.select(_deltas(_straight(.1)[None]), None, np.array([.1, 0., 0.]))
        self.assertTrue(selector.stats['blended'])
        self.assertTrue(0 < float(second[0, 0, 1]) < .04)
        self.assertTrue(np.isfinite(second.numpy()).all())
        self.assertIsNone(selector.choose(paths, None))
        self.assertIsNone(selector.previous_pose)
        self.assertIsNone(selector.previous)
        with self.assertRaises(ValueError):
            TrajectorySelector.from_settings({'adaptive_prefix': {}, 'continuity': {}}, 'cpu')

    def test_adaptive_mean_crossing_an_obstacle_reverts_to_admissible_path(self):
        selector = TrajectorySelector.from_settings({
            'adaptive_prefix': {}, 'risk': _risk_settings(
                self.checkpoint, ground_to_patch=[[0, -9, 8], [10, 0, 2], [0, 0, 1]])
        }, 'cpu')
        paths = np.stack((_straight(.6), _straight(-.6)))
        grid = np.zeros((16, 16))
        grid[7, 8] = 1.
        chosen = selector.choose(paths, pose=(0., 0., 0.), grid=grid)
        self.assertTrue(selector.stats['adaptive_fallback'])
        np.testing.assert_allclose(chosen, paths[selector.stats['selected']])
        self.assertTrue(selector.check_execution_path(chosen))
        self.assertFalse(selector.check_execution_path(paths.mean(axis=0)))
        self.assertIsNone(selector.previous_pose)

    def test_head_checkpoint_scores_current_patch_tensor(self):
        selector = self.risk_selector()
        xys = np.stack((_straight(0.5), _straight(-0.5)))
        tokens = torch.zeros(16, 16, 384, dtype=torch.bfloat16)
        tokens[:, :7, 0] = 2
        result = selector.select(_deltas(xys), tokens.reshape(256, 384), None)
        torch.testing.assert_close(result, _deltas(xys)[1:])
        self.assertEqual(selector.stats["selected"], 1)
        self.assertEqual(selector.stats["high_risk"], 1)
        self.assertLess(selector.stats["peak_risk"], 0.5)
        self.assertIsNone(selector.previous)

    def test_static_memory_rechecks_current_grid_and_retains_exterior_support(self):
        # This camera cannot see closer than 0.5m in front of the robot.
        selector = self.risk_selector(ground_to_patch=[[0, -4, 8], [4, 0, -2], [0, 0, 1]],
                                      static_history_s=2.0, max_unknown_fraction=.1)
        grid = np.zeros((16, 16))
        paths = _straight()[None]
        with patch('internnav.model.utils.trajectory_selection.time.monotonic', return_value=1.0):
            self.assertIsNone(selector.choose(paths, [0., 0., 0.], grid))
        with patch('internnav.model.utils.trajectory_selection.time.monotonic', return_value=2.0):
            self.assertIsNotNone(selector.choose(paths, [.8, 0., 0.], grid))
            danger = grid.copy()
            danger[0, 8] = .95
            self.assertIsNone(selector.choose(paths, [.8, 0., 0.], danger))
            self.assertEqual(selector.stats['high_risk'], 1)
            self.assertIsNone(selector.choose(paths, None, grid))
            self.assertFalse(selector.static_memory.frames)

    def test_rejects_uncovered_and_high_risk_candidates(self):
        selector = self.risk_selector()
        paths = _straight()[None]
        self.assertIsNone(selector.choose(paths, grid=np.full((16, 16), 0.5)))
        self.assertEqual(selector.stats["reason"], "no_risk_admissible_candidate")
        self.assertEqual(selector.stats["high_risk"], 1)
        selector = self.risk_selector(ground_to_patch=[[0, 1, 20], [4, 0, 2], [0, 0, 1]])
        self.assertIsNone(selector.choose(paths, grid=np.zeros((16, 16))))
        self.assertEqual(selector.stats["insufficient_coverage"], 1)

    def test_risk_passes_over_an_intermediate_hazard_and_rechecks_executed_segment(self):
        selector = self.risk_selector(ground_to_patch=[[0, -8, 8], [10, 0, 2], [0, 0, 1]])
        grid = np.zeros((16, 16))
        grid[4, 8] = 1.0
        straight_step = np.array([[0, 0], [0.4, 0.01]])
        self.assertIsNone(selector.choose(straight_step[None], grid=grid))
        diagonal = np.array([[0, 0], [0.4, 0.20]])
        np.testing.assert_allclose(selector.choose(diagonal[None], grid=grid), diagonal)
        self.assertFalse(selector.check_execution_path(straight_step))
        self.assertTrue(selector.stats["blocked"])
        self.assertEqual(selector.stats["reason"], "execution_path_rejected")

    def test_projected_history_compensates_translation_and_yaw(self):
        config = {"continuity": {"blend": 0}}
        selector = TrajectorySelector.from_settings(config, "cpu")
        world = _straight()
        selector.choose(world[None], pose=(0.0, 0.0, 0.0))
        yaw = 0.40
        intended = np.column_stack((np.cos(yaw) * world[:7, 0], -np.sin(yaw) * world[:7, 0]))
        comparison = world[:7]
        proposals = np.stack((comparison, intended))
        selected = selector.choose(proposals, pose=(0.2, 0.0, yaw))
        np.testing.assert_allclose(selected, intended)
        self.assertAlmostEqual(selector.stats["prefix_error_m"], 0.0)
        selector.reset()
        selector.choose(proposals, pose=(0.2, 0.0, yaw))
        self.assertIsNone(selector.stats["prefix_error_m"])
        self.assertIsNone(selector.choose(proposals, pose=None))
        self.assertEqual(selector.stats["reason"], "missing_or_invalid_pose")
        self.assertIsNone(selector.previous)

    def test_blended_output_tangent_matches_selected_xy_and_anchor(self):
        selector = TrajectorySelector.from_settings({"continuity": {}}, "cpu")
        selector.select(_deltas(_straight()[None]), None, (0, 0, 0))
        deltas = _deltas(_straight(0.5)[None])
        new = selector.select(deltas.to(torch.bfloat16), None, (0, 0, 0))[0].numpy()
        self.assertTrue(selector.stats["blended"])
        yaw = np.arctan2(new[:, 1], new[:, 0])
        np.testing.assert_allclose(new[:, 2].cumsum(), yaw, atol=1e-6)
        self.assertLess(new[0, 1], deltas[0, 0, 1].item())
        np.testing.assert_allclose(selector.previous[0], [0, 0])

    def test_combined_selector_does_not_blend_through_new_hazard(self):
        config = {"risk": _risk_settings(self.checkpoint), "continuity": {"blend": 1.0}}
        previous = _straight(0.8)
        straight = _straight(0)
        grid = np.zeros((16, 16))
        # Continuity attracts the proposal across the column boundary near the origin.
        grid[2, 7] = 1.0
        selector = TrajectorySelector.from_settings(
            {**config, "risk": _risk_settings(self.checkpoint,
                                             ground_to_patch=[[0, -8, 8.2], [4, 0, 2], [0, 0, 1]])},
            "cpu",
        )
        selector.choose(previous[None], (0, 0, 0), np.zeros((16, 16)))
        chosen = selector.choose(straight[None], (0, 0, 0), grid)
        np.testing.assert_allclose(chosen, straight)
        self.assertFalse(selector.stats["blended"])
        self.assertFalse(selector.stats["blocked"])

    def test_invalid_proposal_does_not_poison_other_samples(self):
        selector = TrajectorySelector.from_settings({"continuity": {}}, "cpu")
        proposals = _deltas(np.stack((_straight(), _straight(0.1))))
        proposals[0, 0, 2] = float("nan")
        torch.testing.assert_close(selector.select(proposals, None, (0, 0, 0)), proposals[1:])
        self.assertEqual(selector.stats["valid"], 1)

    def test_risk_output_cannot_extend_beyond_the_checked_horizon(self):
        selector = self.risk_selector(horizon_m=0.25)
        trajectory = _deltas(_straight()[None])
        chosen = selector.select(trajectory, torch.zeros((256, 384)), None)
        self.assertTrue(selector.stats["truncated"])
        self.assertEqual(chosen.shape, trajectory.shape)
        torch.testing.assert_close(chosen[0, :, 0] / 4, torch.tensor([0.1, 0.1, 0.05, 0, 0, 0, 0, 0]))

    def test_paired_replay_reports_neutral_and_risk_comparisons(self):
        from scripts.eval.replay_trajectory_selection import replay

        frame_count = 12
        selector = TrajectorySelector.from_settings({
            "risk": _risk_settings(self.checkpoint, horizon_m=1.15),
            "continuity": {"horizon_m": 1, "weight": 4, "blend": 0.5},
        }, "cpu")
        deltas = np.zeros((frame_count, 3, 16, 3), dtype=np.float32)
        deltas[..., 0] = 0.4
        signs = np.where(np.arange(frame_count) % 2, 1, -1)
        deltas[..., 1] = signs[:, None, None] * np.array([0.24, 0.27, -0.16])[None, :, None]
        tokens = np.zeros((frame_count, 16, 16, 384), dtype=np.float32)
        labels = np.zeros((frame_count, 16, 16), dtype=np.int8)
        tokens[-4:, :, :7, 0] = 2
        labels[-4:, :, :7] = 1
        poses = np.zeros((frame_count, 3), dtype=np.float32)
        poses[:, 0] = np.arange(frame_count) * 0.05
        recording = Path(self.directory.name) / "fixture.npz"
        np.savez(recording, deltas=deltas, tokens=tokens.reshape(frame_count, 256, 384), poses=poses, labels=labels)
        variants = replay([recording], selector)["variants"]
        self.assertEqual(variants["combined"]["joint_prefix_pair_count"], 11)
        self.assertLess(variants["continuity_only"]["joint_prefix_error_m"], variants["medoid"]["joint_prefix_error_m"])
        self.assertEqual(variants["risk_only"]["weak_label_obstacle_encounters"], 0)
        self.assertGreater(variants["medoid"]["weak_label_obstacle_encounters"], 0)

    @unittest.skipUnless(importlib.util.find_spec("diffusers") and importlib.util.find_spec("transformers"),
                         "NextDiT model dependencies are unavailable")
    def test_actual_nextdit_generation_uses_latest_frame_tokens_and_preserves_disabled_path(self):
        from internnav.model.basemodel.internvla_n1 import internvla_n1 as model_module

        class FakeRGB(nn.Module):
            def get_intermediate_layers(self, images):
                self.calls += 1
                tokens = images.new_zeros((2, 256, 384))
                tokens[0, :, 0] = 2
                tokens[1].reshape(16, 16, 384)[:, :7, 0] = 2
                return (tokens,)

        backbone = SimpleNamespace(
            cond_projector=nn.Identity(),
            rgb_model=FakeRGB(),
            memory_encoder=nn.Identity(),
            rgb_resampler=lambda feat: feat[:, :1, :384],
            action_encoder=nn.Identity(),
            pos_encoding=lambda indices: torch.zeros((*indices.shape, 3)),
            traj_dit=lambda x, **_: torch.zeros_like(x),
            action_decoder=nn.Identity(),
        )
        backbone.rgb_model.calls = 0
        model = SimpleNamespace(
            get_model=lambda: backbone,
            get_system1_type=lambda: "nextdit_async",
            _resnet_mean=torch.zeros(1, 1, 3, 1, 1),
            _resnet_std=torch.ones(1, 1, 3, 1, 1),
        )
        candidates = _deltas(np.stack((_straight(0.5), _straight(-0.5))))
        selector = self.risk_selector()
        generate = model_module.InternVLAN1ForCausalLM.generate_traj
        inputs = (model, torch.zeros((1, 2, 384)), torch.zeros((1, 2, 224, 224, 3)))
        kwargs = {"num_sample_trajs": 2, "num_inference_steps": 2}
        with patch.object(model_module, "randn_tensor", return_value=candidates):
            torch.testing.assert_close(generate(*inputs, **kwargs), candidates)
            result = generate(*inputs, **kwargs, trajectory_selector=selector)
        torch.testing.assert_close(result, candidates[1:])
        self.assertEqual(backbone.rgb_model.calls, 2)
        self.assertEqual(selector.stats["selected"], 1)


if __name__ == "__main__":
    unittest.main()
