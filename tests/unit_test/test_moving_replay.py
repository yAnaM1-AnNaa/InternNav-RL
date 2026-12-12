"""CPU regressions for paired replay on expert observation trajectories."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from internnav.model.utils.trajectory_selection import TrajectorySelector, _rotation
from scripts.eval.moving_replay import (
    METHODS,
    ObservationScore,
    _aggregate,
    _plans,
    _read_recording,
    _record_scores,
    _score_summary,
    replay,
)


def _straight_expert(frame_count=20):
    expert = np.zeros((frame_count, 3))
    expert[:, 0] = np.arange(frame_count) * 0.1
    return expert


def _deltas(poses, *, stride=0.05, world_yaw=0.0):
    deltas = np.zeros((len(poses), 32, 32, 3), dtype=np.float32)
    heading = world_yaw - poses[:, 2]
    deltas[..., 0] = (4 * stride * np.cos(heading))[:, None, None]
    deltas[..., 1] = (4 * stride * np.sin(heading))[:, None, None]
    return deltas


class TestMovingReplay(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def recording(self, expert, indices, *, scene="scene", route="route", deltas=None, **metadata):
        indices = np.asarray(indices)
        poses = expert[indices]
        if deltas is None:
            deltas = _deltas(poses)
        path = self.directory / f"{scene}-{route}.npz"
        np.savez(path, scene_id=scene, route_id=route, deltas=deltas,
                 poses=poses, indices=indices, expert_poses=expert, **metadata)
        return path

    def test_sparse_indices_pauses_and_wrapped_turns(self):
        expert = _straight_expert(16)
        expert[:, 0] -= np.r_[0, 0, 0, 0.1, np.repeat(0.2, 12)]
        expert[:3, 2] = np.pi - 0.05
        expert[3, 2] = -np.pi + 0.05
        expert[4:, 2] = -np.pi + 0.8
        path = self.recording(expert, [0, 2, 3, 4, 6, 14])
        result = replay([path])
        self.assertEqual(result["proposals_per_frame"], 32)
        self.assertEqual(result["steps_per_proposal"], 32)
        self.assertEqual(result["strata"]["all"]["adjacent_pairs"], 5)
        self.assertEqual(result["strata"]["all"]["joint_prefix_pairs"], 5)
        self.assertEqual(result["strata"]["all"]["joint_expert_frames"], 5)
        self.assertEqual(result["strata"]["turn"]["frames"], 1)
        self.assertEqual(result["strata"]["stationary"]["frames"], 1)
        self.assertEqual(result["strata"]["straight"]["frames"], 3)
        for summary in result["strata"]["all"]["variants"].values():
            self.assertAlmostEqual(summary["prefix_error_m"], 0.0, places=6)
            self.assertAlmostEqual(summary["expert_error_m"], 0.0, places=6)
        difference = result["strata"]["all"]["paired_comparisons"]["prefix_error_m"]["differences"]
        self.assertIsNone(difference["continuity_only_minus_default_mean"]["ci95"])
        json.dumps(result, allow_nan=False)

    def test_expert_error_uses_equal_arc_length_through_a_corner(self):
        expert = np.array([[0, 0, 0], [0.1, 0, 0], [0.175, 0, 0], [0.175, 0, np.pi / 2],
                           [0.175, 0.13, np.pi / 2], [0.175, 0.55, np.pi / 2]])
        deltas = np.zeros((1, 32, 32, 3), dtype=np.float32)
        deltas[:, :, 0, 0] = 0.7
        deltas[:, :, 1:, 1] = 0.2
        route = self.recording(expert, [0], deltas=deltas)
        measured = replay([route])["strata"]["all"]
        self.assertEqual(measured["joint_expert_frames"], 1)
        self.assertEqual(measured["joint_prefix_pairs"], 0)
        for summary in measured["variants"].values():
            self.assertAlmostEqual(summary["expert_error_m"], 0.0, places=6)

    def test_rejections_do_not_bridge_pairs_and_errors_use_common_support(self):
        expert = _straight_expert()
        deltas = _deltas(expert[:5])
        deltas[2, 0, 0, 0] = np.nan
        path = self.recording(expert, [0, 1, 2, 3, 4], deltas=deltas)
        measured = replay([path])["strata"]["all"]
        self.assertEqual(measured["frames"], 5)
        self.assertEqual(measured["adjacent_pairs"], 4)
        self.assertEqual(measured["expert_horizon_frames"], 5)
        self.assertEqual(measured["joint_prefix_pairs"], 2)
        self.assertEqual(measured["joint_expert_frames"], 4)
        for method, summary in measured["variants"].items():
            rejects = method in ("default_mean", "temporal_mean")
            self.assertEqual(summary["rejected_frames"], int(rejects))
            self.assertEqual(summary["rejection_rate"], int(rejects) / 5)
            self.assertEqual(summary["available_prefix_pairs"], 2 if rejects else 4)
            self.assertEqual(summary["available_expert_frames"], 4 if rejects else 5)
            self.assertEqual(summary["prefix_pair_count"], 2)
            self.assertEqual(summary["expert_frame_count"], 4)

    def test_temporal_mean_has_same_blend_as_identical_candidate_selection(self):
        poses = np.array([[0.0, 0, 0], [0.2, 0, np.pi / 6], [0.4, 0, 0]])
        deltas = _deltas(poses, world_yaw=np.array([0.0, np.pi / 4, -np.pi / 4]))
        configured = TrajectorySelector.from_settings({"continuity": {"blend": 0.7}}, "cpu")
        first, second, _ = list(_plans(deltas, poses, configured))
        for path, reason in first.values():
            self.assertIsNone(reason)
            np.testing.assert_allclose(path, first["default_mean"][0], atol=1e-10)
        temporal = second["temporal_mean"][0]
        np.testing.assert_allclose(temporal, second["continuity_only"][0], atol=1e-10)
        np.testing.assert_allclose(temporal[-1], second["default_mean"][0][-1], atol=1e-10)
        self.assertLess((temporal[3] @ _rotation(poses[1, 2]).T)[1],
                        (second["default_mean"][0][3] @ _rotation(poses[1, 2]).T)[1])
        for actual, expected in zip(_plans(deltas[:2], poses[:2], configured), (first, second)):
            for method in METHODS:
                np.testing.assert_array_equal(actual[method][0], expected[method][0])

    def test_aggregation_weights_routes_then_scenes_and_bootstraps_paired_differences(self):
        def route(scene, count, mean, medoid):
            values = dict.fromkeys(METHODS, mean)
            values["medoid"] = medoid
            row = ObservationScore("straight", True, True, values, values, dict.fromkeys(METHODS))
            return {"scene_id": scene, "strata": {"all": _score_summary([row] * count)}}

        routes = [route("a", 50, 1, 3), route("a", 1, 3, 5), route("b", 1, 9, 7)]
        aggregate = _aggregate(routes, "all", np.random.default_rng(18), 1000)
        self.assertEqual(aggregate["joint_prefix_pairs"], 52)
        self.assertEqual(aggregate["variants"]["default_mean"]["prefix_error_m"], 5.5)
        self.assertEqual(aggregate["variants"]["medoid"]["prefix_error_m"], 5.5)
        comparisons = aggregate["paired_comparisons"]["prefix_error_m"]
        self.assertEqual(comparisons["routes"], 3)
        self.assertEqual(comparisons["scenes"], 2)
        self.assertEqual(comparisons["differences"]["medoid_minus_default_mean"],
                         {"difference": 0.0, "ci95": [-2.0, 2.0]})

    def test_routes_have_independent_history_and_unique_ids_within_scene(self):
        expert = _straight_expert()
        first = self.recording(expert, [0], scene="a")
        second = self.recording(expert, [0], scene="b")
        result = replay([first, second], seed=3)
        self.assertEqual(result, replay([second, first], seed=3))
        self.assertEqual(result["strata"]["all"]["adjacent_pairs"], 0)
        self.assertEqual(result["strata"]["all"]["joint_expert_frames"], 2)
        with self.assertRaisesRegex(ValueError, "Duplicate scene/route pair"):
            replay([first, first])

    def test_rejects_disordered_indices(self):
        path = self.recording(_straight_expert(), [0, 3, 2])
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            replay([path])

    def test_sensor_gaps_reset_history_but_replanning_does_not(self):
        expert = _straight_expert()
        indices = [0, 1, 3, 4, 5]
        deltas = _deltas(expert[indices], world_yaw=np.array([0, 0, np.pi / 4, -np.pi / 4, 0]))
        path = self.recording(expert, indices, deltas=deltas, sensor_stride=1, plan_stride=6,
                              plan_sources=[0, 0, 2, 4, 4])
        report = replay([path])["strata"]
        self.assertEqual(report["all"]["adjacent_pairs"], 3)
        self.assertEqual(report["all"]["joint_prefix_pairs"], 3)
        self.assertEqual(report["initial"]["frames"], 2)
        self.assertEqual(report["replan"]["adjacent_pairs"], 1)
        self.assertEqual(report["within_plan"]["adjacent_pairs"], 2)

        stations = np.linspace(0.05, 0.5, 10)
        configured = TrajectorySelector.from_settings({"continuity": {}}, "cpu")
        scores = list(_record_scores(_read_recording(path), configured, stations, stations, np.pi / 6))
        after_gap = scores[2]
        self.assertIsNone(after_gap.previous_index)
        for method in ("continuity_only", "temporal_mean"):
            self.assertIsNone(after_gap.prefix_errors[method])
            self.assertEqual(after_gap.expert_errors[method], after_gap.expert_errors["default_mean"])
            self.assertNotAlmostEqual(scores[3].expert_errors[method], scores[3].expert_errors["default_mean"])

    def test_rejects_future_plan_source_indices(self):
        path = self.recording(_straight_expert(), [0, 1], sensor_stride=1, plan_sources=[0, 2])
        with self.assertRaisesRegex(ValueError, "plan_sources"):
            replay([path])


if __name__ == "__main__":
    unittest.main()
