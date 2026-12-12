import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
EXTENSION = 'internnav.env.utils.internutopia_extension'
EpisodeTrace = run_path(str(ROOT / 'internnav/utils/episode_trace.py'))['EpisodeTrace']


class BaseMetric:
    def __init__(self, config, task_config):
        pass

    @classmethod
    def register(cls, name):
        return lambda metric: metric


with patch.dict(
    sys.modules,
    {
        'internutopia.core.task.metric': SimpleNamespace(BaseMetric=BaseMetric),
        f'{EXTENSION}.configs.metrics.vln_pe_metrics': SimpleNamespace(VLNPEMetricCfg=object),
        f'{EXTENSION}.configs.tasks.vln_eval_task': SimpleNamespace(VLNEvalTaskCfg=object),
    },
):
    VLNPEMetrics = run_path(
        str(ROOT / 'internnav/env/utils/internutopia_extension/metrics/vln_pe_metrics.py'),
        run_name=f'{EXTENSION}.metrics.vln_pe_metrics',
    )['VLNPEMetrics']


class SimulatorMetricTests(unittest.TestCase):
    def metric(self, shortest=2, goal=(2, 0, 0)):
        config = SimpleNamespace(shortest_to_goal_distance=999, success_distance=0.3)
        path = SimpleNamespace(
            data={
                'reference_path': [(0, 0, 0), goal],
                'info': {'geodesic_distance': shortest},
                'episode_id': '1',
                'trajectory_id': '2',
            }
        )
        return VLNPEMetrics(config, path)

    def test_accumulates_live_and_final_steps_with_reused_pose_buffer(self):
        metric = self.metric()
        position = np.zeros(3)
        observation = {'globalgps': position, 'finish_action': False}
        for sample in [(0, 0, 0), (0, 1, 0), (2, 1, 0)]:
            position[:] = sample
            metric.update({'robot': observation})
        position[:] = (2, 0, 0)
        metric.update({'robot': dict(observation, finish_action=True, stopped=True)})
        result = metric.calc()[0]
        self.assertEqual(result['steps'], 4)
        self.assertEqual(result['TL'], 4)
        self.assertEqual(result['spl'], 0.5)
        self.assertEqual(result['success'], 1)
        self.assertTrue(result['stopped'])
        self.assertEqual(result, metric.calc()[0])

    def test_ordered_ndtw_distinguishes_backtracking_from_the_same_points(self):
        metric = self.metric()
        metric.path_data['reference_path'] = [(0, 0, 0), (1, 0, 0), (2, 0, 0)]
        metric.pred_traj_list = [metric.path_data['reference_path']]
        self.assertEqual(metric._calc_ndtw(), 1.0)
        metric.pred_traj_list = [[(0, 0, 0), (2, 0, 0), (1, 0, 0), (2, 0, 0)]]
        self.assertAlmostEqual(metric._calc_ndtw(), np.exp(-1 / (.3 * 3)))

    def test_stationary_goal_and_reset(self):
        metric = self.metric(shortest=0, goal=(0, 0, 0))
        metric.update({'robot': {'globalgps': [0, 0, 0], 'finish_action': True, 'stopped': True}})
        self.assertEqual(metric.calc()[0]['spl'], 1)
        metric.reset()
        metric.update({'robot': {'globalgps': [2, 0, 0], 'finish_action': True}})
        result = metric.calc()[0]
        self.assertEqual(result['steps'], 1)
        self.assertEqual(result['TL'], 0)
        self.assertEqual(result['success'], 0)
        self.assertEqual(result['osr'], 0)
        self.assertFalse(result['stopped'])


class EpisodeTraceTests(unittest.TestCase):
    def test_publication_success_requires_verified_stop_and_goal_completion(self):
        cases = [
            ('sim_baseline', None, {'success': 1, 'stopped': True, 'spl': 0.5}, True),
            ('sim_fall', None, {'success': 1, 'stopped': False, 'fail_reason': 'fall', 'spl': 0.5}, False),
            ('sim_done_far', 'declared_done', {'success': 0, 'stopped': True, 'spl': 0}, False),
            ('sim_done_near', 'declared_done', {'success': 1, 'stopped': True, 'spl': 0.5}, True),
            ('sim_blocked_near', 'blocked', {'success': 1, 'stopped': True, 'spl': 0.5}, False),
            ('http_done', 'declared_done', None, None),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'episodes.jsonl'
            with patch.dict(os.environ, {'INTERNVL_EPISODE_LOG': str(path)}):
                for key, status, external, _ in cases:
                    task = (
                        None
                        if status is None
                        else SimpleNamespace(
                            name=key, step_outcomes={}, report=lambda status=status: {'goal_status': status}
                        )
                    )
                    EpisodeTrace(key).finish(task, external)
            records = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(len(records), len(cases))
        for record, (key, _, external, success) in zip(records, cases):
            with self.subTest(key=key):
                self.assertIs(record['success'], success)
                if external is not None:
                    self.assertEqual(record['proximity_success'], external['success'])
                    self.assertEqual(record['spl'], external['spl'] if success else 0)


if __name__ == '__main__':
    unittest.main()
