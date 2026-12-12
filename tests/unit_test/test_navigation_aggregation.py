import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from runpy import run_path


ROOT = Path(__file__).resolve().parents[2]
CLI = ROOT / 'scripts/eval/aggregate_navigation.py'
aggregation = run_path(str(CLI))
episode_metrics = aggregation['episode_metrics']
aggregate = aggregation['aggregate']
trajectory_prefix_error = run_path(str(ROOT / 'internnav/utils/trajectory_metrics.py'))['trajectory_prefix_error']


class NavigationAggregationTests(unittest.TestCase):
    def test_plan_refresh_excludes_rejections_and_separates_resets(self):
        events = [
            dict(status='trajectory', s2_generation=0, s2_plan_id=1, s2_age_ms=300),
            dict(status='trajectory', s2_generation=0, s2_plan_id=1, s2_age_ms=400),
            dict(status='stale_plan', s2_generation=0, s2_plan_id=7, s2_age_ms=2000),
            dict(status='trajectory', s2_generation=1, s2_plan_id=1, s2_age_ms=100),
        ]
        record = dict(path_key='a', duration_s=2, system_events=events)
        metrics = episode_metrics(record)['metrics']
        self.assertEqual(metrics['used_s2_plan_hz'], 1)
        self.assertEqual(metrics['trajectory_output_hz'], 1.5)
        self.assertEqual(metrics['emitted_plan_age_ms_p95'], 390)
        self.assertEqual(metrics['stale_plan_rate'], 0.25)
        del events[0]['s2_plan_id']
        self.assertIsNone(episode_metrics(record)['metrics']['used_s2_plan_hz'])

    def test_declaration_and_stop_are_not_verified_success(self):
        online = episode_metrics(
            {'path_key': 'run1', 'goal_status': 'declared_done', 'step_outcomes': {'1': 'stop'}, 'spl': 1.0}
        )
        metrics = online['metrics']
        self.assertIsNone(metrics['success_rate'])
        self.assertIsNone(metrics['spl'])
        self.assertIsNone(metrics['subgoal_success_rate'])
        self.assertIsNone(metrics['collision_episode_rate'])
        self.assertEqual(metrics['subgoal_stop_rate'], 1)
        report = aggregate({'online': {'run1': online}}, resamples=20)['variants']['online']
        self.assertEqual(report['declared_done_verification'], {'unverified': 1})
        self.assertEqual(report['metrics']['success_rate']['n'], 0)

    def test_observed_navigation_collision_and_subgoals(self):
        row = episode_metrics(
            {
                'path_key': 'run1',
                'info': {'success': 1, 'TL': 5, 'shortest_path_length': 4, 'NE': 0.5, 'osr': 1},
                'collision_count': 2,
                'collision_steps': 3,
                'observed_steps': 10,
                'step_outcomes': {'1': 'stop', '2': 'step_timeout'},
                'subgoals': [{'success': False}, {'success': True}, {}],
            }
        )
        metrics = row['metrics']
        self.assertEqual(metrics['spl'], 0.8)
        self.assertEqual(metrics['navigation_error_m'], 0.5)
        self.assertEqual(metrics['collision_episode_rate'], 1)
        self.assertEqual(metrics['collision_step_rate'], 0.3)
        self.assertEqual(metrics['subgoal_success_rate'], 0.5)
        self.assertEqual(metrics['subgoal_annotation_coverage'], 2 / 3)
        self.assertEqual(metrics['subgoal_timeout_rate'], 0.5)

    def test_stages_use_actual_invocations_and_completions(self):
        row = episode_metrics(
            {
                'path_key': 'run1',
                'duration_s': 2,
                'planning_ms': [8],
                'system_events': [
                    {
                        's1_ms': None,
                        's2_completed': [],
                        's2_submitted': True,
                        's2_plan_id': None,
                        'status': 'pending',
                    },
                    {
                        's1_ms': 12,
                        's2_completed': [{'s2_plan_id': 1, 's2_ms': 90}, {'s2_plan_id': 0, 's2_ms': 10}],
                        's2_ms': 90,
                        's2_plan_id': 1,
                        's2_reused': False,
                        's2_age_ms': 300,
                        'trajectory_prefix_error_m': 0.2,
                        'prefix_error_m': 0.4,
                        'status': 'continuous',
                    },
                    {
                        's1_ms': 8,
                        's2_completed': [],
                        's2_plan_id': 1,
                        's2_reused': True,
                        's2_age_ms': 500,
                        'reason': 'low_confidence',
                        'status': 'continuous',
                    },
                ],
            }
        )
        metrics = row['metrics']
        self.assertEqual(metrics['agent_tick_hz'], 1.5)
        self.assertEqual(metrics['s1_hz'], 1.0)
        self.assertEqual(metrics['s2_hz'], 1.0)
        self.assertEqual(metrics['s2_latency_ms_mean'], 50)
        self.assertEqual(metrics['s2_latency_ms_p95'], 86)
        self.assertEqual(metrics['s2_reuse_rate'], 0.5)
        self.assertEqual(metrics['trajectory_prefix_error_m_mean'], 0.2)
        self.assertEqual(metrics['selector_prefix_error_m_mean'], 0.4)
        self.assertEqual(metrics['goal_planning_latency_ms_mean'], 8)
        self.assertEqual(row['system_statuses'], {'pending': 1, 'continuous': 2})
        self.assertEqual(row['system_reasons'], {'low_confidence': 1})

    def test_pairs_use_full_matched_case_and_metric_coverage(self):
        source = {
            'baseline': [('a', 'x', False), ('b', 'y', False), ('c', 'y', True), ('old', 'z', True)],
            'candidate': [('a', 'x', True), ('b', 'y', False), ('c', 'y', None), ('new', 'w', True)],
        }
        variants = {
            label: {
                key: episode_metrics({'path_key': key, 'scene_id': scene, 'success': success}, 'scene_id')
                for key, scene, success in cases
            }
            for label, cases in source.items()
        }
        res = aggregate(variants, 'baseline', resamples=200, seed=17, cluster_key='scene_id')
        pair = res['paired_comparisons']['candidate']
        success = pair['metrics']['success_rate']
        self.assertEqual(pair['matched_episodes'], 3)
        self.assertEqual(pair['baseline_only'], ['old'])
        self.assertEqual(pair['variant_only'], ['new'])
        self.assertEqual(success['n_pairs'], 2)
        self.assertEqual(success['n_clusters'], 2)
        self.assertEqual(success['delta'], 0.5)
        self.assertEqual(success['baseline_mean'], 0)
        self.assertEqual(success['variant_mean'], 0.5)
        self.assertEqual(success['ci95'], [0, 1])
        self.assertIsNone(pair['metrics']['s2_hz']['ci95'])
        self.assertEqual(res, aggregate(variants, 'baseline', resamples=200, seed=17, cluster_key='scene_id'))

    def test_cluster_mismatch_is_an_error(self):
        variants = {
            label: {'a': episode_metrics({'path_key': 'a', 'scene_id': label, 'success': False}, 'scene_id')}
            for label in ('a', 'b')
        }
        with self.assertRaisesRegex(ValueError, 'Conflicting cluster identifiers'):
            aggregate(variants, 'a', cluster_key='scene_id')

    def test_cli_report_and_duplicate_detection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            log = path / 'episodes.jsonl'
            report = path / 'report.json'
            rows = path / 'normalized.jsonl'
            log.write_text(json.dumps({'episode_id': 1, 'success': False, 'fail_reason': 'stuck'}) + '\n')
            command = [sys.executable, '-B', str(CLI), '--variant', f'baseline={log}']
            subprocess.run(command + ['--output', str(report), '--episodes-output', str(rows)], check=True)
            result = json.loads(report.read_text())['variants']['baseline']
            self.assertEqual(result['navigation_failures'], {'stuck': 1})
            self.assertEqual(result['metrics']['success_rate']['mean'], 0)
            self.assertIsNone(result['metrics']['success_rate']['ci95'])
            self.assertEqual(json.loads(rows.read_text())['path_key'], '1')
            repeated = subprocess.run(command + ['--variant', f'baseline={log}'], capture_output=True, text=True)
            self.assertEqual(repeated.returncode, 2)
            self.assertIn('duplicate episode', repeated.stderr)


class TrajectoryContinuityTests(unittest.TestCase):
    def test_translation_and_yaw_are_compensated(self):
        error = trajectory_prefix_error(
            [(0, 0), (1, 0), (2, 0)], (0, 0, math.pi / 2), [(0, 0), (1.4, 0)], (0, 0.5, math.pi / 2)
        )
        self.assertAlmostEqual(error, 0)

    def test_turn_is_nonzero_and_no_coverage_is_unknown(self):
        path = [(0, 0), (2, 0)]
        origin = (0, 0, 0)
        error = trajectory_prefix_error(path, origin, path, (0.5, 0, math.pi / 2))
        self.assertAlmostEqual(error, math.sqrt(2) * 0.55)
        self.assertIsNone(trajectory_prefix_error(path, origin, path, (0.5, 0.5, 0)))
        self.assertIsNone(trajectory_prefix_error(path, origin, [(0, 0), (0.05, 0)], origin))
        self.assertIsNone(trajectory_prefix_error(path, origin, [(0, 0), (0, 0)], origin))


if __name__ == '__main__':
    unittest.main()
