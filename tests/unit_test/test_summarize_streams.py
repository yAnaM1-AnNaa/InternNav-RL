"""Verify fixed-window stream metrics and paired scene resampling."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.eval.summarize_streams import summarize


def event(time, frame=0, plan=0, *, generation=1, status='trajectory', s1_ms=8, sensor_age=200, s2_age=100):
    return dict(event_at_s=time, status=status, s1_ms=s1_ms, rgb_frame_idx=frame,
                s2_generation=generation, s2_plan_id=plan, sensor_plan_age_ms=sensor_age, s2_age_ms=s2_age)


def job(plan, frame, submitted, completed, *, generation=1, **fields):
    row = dict(s2_plan_id=plan, s2_generation=generation, rgb_frame_idx=frame, submitted_at_s=submitted, **fields)
    if completed is not None:
        row['completed_at_s'] = completed
    return row


def episode(key, events, *, scene='scene', duration=1, goal_status='running', goal_mode='direct', **fields):
    return dict(path_key=key, scene_id=scene, system_events=events, duration_s=duration,
                window_started_at_s=0, window_ended_at_s=duration, goal_status=goal_status,
                goal_mode=goal_mode, s2_jobs=fields.pop('s2_jobs', []), **fields)


class SummarizeStreamsTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def write(self, name, *rows):
        path = self.root / f'{name}.jsonl'
        path.write_text('\n'.join(json.dumps(row) for row in rows) + '\n', encoding='utf-8')
        return path

    def test_sensor_frames_at_six_hz_are_counted_once(self):
        def outputs(repeats):
            return [event(index / 6 + (offset + 1) * 0.01, frame=index, plan=index // 3)
                    for index in range(6) for offset in range(repeats)]

        jobs = [job(0, 0, 0, 0.005), job(1, 3, 0.5, 0.505)]
        slow = self.write('slow', {'path_key': 'warmup'}, episode('route', outputs(1), s2_jobs=jobs))
        fast = self.write('fast', {'path_key': 'warmup'}, episode('route', outputs(3), s2_jobs=jobs))
        report = summarize([slow, fast])
        comparison = report['paired_comparisons'][0]['metrics']
        self.assertEqual(comparison['s1_hz']['delta'], 12)
        self.assertEqual(comparison['trajectory_output_hz']['delta'], 12)
        self.assertEqual(comparison['distinct_trajectory_rgb_output_hz']['variant_mean'], 6)
        self.assertEqual(comparison['distinct_trajectory_rgb_output_hz']['delta'], 0)
        self.assertEqual(comparison['distinct_s2_source_rgb_output_hz']['variant_mean'], 2)
        self.assertEqual(comparison['distinct_s2_source_rgb_output_hz']['delta'], 0)
        self.assertIsNone(comparison['s1_hz']['ci95'])

    def test_window_rates_coverage_and_censoring(self):
        events = [event(0.10, plan=None, status='cold_start', s1_ms=None), event(0.15, sensor_age=740),
                  event(0.17, status='blocked'), event(0.20, plan=1, sensor_age=725),
                  event(0.30, frame=1, generation=2, sensor_age=751, s2_age=730),
                  event(0.34, status='stop', s1_ms=None), event(1.00)]
        jobs = [job(0, 0, 0.01, 0.03), job(1, 0, 0.15, 0.19), job(0, 1, 0.25, 0.29, generation=2),
                job(2, 1, 0.4, 0.41, generation=2, pending_at_end='completed_unread'),
                job(3, 1, 0.5, 1.0, generation=2), job(4, 2, 1.0, None, generation=2)]
        path = self.write('run', {}, episode('route', events, goal_mode='closed_loop', s2_jobs=jobs))
        row = summarize([path])['groups']['run']['episodes']['route']
        self.assertEqual(row['counts']['s2_replacements'], 1)
        self.assertEqual(row['counts']['stop_outputs'], 1)
        self.assertEqual(row['task_state'], 'running')
        self.assertEqual(row['metrics']['s1_hz'], 4)
        self.assertEqual(row['metrics']['trajectory_output_hz'], 3)
        self.assertEqual(row['metrics']['s2_completion_rate'], 4 / 5)
        self.assertEqual(row['metrics']['s2_replacement_hz'], 1)
        self.assertAlmostEqual(row['metrics']['s2_replacement_hz_after_first'], 1 / 0.85)
        self.assertAlmostEqual(row['metrics']['s2_replacement_interval_ms_p95'], 50)
        self.assertAlmostEqual(row['metrics']['trajectory_interval_ms_p95'], 97.5)
        self.assertAlmostEqual(row['metrics']['sensor_plan_age_ms_p95'], 749.9)
        self.assertAlmostEqual(row['metrics']['sensor_coverage_750ms'], 0.035)
        self.assertAlmostEqual(row['metrics']['sensor_coverage_1500ms'], 0.11)
        self.assertAlmostEqual(row['metrics']['trajectory_coverage_750ms'], 0.09)
        self.assertAlmostEqual(row['metrics']['trajectory_coverage_1500ms'], 0.11)

    def test_stop_and_active_window_are_distinct_from_the_fixed_denominator(self):
        stopped = episode('stopped', [event(0.2), event(0.21, status='stop', s1_ms=None)],
                          goal_status='declared_done', window_active_ended_at_s=0.22, reference_duration_s=2)
        running = episode('running', [], window_active_ended_at_s=1)
        short = episode('short', [event(0.3, status='stop', s1_ms=None)], goal_status='declared_done',
                        reference_duration_s=1)
        blocked = episode('blocked', [event(0.3, status='blocked', s1_ms=None)], goal_status='blocked',
                          reference_duration_s=2)
        reference = self.write('episodes', {'episode_id': 'running', 'steps': [{'time_s': 0}, {'time_s': 2}]})
        path = self.write('run', {'path_key': 'warmup'}, stopped, running, short, blocked)
        report = summarize([path], episodes=reference)
        rows = report['groups']['run']['episodes']
        self.assertEqual(report['matched_episode_ids'], ['blocked', 'running', 'short', 'stopped'])
        self.assertEqual(report['groups']['run']['warmup_episode_ids'], ['warmup'])
        self.assertEqual(rows['stopped']['task_state'], 'stopped')
        self.assertTrue(rows['stopped']['premature_stop'])
        self.assertTrue(rows['stopped']['window_ended_early'])
        self.assertEqual(rows['stopped']['active_duration_s'], 0.22)
        self.assertEqual(rows['stopped']['metrics']['trajectory_output_hz'], 1)
        self.assertFalse(rows['running']['premature_stop'])
        self.assertFalse(rows['running']['window_ended_early'])
        self.assertEqual(rows['running']['metrics']['trajectory_output_hz'], 0)
        self.assertEqual(rows['short']['active_end_source'], 'terminal_event')
        self.assertTrue(rows['short']['window_ended_early'])
        self.assertIsNone(rows['short']['premature_stop'])
        self.assertEqual(rows['blocked']['task_state'], 'blocked')
        self.assertFalse(rows['blocked']['premature_stop'])
        support = report['groups']['run']['scene_macro']['premature_stop_rate']
        self.assertEqual(support['n_episodes'], 3)
        self.assertAlmostEqual(support['mean'], 1 / 3)

    def test_direct_stop_emitted_before_cutoff_counts_even_if_task_update_is_late(self):
        state = episode('route', [event(0.999, status='stop', s1_ms=None)], reference_duration_s=2)
        path = self.write('run', state)
        outcome = summarize([path], warmup=0)['groups']['run']['episodes']['route']
        self.assertEqual(outcome['goal_status'], 'running')
        self.assertEqual(outcome['task_state'], 'stopped')
        self.assertTrue(outcome['premature_stop'])
        self.assertFalse(outcome['window_ended_early'])

    def test_pairs_episodes_and_bootstraps_evenly_weighted_scene_differences(self):
        def rows(n, scene, names):
            return [episode(key, [event(i / (n + 1)) for i in range(n)], scene=scene) for key in names]

        a = self.write('a', {'path_key': 'e1'}, *rows(1, 'large', ('e1', 'e2', 'e3')),
                       *rows(3, 'small', ('e4',)), *rows(100, 'unmatched', ('extra',)))
        b = self.write('b', {'path_key': 'e2'}, *rows(11, 'large', ('e1', 'e2', 'e3')),
                       *rows(1, 'small', ('e4',)))
        report = summarize([a, b], warmup=1, resamples=200, seed=2)
        self.assertEqual(report['matched_episode_ids'], ['e1', 'e2', 'e3', 'e4'])
        pair = report['paired_comparisons'][0]
        self.assertEqual(pair['baseline_only_episode_ids'], ['extra'])
        self.assertIn('extra', report['groups']['a']['episodes'])
        metric = pair['metrics']['s1_hz']
        self.assertEqual(metric['n_episodes'], 4)
        self.assertEqual(metric['n_scenes'], 2)
        self.assertEqual(metric['baseline_mean'], 2)
        self.assertEqual(metric['variant_mean'], 6)
        self.assertEqual(metric['delta'], 4)
        self.assertEqual(metric['ci95'], [-2, 10])
        self.assertEqual(report['groups']['a']['matched_scene_macro']['s1_hz']['mean'], 2)
        json.dumps(report, allow_nan=False)

    def test_rejects_tick_windows_and_unequal_pair_durations(self):
        tick = self.write('tick', episode('route', [], tick_limit=24))
        a = self.write('a', episode('route', []))
        b = self.write('b', episode('route', [], duration=2))
        with self.assertRaisesRegex(ValueError, 'fixed-duration probe window'):
            summarize([tick], warmup=0)
        with self.assertRaisesRegex(ValueError, 'conflicting duration_s'):
            summarize([a, b], warmup=0)

    def test_probe_preserves_reference_duration_beyond_the_fixed_window(self):
        import numpy as np

        from scripts.eval import probe_goal_stream as probe

        clock = 0.0

        def advance(seconds):
            nonlocal clock
            clock += seconds

        def step(*args):
            advance(0.125)
            metrics = event(clock, status='stop', s1_ms=None)
            return SimpleNamespace(status='stop', metrics=dict(metrics, s2_submitted=False, s2_completed=[]))

        planner = SimpleNamespace(start_timing_trace=Mock(), end_timing_trace=Mock(return_value=[]), wait_idle=Mock())
        agent = SimpleNamespace(reset=Mock(), step=step, _planner=planner)
        frame = np.zeros((2, 2, 3), dtype=np.uint8)
        source = {'episode_id': 'route', 'scene_id': 'scene', 'goal': 'chair', 'steps': [{'time_s': 0}, {'time_s': 2}]}
        with patch.dict(os.environ, INTERNVL_GOAL_MODE='direct'), patch.object(probe, 'monotonic', lambda: clock), \
                patch.object(probe, 'sleep', advance):
            row = probe.stream(agent, None, source, None, None,
                               replay=[(0, frame, None)], duration_s=1, max_poll_hz=6)
        self.assertEqual(row['window_active_ended_at_s'], 0.125)
        self.assertEqual(row['window_ended_at_s'], 1)
        self.assertEqual(row['reference_duration_s'], 2)
        path = self.write('probe', row)
        outcome = summarize([path], warmup=0)['groups']['probe']['episodes']['route']
        self.assertTrue(outcome['premature_stop'])


if __name__ == '__main__':
    unittest.main()
