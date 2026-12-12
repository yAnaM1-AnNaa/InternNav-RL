import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from internnav.utils.latent_planner import LatestLatentPlanner
from scripts.eval import probe_goal_stream as probe


def event(tick, when, plan_id=None, *, status='trajectory', completed=(), submitted=False, generation=1):
    return dict(observation_idx=tick, event_at_s=when, poll_started_at_s=when,
                s2_generation=generation, s2_plan_id=plan_id, s2_age_ms=30 if plan_id is not None else None,
                s2_ms=None, s2_completed=[dict(s2_plan_id=i, s2_ms=10) for i in completed],
                s2_submitted=submitted, s2_reused=False, s1_ms=10 if status == 'trajectory' else None,
                status=status, blocked=False)


class PlannerTimingTest(unittest.TestCase):
    def test_trace_keeps_jobs_across_resets_and_snapshots_without_draining(self):
        planner = LatestLatentPlanner()
        latent = SimpleNamespace(output_action=None, output_latent=object())
        planner.start_timing_trace()
        self.assertTrue(planner.submit(lambda: latent, source_tick=0, captured_at=time.monotonic()))
        self.assertTrue(planner.wait_idle(timeout=1))
        planner.reset()

        ready, release = threading.Event(), threading.Event()

        def unfinished():
            ready.set()
            release.wait(2)
            return latent

        try:
            self.assertTrue(planner.submit(unfinished, source_tick=0))
            self.assertTrue(ready.wait(1))
            self.assertFalse(planner.wait_idle(timeout=0))
            first, second = planner.end_timing_trace()
            self.assertEqual((first['s2_generation'], second['s2_generation']), (0, 1))
            self.assertLessEqual(first['captured_at_s'], first['submitted_at_s'])
            self.assertLessEqual(first['submitted_at_s'], first['started_at_s'])
            self.assertLessEqual(first['started_at_s'], first['inference_finished_at_s'])
            self.assertLessEqual(first['inference_finished_at_s'], first['completed_at_s'])
            self.assertNotIn('completed_at_s', second)
        finally:
            release.set()
            planner.reset()
        self.assertNotIn('completed_at_s', second)

    def test_cutoff_distinguishes_in_flight_completed_unread_and_read(self):
        jobs = [dict(s2_generation=1, s2_plan_id=tick, captured_at_s=0.01 * tick,
                     submitted_at_s=0.01 * tick, completed_at_s=finished,
                     inference_finished_at_s=finished, s2_ms=10)
                for tick, finished in enumerate((0.02, 0.08, 0.11, 0.10))]
        events = [event(2, 0.06, 0, completed=(0,))]
        source_frame = dict(rgb_frame_idx=3, rgb_time_s=0.005, rgb_captured_at_s=0.005)
        rows = probe.summarize_timing(jobs, events, {(1, 0): source_frame}, 0.10)
        self.assertEqual([row['pending_at_end'] for row in rows], [None, 'completed_unread', 'in_flight', 'in_flight'])
        self.assertEqual(events[0]['s2_age_ms'], 60)
        self.assertEqual(events[0]['s2_e2e_ms'], 20)
        self.assertAlmostEqual(events[0]['sensor_plan_age_ms'], 55)
        self.assertAlmostEqual(rows[1]['censor_age_ms'], 90)
        self.assertNotIn('completed_at_s', rows[2])
        self.assertNotIn('s2_ms', rows[2])
        self.assertIsNone(rows[2]['s2_e2e_ms'])

    def test_replacements_and_coverage_use_window_time(self):
        events = [event(0, 0.10, status='cold_start'), event(1, 0.15, 0),
                  event(2, 0.17, 0, status='stale_plan'), event(3, 0.20, 1),
                  event(4, 0.30, 0, generation=2)]
        events[-1]['s2_age_ms'] = 730
        events[1]['sensor_plan_age_ms'] = 740
        events[3]['sensor_plan_age_ms'] = 725
        events[-1]['sensor_plan_age_ms'] = 751
        metrics = {}
        probe.interval_metrics(metrics, events, 0.40, 0.40)
        self.assertEqual(metrics['s2_replacement_count'], 1)
        self.assertAlmostEqual(metrics['s2_replacement_interval_ms_p95'], 50)
        self.assertAlmostEqual(metrics['trajectory_coverage_750ms'], (0.02 + 0.05 + 0.02) / 0.40)
        self.assertAlmostEqual(metrics['trajectory_coverage_1500ms'], (0.02 + 0.05 + 0.05) / 0.40)
        self.assertAlmostEqual(metrics['sensor_coverage_750ms'], (0.01 + 0.025) / 0.40)
        self.assertAlmostEqual(metrics['sensor_plan_age_ms_p95'], 749.9)


class ProbeReplayTest(unittest.TestCase):
    def test_replay_schema_loads_only_frames_inside_window(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new('RGB', (2, 2), (1, 2, 3)).save(root / 'frame.png')
            steps = [dict(time_s=0, image='frame.png', pose=[0, 1, 0.5]), dict(time_s=2, image='missing.png')]
            replay = probe.load_rgb_replay({'steps': steps}, root, 2)
            self.assertEqual(len(replay), 1)
            self.assertEqual(replay[0][1][0, 0].tolist(), [1, 2, 3])
            self.assertEqual(replay[0][2], [0, 1, 0.5])
            for timestamps in [(0.1,), (0, 0), (0, float('nan')), (0, True)]:
                with self.subTest(timestamps=timestamps), self.assertRaises(ValueError):
                    probe.load_rgb_replay({'steps': [dict(time_s=t, image='frame.png') for t in timestamps]}, root, 2)
            with self.assertRaises(ValueError):
                probe.load_rgb_replay({'steps': [dict(time_s=0, image='frame.png', pose=[0, 1])]}, root, 2)

    def test_poll_cap_uses_latest_available_frame_and_excludes_overrun(self):
        now = 0.0
        seen = []

        def sleepless(seconds):
            nonlocal now
            now += seconds

        def step(rgb, depth, pose, *_):
            tick = len(seen)
            seen.append((now, int(rgb[0, 0, 0]), pose))
            self.assertEqual(depth.shape, rgb.shape[:2])
            sleepless(0.06)
            if tick == 2:
                return SimpleNamespace(status='trajectory', metrics=event(tick, now, 1, completed=(1,), submitted=True))
            return SimpleNamespace(status='cold_start', metrics=event(tick, now, status='cold_start'))

        def drain():
            sleepless(0.20)

        jobs = [dict(s2_generation=1, s2_plan_id=2, captured_at_s=0.20, submitted_at_s=0.22),
                dict(s2_generation=1, s2_plan_id=1, captured_at_s=0.10, submitted_at_s=0.10, completed_at_s=0.19)]
        planner = SimpleNamespace(start_timing_trace=Mock(), end_timing_trace=Mock(return_value=jobs), wait_idle=drain)
        agent = SimpleNamespace(reset=Mock(), step=step, _planner=planner, _s1_generator=Mock())
        replay = [(t, np.full((2, 2, 3), idx), [0.2, 0, 0] if idx == 2 else None)
                  for idx, t in enumerate((0, 0.04, 0.12, 0.21))]
        with patch.dict(os.environ, INTERNVL_GOAL_MODE='direct'), patch.object(probe, 'monotonic', lambda: now), \
                patch.object(probe, 'sleep', sleepless):
            row = probe.stream(agent, None, {'episode_id': 'path', 'goal': 'chair'}, None, None,
                               replay=replay, duration_s=0.25, max_poll_hz=10)
        self.assertEqual(seen, [(0, 0, None), (0.1, 1, None), (0.2, 2, [0.2, 0, 0])])
        self.assertEqual(row['duration_s'], 0.25)
        self.assertAlmostEqual(row['drain_wait_s'], 0.20)
        self.assertEqual(row['window_overrun']['kind'], 'agent_poll')
        self.assertEqual(len(row['system_events']), 2)
        self.assertEqual(row['s2_pending_at_end'], dict(in_flight=1, completed_unread=1))
        self.assertEqual(row['s2_jobs'][0]['rgb_frame_idx'], 2)
        self.assertEqual(row['probe_metrics']['s2_window_submission_count'], 2)
        self.assertEqual(row['probe_metrics']['trajectory_output_hz'], 0)
        self.assertEqual(agent._s1_generator.manual_seed.call_count, 3)
        self.assertNotEqual(row['system_events'][0]['noise_seed'], row['system_events'][1]['noise_seed'])


if __name__ == '__main__':
    unittest.main()
