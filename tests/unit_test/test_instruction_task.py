import unittest
from pathlib import Path
from runpy import run_path

import yaml

ROOT = Path(__file__).resolve().parents[2]
InstructionTask = run_path(str(ROOT / 'internnav/utils/instruction_task.py'))['InstructionTask']


class InstructionTaskTests(unittest.TestCase):
    def setUp(self):
        path = ROOT / 'data' / 'eval_multistep_smoke.yaml'
        name, config = next(iter(yaml.safe_load(path.read_text()).items()))
        self.task = InstructionTask(name, config)
        self.task.reset(0)

    def test_stop_timeout_stop_rebalances_and_records_each_step(self):
        task = self.task
        self.assertEqual(task.step_deadline, 200)
        self.assertTrue(task.update(100, stopped=True))
        self.assertEqual(task.step_deadline, 350)
        self.assertIn('Turn the corner', task.instruction())
        self.assertFalse(task.update(349))
        self.assertTrue(task.update(350, stopped=True))
        self.assertIn('sliding doors', task.instruction())
        self.assertTrue(task.update(500, stopped=True))
        self.assertTrue(task.completed)
        self.assertEqual(list(task.step_outcomes.values()), ['stop', 'step_timeout', 'stop'])
        self.assertFalse(task.update(999, stopped=True))

    def test_total_deadline_and_restart(self):
        task = self.task
        self.assertTrue(task.update(600, stopped=True))
        self.assertTrue(task.completed)
        self.assertEqual(list(task.step_outcomes.values()), ['task_timeout', 'not_run', 'not_run'])
        task.reset(1000)
        self.assertEqual(list(task.step_outcomes.values()), ['pending'] * 3)
        self.assertEqual(task.step_deadline, 1200)
        self.assertFalse(task.completed)

    def test_empty_route_cannot_complete_without_inference(self):
        with self.assertRaisesRegex(ValueError, 'nonempty'):
            InstructionTask('empty', {'instructions': {}})

    def test_without_budget_only_stop_advances(self):
        task = InstructionTask('unlimited', {'instructions': {'one': 'find the door'}})
        task.reset(1)
        self.assertFalse(task.update(1e9))
        self.assertTrue(task.update(1e9, stopped=True))
        self.assertEqual(task.step_outcomes, {'one': 'stop'})


if __name__ == '__main__':
    unittest.main()
