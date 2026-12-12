"""Write one evaluation record per completed episode when tracing is requested."""
import json
import os
from pathlib import Path
from time import monotonic

import numpy as np


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def episode_result(task, external=None):
    """Apply the same terminal decision to the simulator, JSONL and replay sinks."""
    report = dict(external or {})
    report.setdefault('success', None)
    if task is not None:
        report.update(task_name=task.name, step_outcomes=dict(task.step_outcomes))
        if hasattr(task, 'report'):
            report.update(task.report())
    if report['success'] is not None:
        near = report.setdefault('proximity_success', report['success'])
        stopped = report.get('stopped', report.get('fail_reason') == 'success')
        status = report.get('goal_status')
        report['success'] = bool(near and stopped and status in (None, 'declared_done'))
        if not report['success']:
            report['spl'] = 0.0
            if report.get('fail_reason') in (None, '', 'success'):
                report['fail_reason'] = (status if status not in (None, 'declared_done', 'running')
                                         else 'not_reach_goal' if stopped else 'no_stop')
    return report


class EpisodeTrace:
    def __init__(self, path_key, *, scene_id=None, rank=0):
        self.path_key = str(path_key)
        self.scene_id = scene_id
        self.start = monotonic()
        self.events = []
        self.written = False
        filename = os.getenv('INTERNVL_EPISODE_LOG')
        self.path = Path(filename.replace('{rank}', str(rank))) if filename else None

    def tick(self, metrics):
        if self.path and not self.written and metrics:
            self.events.append(dict(metrics))

    def finish(self, task, external=None):
        if self.written or not self.path:
            return
        report = episode_result(task, external)
        report.update(path_key=self.path_key, scene_id=self.scene_id,
                      duration_s=monotonic() - self.start, system_events=self.events)
        line = json.dumps(report, ensure_ascii=False, default=_json_value, allow_nan=False)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open('a', encoding='utf-8') as stream:
            stream.write(line + '\n')
        self.written = True
