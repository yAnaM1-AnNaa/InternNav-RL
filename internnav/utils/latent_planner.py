import math
import os
import threading
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class PlanTiming:
    source_tick: int
    captured_at: float
    s2_ms: float


class LatestLatentPlanner:
    """One System 2 worker, one active plan and one replaceable waiting plan.

    A consumer takes a snapshot before System 1 inference. Publishing never
    changes that snapshot. STOP invalidates both plans immediately.
    """

    @classmethod
    def from_environment(cls):
        ticks = os.getenv('INTERNVL_S2_MAX_AGE_TICKS')
        milliseconds = os.getenv('INTERNVL_S2_MAX_AGE_MS')
        return cls(None if ticks is None else int(ticks), None if milliseconds is None else float(milliseconds))

    def __init__(self, max_age_ticks=None, max_age_ms=None):
        if max_age_ticks is not None and max_age_ticks < 0:
            raise ValueError('INTERNVL_S2_MAX_AGE_TICKS must be nonnegative')
        if max_age_ms is not None and (not math.isfinite(max_age_ms) or max_age_ms <= 0):
            raise ValueError('INTERNVL_S2_MAX_AGE_MS must be finite and positive')
        self._max_age_ticks = max_age_ticks
        self._max_age_ms = max_age_ms
        self._condition = threading.Condition()
        self._worker = None
        self._busy = False
        self._resetting = False
        self._generation = 0
        self._active = None
        self._pending = None
        self._stopped = False
        self._stop_timing = None
        self._error = None
        self._completed = []
        self._last_consumed = None
        self._timing_trace = None

    def start_timing_trace(self):
        """Collect job timings across instruction resets until the probe takes a snapshot."""
        with self._condition:
            if self._timing_trace is not None or self._busy:
                raise RuntimeError('Start the System 2 timing trace with an idle planner')
            self._timing_trace = {}

    def end_timing_trace(self):
        with self._condition:
            jobs, self._timing_trace = self._timing_trace, None
            return [dict(job) for job in jobs.values()]

    @property
    def busy(self):
        with self._condition:
            return self._busy

    @property
    def can_submit(self):
        with self._condition:
            return not self._resetting and not self._busy and not self._stopped and self._error is None

    @property
    def has_result(self):
        with self._condition:
            return (
                self._stopped
                or self._error is not None
                or self._pending is not None
                or self._active is not None
            )

    def wait_idle(self, timeout=None):
        with self._condition:
            return self._condition.wait_for(lambda: not self._busy, timeout=timeout)

    def submit(self, infer, *args, source_tick=None, captured_at=None):
        with self._condition:
            if not self.can_submit:
                return False
            self._busy = True
            generation = self._generation
            job = None
            if self._timing_trace is not None and source_tick is not None:
                submitted = time.monotonic()
                job = dict(s2_generation=generation, s2_plan_id=source_tick, submitted_at_s=submitted,
                           captured_at_s=submitted if captured_at is None else captured_at)
                self._timing_trace[generation, source_tick] = job
            self._worker = threading.Thread(
                target=self._run, args=(generation, infer, args, source_tick, captured_at, job), daemon=True
            )
            self._worker.start()
            return True

    def _run(self, generation, infer, args, source_tick, captured_at, job):
        plan = None
        failure = None
        if job is None:
            started = time.monotonic()
        else:
            with self._condition:
                started = time.monotonic()
                job['started_at_s'] = started
        try:
            plan = infer(*args)
        except Exception as error:
            failure = error
        finished = time.monotonic()
        timing = None if source_tick is None else PlanTiming(
            source_tick, started if captured_at is None else captured_at, (finished - started) * 1000
        )
        with self._condition:
            outcome = 'invalidated'
            try:
                if generation == self._generation:
                    if failure is None:
                        self.publish(generation, plan, timing=timing)
                        outcome = 'stop' if self._stopped else 'plan'
                    else:
                        self._error = failure
                        outcome = 'error'
            except Exception as error:
                self._error = error
                outcome = 'error'
            finally:
                if job is not None:
                    job.update(inference_finished_at_s=finished, completed_at_s=time.monotonic(),
                               s2_ms=timing.s2_ms, outcome=outcome)
                self._busy = False
                self._condition.notify_all()

    def publish(self, generation, plan, *, timing=None):
        with self._condition:
            if generation != self._generation or self._stopped:
                return
            if plan.output_action == [0]:
                self._stopped = True
                self._active = self._pending = None
                self._stop_timing = timing
            else:
                if plan.output_latent is None:
                    raise ValueError('System 2 returned neither STOP nor a latent plan')
                self._pending = plan, timing
            if timing is not None:
                self._completed.append(timing)
            self._condition.notify_all()

    def take(self, *, wait_idle=False):
        """Wait for the first plan, or for an in-flight worker when wait_idle is True."""
        generation, plan, _ = self.take_snapshot(wait_idle=wait_idle)
        return generation, plan

    def take_snapshot(self, *, wait_idle=False):
        with self._condition:
            generation = self._generation
            self._condition.wait_for(
                lambda: generation != self._generation or (
                    (not wait_idle or not self._busy)
                    and (
                        self._stopped
                        or self._error is not None
                        or self._pending is not None
                        or self._active is not None
                    )
                )
            )
            if generation != self._generation:
                raise RuntimeError('System 2 planner reset while waiting for a plan')
            if self._error is not None:
                error, self._error = self._error, None
                raise RuntimeError('System 2 inference failed') from error
            if self._stopped:
                return generation, None, self._stop_timing
            if self._pending is not None:
                self._active, self._pending = self._pending, None
            plan, timing = self._active
            return generation, plan, timing

    def stale_reason(self, timing, tick):
        if timing is None:
            return None
        if self._max_age_ticks is not None and tick - timing.source_tick > self._max_age_ticks:
            return 'max_age_ticks'
        if self._max_age_ms is not None and (time.monotonic() - timing.captured_at) * 1000 > self._max_age_ms:
            return 'max_age_ms'
        return None

    def finish_tick(self, tick, status, *, timing=None, submitted=False, s1_ms=None, selection=None,
                    reason=None, trajectory_prefix_error_m=None):
        with self._condition:
            if self._stopped:
                status, timing, reason = 'stop', self._stop_timing, None
                selection, trajectory_prefix_error_m = None, None
            completed, self._completed = self._completed, []
            reused = timing is not None and timing is self._last_consumed
            self._last_consumed = timing
            selection = selection or {}
            return {
                'status': status,
                'observation_idx': tick,
                's2_generation': self._generation,
                's2_plan_id': None if timing is None else timing.source_tick,
                's2_submitted': submitted,
                's2_reused': reused,
                's2_age_ticks': None if timing is None else tick - timing.source_tick,
                's2_age_ms': None if timing is None else (time.monotonic() - timing.captured_at) * 1000,
                's2_ms': timing.s2_ms if any(timing is item for item in completed) else None,
                's2_completed': [{'s2_plan_id': item.source_tick, 's2_ms': item.s2_ms} for item in completed],
                's1_ms': s1_ms,
                'prefix_error_m': selection.get('prefix_error_m'),
                'peak_risk': selection.get('peak_risk'),
                'trajectory_selection': dict(selection) if selection else None,
                'trajectory_prefix_error_m': trajectory_prefix_error_m,
                'blocked': status == 'blocked',
                'reason': reason if reason is not None else selection.get('reason'),
            }

    def is_current(self, generation):
        with self._condition:
            return generation == self._generation and not self._stopped

    def reset(self):
        # Invalidate before joining so a late result cannot become a new plan.
        # Join before the caller resets the VLM's visual history.
        with self._condition:
            self._condition.wait_for(lambda: not self._resetting)
            self._resetting = True
            self._generation += 1
            self._active = self._pending = None
            self._stopped = False
            self._stop_timing = None
            self._error = None
            self._completed = []
            self._last_consumed = None
            worker = self._worker
            self._condition.notify_all()
        if worker is not None:
            worker.join()
        with self._condition:
            self._worker = None
            self._resetting = False
            self._condition.notify_all()
