# Navigation ablation evaluation

Run each condition on the same preselected episodes, initial poses and seeds. Keep the task budgets, sensors, goal radius and stop rules fixed. Give each route and seed combination the same `path_key` across conditions. Use a common `scene_id` or route identifier when episodes share an environment or repeated trials of a route. Set `INTERNVL_EPISODE_LOG` to a fresh JSONL path for each condition. With distributed simulation, include `{rank}` in the path and pass each resulting file to the aggregator.

```bash
python scripts/eval/aggregate_navigation.py --variant baseline=baseline.jsonl --variant candidate=candidate.jsonl --baseline baseline --cluster-key scene_id --output report.json --episodes-output episode_metrics.jsonl
```

Repeat `--variant` with the same name to combine rank shards and with different names for additional ablations. Input is one completed episode per JSONL line. For a single run, omit `--baseline`. Omit `--cluster-key` when the episode is the independent sampling unit.

## Episode fields

| Fields | Measurement |
| --- | --- |
| `path_key`, `scene_id` | Pairing identifier and optional bootstrap cluster. A legacy row with `trajectory_id` and `episode_id` can supply the pairing identifier. |
| `success`, `proximity_success`, `stopped`, `spl`, `NE`, `osr`, `TL`, `shortest_path_length` | Navigation results. Simulator rollouts score success when the robot stops within the goal radius, and autonomous goal episodes also require a valid completion declaration. `proximity_success` records the simulator's radius check on its own. Length and error are in metres. If verified success and both lengths are available, the script can calculate SPL as `shortest / max(shortest, travelled)`, with zero for failure. A supplied per-episode SPL takes precedence. |
| `collision_count`, `collision_steps`, `observed_steps` | Verified contact events and, if sampled, the number of observed steps with contact and total contact-observed steps. Fix the contact definition across conditions. |
| `goal_status`, `fail_reason`, `step_outcomes` | Planner terminal status, observed termination reason, and per-subgoal operational outcomes such as `stop`, `step_timeout` and `not_run`. |
| `subgoals` | Optional array of independently checked subgoals, each with `success` set to `true`, `false` or `null`. Include each planned evaluation subgoal to make annotation coverage interpretable. |
| `duration_s`, `planning_ms` | Episode wall time in seconds and the high-level goal planner's measured call times in milliseconds. |
| `system_events` | One object per observed agent tick. Supply `s1_ms` once per inference, `s2_completed` as a list of completed jobs with their `s2_ms`, `s2_submitted`, and, when available, `s2_plan_id`, `s2_reused`, `s2_age_ms` and `s2_age_ticks`. Optional diagnostics include `status`, `reason`, `blocked`, `prefix_error_m` and `peak_risk`. |
| `trajectory_prefix_error_m` | Neutral disagreement between consecutive executable plans, in metres. Supply one value per eligible tick in `system_events` or an episode-level array. |

Fields can also appear inside an existing simulator `info` wrapper. Top-level fields take precedence. Use `null` for unmeasured values. For robot runs, add independent endpoint, contact and subgoal annotations to a copy of the episode JSONL before scoring. A planner's `declared_done` and local `stop` remain operational outcomes. The report counts verified successes, verified failures and unverified episodes among declared completions.

## Reading the report

- `used_s2_plan_hz` counts distinct System 2 plans that contributed to at least one emitted trajectory per wall second. It uses the pair of generation and source tick so that a subtask reset can restart the tick counter. If an emitted trajectory has no plan ID this value is missing. `emitted_plan_age_ms_p95` covers emitted trajectories only. Compare this value with `s2_age_ms_p95`, which also includes discarded plans.

- `trajectory_output_hz` counts ticks that actually returned a trajectory per wall second. `agent_tick_hz` includes waits and stops. `stale_plan_rate` uses all status-labelled ticks as its denominator. These rates include the time spent planning a new subgoal. A steady-state decoder benchmark excludes that cost.
- `ndtw_xy` uses ordered planar paths with Euclidean XY distances. `sdtw_xy` multiplies that value by verified success. Both are planar diagnostics. For comparison with a published geodesic nDTW score, use the benchmark's official graph, sampling conventions and scorer.

- `variants` reports episode means and `n`, the number of episodes with a measurement. Rates are fractions. Latency means and percentiles are computed within episodes first, then averaged with equal episode weights. S1 and S2 frequencies are the episode's inference and completion counts divided by its wall time. S2 plan reuse is measured among ticks with an identified plan.
- `paired_comparisons` compares each variant against the baseline as variant minus baseline, with both means recomputed on the metric's matched pairs. `matched_episodes` counts matched identifiers, and `n_pairs` excludes pairs where either value is missing. The report lists identifiers present in only one condition. Investigate missing runs before interpreting differences.
- `ci95` is a percentile bootstrap interval. Each draw for a paired comparison resamples the paired differences together. With `--cluster-key`, a draw retains the observed episodes in each sampled cluster. `n_clusters` reports the number of sampled units available for the metric. Intervals are `null` with fewer than two units or with `--resamples 0`.
- The neutral prefix metric transforms both executable paths into the same planar frame, projects the current start onto the old path, and compares equal arclengths after re-anchoring. It uses up to 1 m of shared lookahead, requires at least 0.1 m of overlap, and skips projections farther than 0.4 m. Check the sample counts alongside the disagreement values. The selector's candidate prefix cost and predicted risk are separate diagnostics.
- `navigation_failures` counts reasons for verified failed episodes. `termination_reasons`, `goal_statuses`, `system_statuses`, `system_reasons` and `subgoal_outcomes` retain the reported operational counts across all available episodes.
