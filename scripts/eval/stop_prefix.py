"""Counterfactual STOP-only interventions. Reuse a logged prefix, never replay after a fork."""
import argparse
from copy import deepcopy
from pathlib import Path

from scripts.eval.interactive_vln import MOVES, score
from scripts.eval.run_interactive import write_record
from scripts.eval.summarize_interactive import check, read_arm, summarize


class StopRule:
    """At call i only commands 0 to i-1 and their measured translations are available."""
    def __init__(self, name):
        if name not in ('travel5', 'spin'):
            raise ValueError('Unknown stopping rule')
        self.name = name
        self.distance = 0.
        self.rotations = 0

    def after(self, action, moved_m):
        if action not in MOVES or moved_m < 0:
            raise ValueError('Bad action history')
        self.distance += moved_m
        self.rotations = self.rotations+1 if action in MOVES[1:] else 0

    def stop(self):
        if self.name == 'travel5':
            return self.distance >= 5.-1e-5
        return self.distance >= 2.-1e-5 and self.rotations >= 24


def trigger(events, name):
    """Stop before the next model query, if the episode has an observation budget left."""
    policy = StopRule(name)
    for i, event in enumerate(events):
        if policy.stop():
            return i
        if event['action'] not in MOVES:
            break
        policy.after(event['action'], event['moved_m'])
    return None


def intervene(source, name):
    """Construct a new log. No performance or speed claims about running the policy live."""
    task = check(source)
    if task.other_goal is not None or source['arm'] != 'direct':
        raise ValueError('Use direct-policy episodes with one evaluation target')
    cut = trigger(source['events'], name)
    row = deepcopy(source)
    row['arm'] = name
    row['config']['stop_rule'] = name
    row['config']['derived_from'] = 'direct'
    row['timing_available'] = False
    row['elapsed_s'] = 0.
    row['intervened'] = cut is not None
    if cut is None:
        return row
    event = row['events'][cut]
    stopped = dict(index=cut, action='done', pose=event['pose'], info=dict(stop_rule=name))
    if 'rgb' in event:
        stopped['rgb'] = event['rgb']
    prior = row['events'][:cut]
    row['events'] = [*prior, stopped]
    row['positions'] = row['positions'][:cut+1]
    row['distances'] = row['distances'][:cut+1]
    traveled = sum(e['moved_m'] for e in prior)
    stats = score(row['distances'], traveled, 'done', task.radius)
    stats.update(status='done', moves=cut, blocked_moves=sum(e['collided'] for e in prior),
                 forward_moves=sum(e['action'] == MOVES[0] for e in prior))
    row['stats'] = stats
    check(row)
    return row


def compare(records, *, scenes=None, references=None):
    arms = {'direct': records}
    for name in ('travel5', 'spin'):
        arms[name] = {uid: intervene(row, name) for uid, row in records.items()}
    result = summarize(arms, expected_scenes=scenes, references=references)
    result['scope'] = 'STOP-only on identical recorded prefixes. No motion after intervention. No timing estimates.'
    for name in ('travel5', 'spin'):
        rows = arms[name]
        changed = [uid for uid, row in rows.items() if row['intervened']]
        result['arms'][name]['triggers'] = len(changed)
        result['arms'][name]['failures_at_trigger'] = sum(not rows[uid]['stats']['success'] for uid in changed)
        for key in ('macro', 'micro'):
            del result['arms'][name][key]['elapsed_s']
        for key in ('difference', 'ci95'):
            del result['paired'][name][key]['elapsed_s']
        for values in result['arms'][name]['by_scene'].values():
            del values['elapsed_s']
        result['arms'][name]['trigger_steps'] = {uid: rows[uid]['stats']['moves'] for uid in changed}
    return result


def main():
    from scripts.eval.reference_paths import reference_arguments, references
    parser = argparse.ArgumentParser(description=__doc__)
    reference_arguments(parser)
    parser.add_argument('--direct', type=Path, required=True)
    parser.add_argument('--skip', type=int, default=0)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--scenes', type=int)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.skip < 0 or (args.limit is not None and args.limit <= args.skip):
        parser.error('Invalid ranks')
    result = compare(read_arm(args.direct, skip=args.skip, limit=args.limit), scenes=args.scenes,
                     references=references(args))
    write_record(args.output, result)
    for name, entry in result['arms'].items():
        print(name, entry['successes'], entry.get('triggers'), entry.get('failures_at_trigger'),
              *(round(entry['macro'][k], 4) for k in ('success', 'spl', 'ne_m')))


if __name__ == '__main__':
    main()
