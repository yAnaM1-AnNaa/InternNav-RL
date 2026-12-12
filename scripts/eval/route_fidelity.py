"""Evaluate exact complete subtask sequences, terminating at the first non-NEXT action."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from internnav.model.utils.goal_planner import decision
from scripts.eval.goal_diagnostics import WORD, direction, macro, paired_bootstrap, token_f1
from scripts.eval.interactive_policy import split_sentences


def collect_actions(answers, limit=6):
    steps = []
    for raw in answers:
        try:
            answer = decision(raw)
        except ValueError:
            return steps, 'invalid_plan'
        if not answer.startswith('NEXT '):
            return steps, answer
        if len(steps) >= limit:
            return steps, 'step_limit'
        step = answer[5:]
        if len(steps) >= 2 and all(' '.join(t.casefold().split()) == ' '.join(step.casefold().split())
                                  for t in steps[-2:]):
            return steps, 'repeated_plan'
        steps.append(step)
    return steps, 'no_end'


def sequence_metrics(targets, answers):
    expected, terminal = collect_actions(targets, limit=len(targets))
    if terminal != 'DONE' or len(expected)+1 != len(targets) or not expected:
        raise ValueError('Expected a complete reference sequence ending in DONE')
    generated, status = collect_actions(answers)
    emitted = generated[:len(expected)] + ['']*max(0, len(expected)-len(generated))
    directed = [(direction(a), direction(b)) for a, b in zip(expected, emitted) if direction(a)]
    equality = [WORD.findall(a.casefold()) == WORD.findall(b.casefold()) for a, b in zip(expected, emitted)]
    aligned = status == 'DONE' and len(generated) == len(expected)
    return dict(exact_route=float(aligned and all(equality)), exact_step=sum(equality)/len(equality),
                word_f1=sum(token_f1(a, b) for a, b in zip(expected, emitted))/len(expected),
                direction_match=sum(a == b for a, b in directed)/len(directed) if directed else None,
                aligned_done=float(aligned), early_done=float(status == 'DONE' and len(generated) < len(expected)),
                other_end=float(status != 'DONE'), generated_steps=float(len(generated)))


def evaluate(rows):
    episodes = defaultdict(list)
    for row in rows:
        if row['mode'] == 'self_history':
            episodes[row['scene_id'], row['route_id'], row['episode_line']].append(row)
    if not episodes:
        raise ValueError('Missing self-history predictions')
    methods = {k: defaultdict(list) for k in ('sentence', 'lora')}
    reference_steps = 0
    for (scene, route, _), episode in episodes.items():
        if [r['step_index'] for r in episode] != list(range(len(episode))):
            raise ValueError('Missing or repeated decision index')
        goal = episode[0]['goal']
        if any(r['input_goal'] != goal or r['goal'] != goal for r in episode):
            raise ValueError('Unexpected input change')
        targets = [r['expected'] for r in episode]
        reference_steps += len(targets)-1
        for key, answers in [
            ('sentence', [*('NEXT ' + part for part in split_sentences(goal)), 'DONE']),
            ('lora', [r['generated'] for r in episode]),
        ]:
            methods[key][scene, route].append(sequence_metrics(targets, answers))

    averaged = {key: {k: macro(v) for k, v in data.items()} for key, data in methods.items()}
    return dict(episodes=len(episodes), steps=reference_steps, routes=len(averaged['lora']),
                scenes=len({k[0] for k in episodes}),
                route_macro={k: macro(list(v.values())) for k, v in averaged.items()},
                exact_counts={k: sum(int(e['exact_route']) for route in v.values() for e in route)
                              for k, v in methods.items()},
                lora_minus_sentence=paired_bootstrap(averaged['sentence'], averaged['lora'], 5000, 42))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with args.input.open(encoding='utf8') as rows:
        report = evaluate(map(json.loads, rows))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2)+'\n', encoding='utf8')
    print(report['exact_counts'], report['route_macro'])
