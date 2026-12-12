"""Score teacher-forced text and greedy decisions on held-out goal episodes."""
import argparse
import json
import sys
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.train.train_goal_lora import add_model_arguments, answer_loss, examples, prepare_example


ACTIONS = ('NEXT', 'DONE', 'BLOCKED')


def summarize(predictions):
    count = len(predictions)
    generated = Counter(row['generated_action'] for row in predictions)
    tokens = sum(row['answer_tokens'] for row in predictions)
    episodes = {}
    for row in predictions:
        episodes.setdefault(row['episode_line'], []).append(row['exact_match'])
    done = sum(row['expected_action'] == 'DONE' for row in predictions)
    correct_done = sum(row['expected_action'] == row['generated_action'] == 'DONE' for row in predictions)
    return {
        'examples': count,
        'answer_tokens': tokens,
        'mean_answer_ce': sum(row['answer_ce'] for row in predictions) / count if count else None,
        'token_weighted_answer_ce': (
            sum(row['answer_ce'] * row['answer_tokens'] for row in predictions) / tokens if tokens else None
        ),
        'action_accuracy': (
            sum(row['generated_action'] == row['expected_action'] for row in predictions) / count if count else None
        ),
        'exact_match': sum(row['exact_match'] for row in predictions) / count if count else None,
        'all_recorded_steps_exact': sum(map(all, episodes.values())) / len(episodes) if episodes else None,
        'done_precision': correct_done / generated['DONE'] if generated['DONE'] else None,
        'done_recall': correct_done / done if done else None,
        'valid_rate': (count - generated['INVALID']) / count if count else None,
        'generated_actions': {action: generated[action] for action in (*ACTIONS, 'INVALID')},
    }


def control_inputs(data, control):
    """Change one input at a time, retaining the recorded targets and episode IDs."""
    if control == 'no-history':
        return [row._replace(history=[]) for row in data]
    if control == 'rotate-images':
        if len(data) < 2:
            raise ValueError('The image control needs multiple decisions')
        offset = len(data) // 2
        return [row._replace(image=data[(i + offset) % len(data)].image) for i, row in enumerate(data)]
    if control == 'rotate-goals':
        goals = list(dict.fromkeys(row.goal for row in data))
        if len(goals) < 2:
            raise ValueError('The goal control needs at least two different destinations')
        replacement = dict(zip(goals, goals[1:] + goals[:1]))
        return [row._replace(goal=replacement[row.goal]) for row in data]
    if control != 'aligned':
        raise ValueError(f'Unknown control: {control}')
    return data


def score(model, processor, data, adapters, log_every):
    import torch

    from internnav.model.utils.goal_lora import GoalLoRA
    from internnav.model.utils.goal_planner import decision, generate_decision

    predictions = {name: [] for name in adapters}
    with torch.inference_mode():
        for count, example in enumerate(data, start=1):
            batch, ids = prepare_example(processor, example, model.device)
            for name, adapter in adapters.items():
                with GoalLoRA.activate(adapter):
                    loss = answer_loss(model, batch, ids)
                    generated_text = generate_decision(model, processor, batch)
                try:
                    generated = decision(generated_text)
                    generated_action = generated.split(' ', 1)[0]
                except ValueError:
                    generated = None
                    generated_action = 'INVALID'
                predictions[name].append(
                    {
                        'episode_line': example.episode_line,
                        'step_index': example.step_index,
                        'expected': example.target,
                        'expected_action': example.target.split(' ', 1)[0],
                        'generated': generated_text,
                        'generated_action': generated_action,
                        'exact_match': generated == example.target,
                        'answer_tokens': ids.numel(),
                        'answer_ce': loss.item(),
                    }
                )
            if log_every and count % log_every == 0 and count < len(data):
                print(f'evaluated={count}/{len(data)}', file=sys.stderr, flush=True)

    return {
        name: {
            'overall': summarize(rows),
            'by_action': {
                action: summarize([row for row in rows if row['expected_action'] == action]) for action in ACTIONS
            },
            'predictions': rows,
        }
        for name, rows in predictions.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument('--episodes', type=Path, required=True, help='Held-out JSONL episodes')
    parser.add_argument('--control', choices=['aligned', 'rotate-images', 'rotate-goals', 'no-history'], default='aligned')
    parser.add_argument('--adapter', type=Path, help='GoalLoRA checkpoint. Omit for a base-model evaluation.')
    parser.add_argument('--compare-base', action='store_true', help='Also evaluate the base model on the same episodes')
    parser.add_argument('--output', type=Path, help='Write the report to this path. Omit for JSON on stdout.')
    parser.add_argument('--log-every', type=int, default=25, help='Log progress every N examples (0 disables)')
    args = parser.parse_args()
    if args.compare_base and args.adapter is None:
        parser.error('--compare-base requires --adapter')
    if args.log_every < 0:
        parser.error('Expected a nonnegative log interval')

    # internnav's package initializer prints its project directory.
    with redirect_stdout(sys.stderr):
        from internnav.model.utils.goal_lora import GoalLoRA, load_goal_model

    data = list(examples(args.episodes))
    if not data:
        raise ValueError('No held-out examples')
    data = control_inputs(data, args.control)
    model, processor = load_goal_model(
        args.model, backend=args.backend, device=args.device, attn_implementation=args.attn_implementation
    )
    adapters = {}
    if args.adapter:
        adapters['adapter'] = GoalLoRA.load(model, args.adapter)
    if args.adapter is None or args.compare_base:
        adapters['base'] = None
    report = {
        'model': args.model,
        'backend': args.backend,
        'attn_implementation': args.attn_implementation,
        'episodes': str(args.episodes),
        'episode_count': len({example.episode_line for example in data}),
        'history': 'none' if args.control == 'no-history' else 'recorded_attempts',
        'control': args.control,
        'adapter': str(args.adapter) if args.adapter else None,
        'results': score(model, processor, data, adapters, args.log_every),
    }
    output = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if args.output is None:
        print(output, end='')
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding='utf-8')


if __name__ == '__main__':
    main()
