"""Run a single subtask prediction or generate a route outline from one real RGB observation.

Pass an unsplit English instruction with --instruction. --adapter uses the current
image and optional JSON --history. --outline-adapter requires a starting image.
Passing both compares them on a fresh task, using one copy of the frozen VLM.
"""
import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from PIL import Image

from scripts.train.train_goal_lora import add_model_arguments


def attempts(rows):
    from internnav.model.utils.goal_planner import decision

    if not isinstance(rows, list) or len(rows) > 8:
        raise ValueError('Supply a list of up to eight recent local attempts')
    for entry in rows:
        if (not isinstance(entry, dict) or set(entry) != {'step', 'outcome'} or
                not isinstance(entry['step'], str) or entry['outcome'] not in ('stop', 'blocked', 'step_timeout')):
            raise ValueError('Expected one subtask and one local outcome per history entry')
        if decision('NEXT ' + entry['step']) != 'NEXT ' + entry['step']:
            raise ValueError('Expected a nonempty, trimmed navigation step')
    return rows


def infer(model, processor, instruction, image, history, *, adapter=None, outline_adapter=None):
    from internnav.model.utils.goal_lora import GoalLoRA
    from internnav.model.utils.goal_planner import decision, encode_goal, generate_decision
    from internnav.model.utils.route_outline import OutlineLoRA, decode_outlines, encode_outline, parse_outline

    if not (adapter or outline_adapter):
        raise ValueError('Select at least one trained navigation adapter')
    history = attempts(history)
    if outline_adapter and history:
        raise ValueError('An outline requires the starting view of a new task')
    result = {}
    if adapter:
        batch = encode_goal(processor, instruction, history, image, model.device)
        with GoalLoRA.activate(GoalLoRA.load(model, adapter)):
            result['decision'] = decision(generate_decision(model, processor, batch))
    if outline_adapter:
        batch = encode_outline(processor, instruction, image, model.device)
        with GoalLoRA.activate(OutlineLoRA.load(model, outline_adapter)):
            text, = decode_outlines(model, processor, batch)
            result['outline'] = parse_outline(text)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument('--instruction', required=True)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--adapter', type=Path, help='Next-subtask adapter (full.pt or a short-goal checkpoint)')
    parser.add_argument('--outline-adapter', type=Path, help='One-shot outline adapter (outline.pt)')
    parser.add_argument('--history', type=Path, help='JSON list of previous step/outcome pairs')
    args = parser.parse_args()
    if not (args.adapter or args.outline_adapter):
        parser.error('Pass --adapter or --outline-adapter')
    if args.outline_adapter and args.history:
        parser.error('Use --history only with a next-subtask adapter')
    if not args.instruction.strip() or len(args.instruction) > 1000 or '<|' in args.instruction:
        parser.error('Use a nonempty navigation instruction without special tokens')
    with redirect_stdout(sys.stderr):
        from internnav.model.utils.goal_lora import load_goal_model
        history = attempts(json.loads(args.history.read_bytes())) if args.history else []
        with Image.open(args.image) as source:
            image = source.convert('RGB')
        model, processor = load_goal_model(args.model, backend=args.backend, device=args.device,
                                           attn_implementation=args.attn_implementation)
        result = infer(model, processor, args.instruction, image, history,
                       adapter=args.adapter, outline_adapter=args.outline_adapter)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
