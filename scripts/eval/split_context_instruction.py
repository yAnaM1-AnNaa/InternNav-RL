"""Show the proposed text cuts, original spans and accepted command list without a GPU."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path


def explain(planner, text):
    if not isinstance(text, str) or not 1 <= len(text) <= 1000 or '<|' in text:
        raise ValueError('Provide a navigation instruction of up to 1000 characters')
    from internnav.model.utils.route_outline import InvalidOutline
    result = planner.partition(text)
    if ''.join(s['text'] for s in result['spans']) != text:
        raise ValueError('Source spans did not preserve input')
    try:
        commands = planner.commands(result)
    except InvalidOutline:
        commands = None
    return dict(cuts=result['cuts'], probabilities=[result['probabilities'][i-1] for i in result['cuts']],
                threshold=planner.segmenter.threshold, spans=result['spans'], commands=commands,
                valid=commands is not None)


if __name__ == '__main__':
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--instruction', required=True)
    parser.add_argument('--robust-weights', type=Path, help='Only to replay the experimental punctuation switch')
    parser.add_argument('--confidence', type=Path, help='Calibration JSON matching --weights or an experimental pair')
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        with redirect_stdout(sys.stderr):
            from internnav.model.utils.tagged_outline import ContextOutline
            if args.robust_weights and not args.confidence:
                raise ValueError('Missing calibration card for the experimental pair')
            if args.confidence:
                from internnav.model.utils.selective_outline import RobustOutline, SelectiveOutline
                if args.robust_weights:
                    planner = SelectiveOutline(args.weights, args.robust_weights, args.confidence)
                else:
                    planner = RobustOutline(args.weights, args.confidence)
                report = planner.predict(args.instruction)
                report['probabilities'] = [report['probabilities'][i-1] for i in report['cuts']]
            else:
                report = explain(ContextOutline(args.weights), args.instruction)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
    raise SystemExit(0 if report['valid'] else 2)
