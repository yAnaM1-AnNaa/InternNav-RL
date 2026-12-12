"""Split the exact English source instruction locally, using JSON weights and optional outline votes."""
import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--instruction', required=True)
    parser.add_argument('--outline', help='Optional JSON array of starting-view subtask proposals')
    parser.add_argument('--attach-end', action='store_true', help='Keep stop/wait with their immediate argument')
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        from internnav.model.utils.instruction_spans import BoundaryModel
        model = BoundaryModel.load(args.weights)
        result = model(args.instruction, json.loads(args.outline) if args.outline else None,
                       attach_end=args.attach_end)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
