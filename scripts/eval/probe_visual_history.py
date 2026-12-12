"""Compare retained RGB payload and selected timestamps on a long capture timeline."""
import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from internnav.model.utils.visual_history import VisualHistory


def probe(count, width=384, height=384, stride=16):
    if count < 6 or min(width, height, stride) < 1:
        raise ValueError('Need at least six frames and positive sizes')
    histories = {}
    for mode in ('bounded', 'uniform'):
        with patch.dict(os.environ, INTERNVL_VISUAL_HISTORY_MODE=mode):
            histories[mode] = VisualHistory()
    errors, relative_errors = [], []
    for i in range(count):
        selected = {}
        for mode, history in histories.items():
            # Payload-free frames exercise the real retention and selection logic.
            current = history.capture(None)
            if i == 0:
                history.set_anchor(current)
            if i >= 5 and (i % stride == 0 or i == count - 1):
                chosen = history.select(current, 4)
                if len(chosen) != 5 or chosen[0] is not history.anchor:
                    raise RuntimeError('Expected one persistent anchor and four observations')
                selected[mode] = np.array([item.frame_id for item in chosen[1:]])
        if selected:
            diff = np.abs(selected['bounded'] - selected['uniform'])
            errors.extend(diff.tolist())
            relative_errors.extend((diff / i).tolist())
    output = {'frames': count, 'rgb_size': [width, height], 'sample_every': stride,
              'anchor_frame_id': 0, 'compared_timestamps': len(errors),
              'p95_absolute_shift_frames': float(np.percentile(errors, 95)),
              'p95_shift_fraction_of_elapsed_frames': float(np.percentile(relative_errors, 95))}
    for mode, history in histories.items():
        retained = {item.frame_id for item in (*history._recent, *history._archive, history.anchor)}
        output[mode] = {'frames_at_end': len(retained),
                        'estimated_rgb_bytes_at_end': len(retained) * width * height * 3}
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=int, default=10000)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    text = json.dumps(probe(args.frames), indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + '\n', encoding='utf-8')
    print(text)
