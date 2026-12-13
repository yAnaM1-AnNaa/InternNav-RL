"""Export immutable standalone stream weights from the selected four-scene regression models."""
import argparse
from pathlib import Path

from internnav.model.utils.stream_correction import FORMAT, StreamCorrection
from internnav.model.utils.trajectory_selection import TrajectorySelector
from scripts.eval.analyze_executed_motion import BALANCED_SHA, MODEL_SHA, calibrated_weights, frozen_weights
from scripts.eval.route_panel import write_once
from scripts.eval.run_interactive import fingerprint


def export(root, balanced=False):
    settings = Path(__file__).with_name('configs')/'nextdit_center.json'
    center = TrajectorySelector.from_file(settings, 'cpu')
    models = frozen_weights(root)
    if balanced:
        models['balanced'] = calibrated_weights(root)
    for name, model in models.items():
        dest = root/'motion/lateral'/('stream_'+name+'.json')
        document = dict(format=FORMAT, model=model, dev_sha256=MODEL_SHA)
        if name == 'balanced':
            document['calibration_sha256'] = BALANCED_SHA
        write_once(dest, document)
        StreamCorrection.load(dest, center)
        print('EXPORTED', name, dest.stat().st_size, fingerprint(dest))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--balanced', action='store_true')
    args = parser.parse_args()
    export(args.root, args.balanced)
