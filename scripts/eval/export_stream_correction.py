"""Export immutable standalone stream weights from the selected four-scene regression models."""
import argparse
from pathlib import Path

from internnav.model.utils.stream_correction import FORMAT, StreamCorrection
from internnav.model.utils.trajectory_selection import TrajectorySelector
from scripts.eval.analyze_executed_motion import MODEL_SHA, frozen_weights
from scripts.eval.route_panel import write_once
from scripts.eval.run_interactive import fingerprint


def export(root):
    settings = Path(__file__).with_name('configs')/'nextdit_center.json'
    center = TrajectorySelector.from_file(settings, 'cpu')
    for name, model in frozen_weights(root).items():
        dest = root/'motion/lateral'/('stream_'+name+'.json')
        write_once(dest, dict(format=FORMAT, model=model, dev_sha256=MODEL_SHA))
        StreamCorrection.load(dest, center)
        print('EXPORTED', name, dest.stat().st_size, fingerprint(dest))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    export(parser.parse_args().root)
