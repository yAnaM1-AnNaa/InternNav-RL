from types import SimpleNamespace

import numpy as np
import pytest

from internnav.model.utils.stream_correction import StreamCorrection
from scripts.eval.replay_command_filter import GRIDS
from scripts.eval.verify_stream_correction import check_sequence


def test_export_evaluation_checks_sensor_gaps_empty_plans_and_sources():
    w = np.zeros((21, 4))
    w[14] = .01
    model = dict(features='motion', weights=w)
    wrapper = StreamCorrection(model)
    raw = np.column_stack([np.linspace(0., 3., 33), np.zeros(33)])
    ticks = np.array([0, 1, 2, 5, 6])
    seq = [SimpleNamespace(paths={'center': raw if k != 1 else raw*0.}, pose=np.array([0., 0., tick*.1]),
                           source=int(tick), reset=k in (0, 3),
                           expert={key: np.column_stack((v, v*0.)) for key, v in GRIDS.items()})
           for k, tick in enumerate(ticks)]
    result = check_sequence(seq, ticks, {'example': wrapper}, {'example': model})
    assert result['counts'] == dict(frames=5, empty=1, different_example=1, edited_example=1)
    assert result['support']['expert50'] == 4
    with pytest.raises(ValueError, match='timestamps'):
        check_sequence(seq, ticks[::-1], {'example': wrapper}, {'example': model})
    seq[2].source = int(ticks[2]+1)
    with pytest.raises(ValueError, match='plan time'):
        check_sequence(seq, ticks, {'example': wrapper}, {'example': model})
