import pytest
import torch

from internnav.model.utils.step_progress import design, trajectory, width
from internnav.model.utils.temporal_progress import (
    MODES, TemporalProgress, TemporalTracker, advance, choose,
)
from scripts.train.fit_temporal_progress import forward, pack

STEPS = ['Walk to the door.', 'Walk to the sink.', 'Walk down the hall.']
LENGTHS = {'move': 2.}


def test_transport_and_median():
    p = torch.tensor([[1., 0., 0.], [.3, .5, .2]])
    q = advance(p, torch.tensor([[.4, .7, 0.], [.5, .5, 0.]]))
    torch.testing.assert_close(q, torch.tensor([[.6, .4, 0.], [.15, .4, .45]]))
    assert choose(q).tolist() == [0, 2]
    assert choose(q, median=True).tolist() == [0, 1]
    assert int(choose(torch.tensor([.5, .5]), median=True)) == 0


@pytest.mark.parametrize('mode', MODES)
def test_future_frames_and_padding_do_not_change_predictions(mode):
    torch.manual_seed(42)
    a, b = torch.randn(2, 32, 4, width('history')), torch.tensor([1, 3])
    model = TemporalProgress(mode).eval()
    scores, _ = model(a, b)
    assert (scores[0, :, 0] == 1.).all() and scores[:, :, 3].count_nonzero() == 0
    torch.testing.assert_close(scores.sum(-1), torch.ones((2, 32)))
    first, state = model(a[:, :11], b)
    latter, _ = model(a[:, 11:], b, state)
    torch.testing.assert_close(torch.cat([first, latter], dim=1), scores)
    a[:, 11:] = -100
    a[:, :, 3] += 1.e5
    altered, _ = model(a, b)
    torch.testing.assert_close(altered[:, :11], first)
    if mode == 'chain':
        assert (scores[:, 0, 0] == 1.).all()
        assert (choose(scores, median=True).diff() >= 0).all()


@pytest.mark.parametrize('mode', MODES)
def test_online_odometry_and_unchanged_pose(mode):
    torch.manual_seed(9)
    net = TemporalProgress(mode).eval()
    tracker = TemporalTracker([net], mode, LENGTHS)
    poses = [(j*.1, j*.04, j*.3) for j in range(7)]
    with pytest.raises(ValueError):
        tracker.update(poses[0])
    tracker.reset(STEPS)
    outputs = []
    for pose in poses:
        result = tracker.update(pose)
        assert tracker.update(pose) == result
        outputs.append(result['probabilities'])
    x = design(STEPS, trajectory(poses), LENGTHS, 'history')
    expected, _ = net(x[None], torch.tensor([len(STEPS)]))
    torch.testing.assert_close(torch.tensor(outputs), expected[0])
    tracker.reset(STEPS[:1])
    assert tracker.update(poses[1])['probabilities'] == [1.]


@pytest.mark.parametrize('mode', MODES)
def test_objective_preserves_route_weights_and_gradients(mode):
    x = torch.randn(9, 3, width('history'))
    y = torch.arange(9)//3
    batch = pack([('a', x, y, .5), ('a', x[:5], y[:5], .5), ('b', x[:3, :1], y[:3], 1.)])
    net = TemporalProgress(mode)
    loss, correct, weight = forward(net, batch)
    assert float(weight) == pytest.approx(2.)
    assert 0 < correct <= weight and float(loss.detach()) > 0.
    (loss/weight).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
