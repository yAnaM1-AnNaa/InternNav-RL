import pytest
import torch

from internnav.model.basemodel.internvla_n1.trajectory_noise import TrajectoryNoise


def draw(engine, seed=0, n=32):
    return engine.draw((n, 32, 3), device='cpu', dtype=torch.float32, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize('mode', TrajectoryNoise.MODES)
def test_matched_common_random_numbers(mode):
    engine = TrajectoryNoise(mode)
    first = draw(engine)
    expected = torch.randn((32, 32, 3), generator=torch.Generator().manual_seed(0))
    assert torch.equal(first[:16], expected[:16])
    assert torch.equal(first[16:], -first[:16] if 'antithetic' in mode else expected[16:])
    initial = first.clone()
    first.mul_(0)
    assert torch.equal(draw(engine, 100), initial) == mode.startswith('shared')
    engine.reset()
    assert not torch.equal(draw(engine, 100), initial)


def test_protocol_shape_changes_require_explicit_reset():
    engine = TrajectoryNoise('shared_antithetic')
    draw(engine)
    with pytest.raises(ValueError, match='Reset'):
        draw(engine, n=16)
    engine.reset()
    with pytest.raises(ValueError, match='even'):
        draw(engine, n=15)
    with pytest.raises(ValueError, match='Unknown'):
        TrajectoryNoise('unsupported')
