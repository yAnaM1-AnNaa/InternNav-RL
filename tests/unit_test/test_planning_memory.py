import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from internnav.model.basemodel.internvla_n1.planning_memory import (
    PlanningMemory, PlanningMemoryAdapter, isaac_planar_pose, segment_features,
)


def test_path_coordinates_and_travel_distance():
    assert isaac_planar_pose(None, None) is None
    half = np.sqrt(0.5)
    assert isaac_planar_pose([5, 6, 2], [half, 0, 0, half]) == pytest.approx([5, 6, np.pi / 2])
    poses = [(5, 6, np.pi / 2), (5, 7, np.pi / 2), (5, 6, -np.pi)]
    features = segment_features(poses)
    assert features[-1] == pytest.approx([0, 0, 1, 0, 2], abs=1e-7)
    assert features[1, 0] > 0
    assert abs(features[1, 1]) < 1e-6


def test_ragged_fifo_retry_async_boundary_and_reset():
    adapter = PlanningMemoryAdapter(32, width=8)
    memory = PlanningMemory(adapter)
    states = torch.randn(1, 4, 32)
    expected_paths, expected_latents = [], []
    for i in range(15):
        if i == 0:
            memory.observe(0, (0, 0, 0))
        memory.observe(i + 1, (i + 1, 0, 0))  # arrived while frame i is being planned
        prefix, path = memory.prepare(i)
        if i:
            torch.testing.assert_close(path, adapter.compact_path([(i - 1, 0, 0), (i, 0, 0)]))
            expected_paths.append(path)
            expected = torch.cat(expected_paths[-4:] + expected_latents[-8:], dim=1)
            torch.testing.assert_close(prefix, expected)
        else:
            assert prefix is path is None
        with pytest.raises(RuntimeError, match='failed'):
            class FailedModel:
                def generate_with_latents(self, **kwargs):
                    raise RuntimeError('failed')
            memory.generate(FailedModel(), i)
        assert len(memory.latents) == min(i, 8)
        memory.commit(i, path, states + i)
        expected_latents.append(adapter.compact_latents(states + i))
    assert len(memory.latents) == 8 and len(memory.paths) == 4
    memory.reset()
    memory.observe(0, None)
    assert memory.prepare(0) == (None, None)


def test_missing_pose_preserves_latent_and_does_not_bridge_gap():
    memory = PlanningMemory(PlanningMemoryAdapter(32))
    memory.observe(0, (0, 0, 0))
    memory.commit(0, None, torch.zeros(1, 4, 32))
    memory.observe(1, None)
    memory.observe(2, (1, 1, 0))
    prefix, path = memory.prepare(2)
    assert prefix.shape == (1, 1, 32) and path is None
    memory.commit(2, path, torch.ones(1, 4, 32))
    memory.observe(3, (1, 2, 0))
    assert memory.prepare(3)[1] is not None


def test_adapter_roundtrip_and_legacy_default(tmp_path, monkeypatch):
    from types import SimpleNamespace
    model = SimpleNamespace(get_n_query=lambda: 4,
                            get_model=lambda: SimpleNamespace(latent_queries=torch.zeros(1, 4, 32)))
    monkeypatch.delenv('INTERNVL_PLANNING_MEMORY_ADAPTER', raising=False)
    assert PlanningMemory.from_environment(model) is None
    adapter = PlanningMemoryAdapter(32, 8)
    path = tmp_path / 'memory.safetensors'
    save_file(adapter.state_dict(), str(path))
    monkeypatch.setenv('INTERNVL_PLANNING_MEMORY_ADAPTER', str(path))
    session = PlanningMemory.from_environment(model)
    states = torch.randn(1, 4, 32)
    torch.testing.assert_close(session.adapter.compact_latents(states), adapter.compact_latents(states))
