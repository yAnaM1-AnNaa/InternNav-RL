"""The distributed policy must honor the same query order and noise controls as HTTP."""
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from internnav.model.basemodel.internvla_n1.navigation_options import configure_navigation


@pytest.fixture
def policy(monkeypatch):
    for key in ('QUERY_ORDER', 'ANSWER_CACHE', 'S1_EULER_STEPS', 'S1_NOISE', 'VECTORIZED_VISION'):
        monkeypatch.delenv('INTERNVL_' + key, raising=False)
    return SimpleNamespace(model=Mock(), _planning_memory=None)


def test_navigation_defaults_and_validation(policy, monkeypatch):
    configure_navigation(policy)
    assert policy.query_order == 'prefill' and policy.reuse_answer_cache
    assert policy.s1_steps == 10 and policy.s1_noise.mode == 'independent'
    for key, value in [('QUERY_ORDER', 'bad'), ('S1_EULER_STEPS', '0'), ('S1_EULER_STEPS', '101'),
                       ('S1_NOISE', 'none')]:
        with monkeypatch.context() as scope:
            scope.setenv('INTERNVL_' + key, value)
            with pytest.raises(ValueError):
                configure_navigation(policy)
    policy._planning_memory = object()
    monkeypatch.setenv('INTERNVL_QUERY_ORDER', 'answer_first')
    with pytest.raises(ValueError, match='incompatible'):
        configure_navigation(policy)


def test_distributed_uses_runtime_options_for_both_systems_and_resets_noise(policy, monkeypatch):
    from internnav.model.basemodel.internvla_n1.internvla_n1_policy import InternVLAN1Net

    monkeypatch.setenv('INTERNVL_QUERY_ORDER', 'answer_first')
    monkeypatch.setenv('INTERNVL_ANSWER_CACHE', '0')
    monkeypatch.setenv('INTERNVL_S1_EULER_STEPS', '4')
    monkeypatch.setenv('INTERNVL_S1_NOISE', 'shared')
    configure_navigation(policy)

    class Batch(dict):
        input_ids = torch.tensor([[11, 12]])

    policy._history_lock = threading.RLock()
    policy._trajectory_selector = policy._anchor_prefix_cache = None
    policy._visual_history = Mock()
    policy.episode_idx = 0
    policy.processor = Mock()
    policy.processor.tokenizer.decode.return_value = '123 45'
    policy._prepare_s2_inputs = Mock(return_value=Batch())
    output = SimpleNamespace(sequences=torch.tensor([[11, 12, 13]]))
    latent = torch.zeros(1, 4, 3)
    policy.model.generate_with_latents.return_value = output, latent
    result = InternVLAN1Net.s2_step(policy, None, None, None, 'Go straight.', None)
    assert result.output_latent is latent
    options = policy.model.generate_with_latents.call_args.kwargs
    assert options['answer_first'] and not options['reuse_answer_cache']

    policy.continuous_traj = True
    policy.model.generate_traj.return_value = torch.ones(2, 32, 3)
    InternVLAN1Net.s1_step_latent(policy, None, None, latent)
    options = policy.model.generate_traj.call_args.kwargs
    assert options['trajectory_noise'] is policy.s1_noise and options['num_inference_steps'] == 4

    policy.s1_noise.draw((2, 32, 3), device='cpu', dtype=torch.float32)
    assert policy.s1_noise._noise is not None
    InternVLAN1Net.reset(policy, preserve_memory=True)
    assert policy.s1_noise._noise is None
    policy._visual_history.subtask_boundary.assert_called_once()
