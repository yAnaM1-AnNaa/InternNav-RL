"""Shared opt-in N1 runtime options for distributed and HTTP navigation."""
import os

from .trajectory_noise import TrajectoryNoise


def configure_navigation(policy):
    """Configure an already loaded model. Noise is local to this stream, never shared across agents."""
    policy.query_order = os.getenv('INTERNVL_QUERY_ORDER', 'prefill')
    if policy.query_order not in ('prefill', 'answer_first'):
        raise ValueError('INTERNVL_QUERY_ORDER must be prefill or answer_first')
    if policy.query_order == 'answer_first' and policy._planning_memory is not None:
        raise ValueError('The prefill memory adapter is incompatible with answer_first')
    policy.reuse_answer_cache = os.getenv('INTERNVL_ANSWER_CACHE', '1') != '0'
    policy.s1_noise = TrajectoryNoise(os.getenv('INTERNVL_S1_NOISE', 'independent'))
    policy.s1_steps = int(os.getenv('INTERNVL_S1_EULER_STEPS', '10'))
    if not 1 <= policy.s1_steps <= 100:
        raise ValueError('INTERNVL_S1_EULER_STEPS must be between 1 and 100')
    if os.getenv('INTERNVL_VECTORIZED_VISION') == '1':
        from .vision_sdpa import install_vectorized_vision_sdpa
        install_vectorized_vision_sdpa(policy.model)
