"""Episode-local common random numbers for a single navigation stream.

Keep the random input to the ODE fixed while changing the visual condition.
No action, waypoint or language state is reused as a trajectory query.
"""
import torch


class TrajectoryNoise:
    MODES = ('independent', 'shared', 'antithetic', 'shared_antithetic')

    def __init__(self, mode):
        if mode not in self.MODES:
            raise ValueError(f'Unknown trajectory noise mode: {mode}')
        self.mode = mode
        self.reset()

    def reset(self):
        self._noise = None

    def draw(self, shape, *, device, dtype, generator=None):
        if len(shape) != 3 or min(shape) < 1 or not dtype.is_floating_point:
            raise ValueError('Expected a positive [samples, horizon, channels] floating point shape')
        paired = self.mode in ('antithetic', 'shared_antithetic')
        if paired and shape[0] % 2:
            raise ValueError('Antithetic sampling requires an even number of trajectories')
        if self._noise is not None:
            if (tuple(shape) != self._noise.shape or self._noise.dtype != dtype
                    or self._noise.device != torch.device(device)):
                raise ValueError('Reset common noise when changing the sampling configuration')
            return self._noise.clone()
        # Draw the same full tensor in every arm so that the first half is matched,
        # including on CUDA where the normal sampler can depend on launch shape.
        z = torch.randn(shape, generator=generator, device=device, dtype=dtype)
        if paired:
            first, second = z.chunk(2)
            second.copy_(-first)
        if self.mode in ('shared', 'shared_antithetic'):
            self._noise = z.clone()
        return z
