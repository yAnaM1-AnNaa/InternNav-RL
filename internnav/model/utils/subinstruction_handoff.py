import os


class SubinstructionHandoff:
    """Choose the recurrent state passed across subinstruction boundaries."""

    def __init__(self, mode=None):
        if mode is None:
            mode = os.getenv('INTERNVL_SUBINSTRUCTION_HANDOFF', 'current')
        if mode not in ('current', 'last_coordinate', 'learned'):
            raise ValueError('INTERNVL_SUBINSTRUCTION_HANDOFF must be current, last_coordinate, or learned')
        self.mode = mode
        self._last_coordinate_latents = None

    def record_coordinate(self, latents):
        if self.mode == 'last_coordinate':
            self._last_coordinate_latents = latents

    def reset(self, current_latents, *, preserve_memory):
        last_coordinate_latents = self._last_coordinate_latents
        self._last_coordinate_latents = None
        if not preserve_memory or self.mode == 'learned':
            return None
        if self.mode == 'last_coordinate':
            return last_coordinate_latents
        return current_latents
