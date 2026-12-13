"""Augment the original motion gate without modifying its coefficients or its code."""


class JointGate:
    """Issue a stop on the first positive rule. Use only information already held by the gate."""

    def __init__(self, learned):
        if learned.spec != 'history' or learned.key != 'gain' or learned.threshold != .15:
            raise ValueError('Expected the frozen 0.15 history gate')
        self.model = learned

    def after(self, action, moved_m, collided):
        self.model.after(action, moved_m, collided)

    def decide(self):
        base = self.model.decide()
        spin = self.model.meters[-1] >= 2.-1.e-5 and self.model.spin >= 24
        return dict(base, history_stop=base['stop'], spin_stop=spin, stop=base['stop'] or spin)


class JointStop:
    """Wrap StopBeforeQuery. Both rules are evaluated before querying the base navigation policy."""

    def __init__(self, wrapped):
        self.wrapped = wrapped
        self.needs_rgb = wrapped.needs_rgb

    def reset(self, text, seed, *, guide=''):
        self.wrapped.reset(text, seed, guide=guide)
        self.wrapped.gate = JointGate(self.wrapped.gate)

    @property
    def nav(self):
        return self.wrapped.nav

    @property
    def cut(self):
        return self.wrapped.cut

    @property
    def base(self):
        return self.wrapped.base

    def act(self, obs, down_view):
        return self.wrapped.act(obs, down_view)
