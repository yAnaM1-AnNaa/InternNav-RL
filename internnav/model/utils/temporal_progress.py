"""Causal, constant-state tracking of a fixed list of sub-instructions."""
import torch
from torch import nn

from .step_progress import Odometry, design, width

FORMAT = 'internnav-temporal-v1'
MODES = ('recurrent', 'chain')


def choose(probabilities, *, median=False):
    if median:
        return (probabilities.cumsum(-1) < .5).sum(-1).clamp_max(probabilities.shape[-1]-1)
    return probabilities.argmax(-1)


def advance(previous, rates):
    """A state may retain mass or pass it to its immediate successor."""
    passing = previous*rates
    return previous-passing+torch.nn.functional.pad(passing[:, :-1], (1, 0))


class TemporalProgress(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError('Invalid temporal estimator')
        self.mode = mode
        self.project = nn.Sequential(nn.Linear(width('history'), 32), nn.GELU(), nn.Dropout(.1))
        self.rnn = nn.GRU(32, 24, batch_first=True)
        self.out = nn.Linear(24, 1)

    def forward(self, x, counts, state=None):
        """Batch x time x candidates x features. Padding is allowed only on the right."""
        batch, length, size, _ = x.shape
        if length < 1 or counts.shape != (batch,) or counts.min() < 1 or counts.max() > size:
            raise ValueError('Empty sequence or invalid candidate count')
        hidden, prior = (None, None) if state is None else state
        encoded = self.project(x).transpose(1, 2).reshape(batch*size, length, 32)
        values, hidden = self.rnn(encoded, hidden)
        logits = self.out(values).reshape(batch, size, length).transpose(1, 2)
        indices = torch.arange(size, device=x.device)[None, None, :]
        end = counts[:, None, None]
        if self.mode == 'recurrent':
            p = logits.masked_fill(indices >= end, -torch.inf).softmax(-1)
            return p, (hidden, None)
        rates = (logits-3.2).sigmoid().masked_fill(indices+1 >= end, 0.)
        start, path = 0, []
        if prior is None:
            prior = x.new_zeros(batch, size)
            prior[:, 0] = 1.
            path.append(prior)
            start = 1
        for t in range(start, length):
            prior = advance(prior, rates[:, t])
            path.append(prior)
        return torch.stack(path, dim=1), (hidden, prior)


class TemporalTracker:
    """A command list stays fixed until reset. The tracker cannot stop navigation."""
    def __init__(self, models, mode, lengths):
        if mode not in MODES or not models or any(m.mode != mode for m in models):
            raise ValueError('Incompatible temporal models')
        self.mode = mode
        self.models = [m.eval() for m in models]
        self.lengths = dict(lengths)
        self.steps = None

    @classmethod
    def load(cls, file):
        data = torch.load(file, map_location='cpu', weights_only=True)
        if data['format'] != FORMAT:
            raise ValueError('Wrong tracker format')
        nets = []
        for state in data['states']:
            net = TemporalProgress(data['mode'])
            net.load_state_dict(state)
            nets.append(net)
        return cls(nets, data['mode'], data['lengths'])

    def reset(self, steps):
        self.steps = tuple(steps)
        self.counts = torch.tensor([len(steps)])
        self.odometry = Odometry()
        self.states = [None]*len(self.models)
        self.last = None
        self.output = None

    @torch.inference_mode()
    def update(self, pose):
        if self.steps is None:
            raise ValueError('Initialize a tracker with a list of steps')
        current = tuple(map(float, pose))
        if current != self.last:
            observed = self.odometry.push(current)
            x = design(self.steps, [observed], self.lengths, 'history')[None]
            posterior = []
            for i, model in enumerate(self.models):
                values, self.states[i] = model(x, self.counts, self.states[i])
                posterior.append(values[0, 0])
            self.output = torch.stack(posterior).mean(0)
            self.last = current
        return dict(index=int(choose(self.output, median=self.mode == 'chain')),
                    probabilities=self.output.tolist(), meters=self.odometry.meters)
