"""Previous-boundary conditional models and exact decoding of complete text partitions."""
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn

from .context_boundaries import GapTagger, encode, padded
from .instruction_spans import partition

FORMAT = 'internnav-previous-cut-v1'
METHODS = ('duration', 'pair')


class PreviousHead(nn.Module):
    """Score all (next word j, preceding start i) pairs. Only i < j is meaningful."""

    def __init__(self, shared, method):
        super().__init__()
        if method not in METHODS:
            raise ValueError('Unknown conditional model')
        self.shared = shared
        self.duration = nn.Parameter(torch.zeros(17))
        self.key = self.query = None
        if method == 'pair':
            self.key = nn.Linear(128, 16, bias=False)
            self.query = nn.Linear(128, 16, bias=False)
            nn.init.zeros_(self.query.weight)

    def forward(self, h):
        positions = torch.arange(h.size(1), device=h.device)
        lag = (positions[:, None]-positions).clamp(0, 16)
        scores = self.shared(h)+self.duration[lag]
        if self.key is not None:
            scores = scores+self.query(h) @ self.key(h).transpose(-2, -1)/4.
        # The shared tagger removes the singleton channel and row zero.
        return scores.unsqueeze(-1)


class PreviousTagger(nn.Module):
    def __init__(self, tables, method):
        super().__init__()
        self.tagger = GapTagger(tables, 'context')
        with torch.random.fork_rng(devices=[]):
            self.tagger.output = PreviousHead(self.tagger.output, method)

    def forward(self, ids, numeric, lengths):
        # Input has n words, output has n-1 possible internal cuts and n-1 possible previous starts.
        return self.tagger(ids, numeric, lengths)[..., :-1]


def teacher(logits, labels):
    """Select a previous state from strictly earlier targets for computing the joint log score."""
    if logits.shape != (*labels.shape, labels.size(1)):
        raise ValueError('One previous-start axis per gap required')
    indices = torch.arange(1, labels.size(1)+1, device=labels.device)
    seen = ((labels == 1).long()*indices).cummax(dim=1).values
    previous = torch.cat((torch.zeros_like(seen[:, :1]), seen[:, :-1]), dim=1)
    return logits.gather(-1, previous.unsqueeze(-1)).squeeze(-1)


def matrix(values):
    p = np.asarray(values, dtype=np.float64)
    if p.ndim != 2 or p.shape[0] != p.shape[1] or not np.all((p >= 0.) & (p <= 1.)):
        raise ValueError('Expected a square conditional probability matrix')
    return p


def marginals(values):
    """Integrate over all earlier cut sequences using their last start as the state."""
    p = matrix(values)
    mass = np.zeros(len(p)+1)
    mass[0] = 1.
    result = []
    for j, row in enumerate(p, 1):
        cut = mass[:j] @ row[:j]
        mass[:j] *= 1.-row[:j]
        mass[j] = cut
        result.append(min(1., float(cut)))
    if abs(mass.sum()-1.) > 1.e-10:
        raise ArithmeticError('Probability mass changed')
    return result


def joint_loss(values, cuts):
    """Reference sequence NLL. Never called by the decoder."""
    p = matrix(values)
    if any(type(i) is not int or not 1 <= i <= len(p) for i in cuts) or sorted(set(cuts)) != list(cuts):
        raise ValueError('Expected unique ordered internal cuts')
    total, i = 0., 0
    for j, row in enumerate(p, 1):
        prob = row[i]
        if j in cuts:
            i = j
        else:
            prob = 1.-prob
        total -= math.log(max(prob, 1.e-15))
    return total


@dataclass(frozen=True)
class Paths:
    scores: tuple
    boundaries: tuple

    def choose(self, threshold, limit=5):
        if not 0 < threshold < 1. or (limit is not None and (type(limit) is not int or limit < 0)):
            raise ValueError('Bad threshold or cut cap')
        n = len(self.scores) if limit is None else min(len(self.scores), limit+1)
        offset = math.log(threshold)-math.log1p(-threshold)
        adjusted = [self.scores[i]-i*offset for i in range(n)]
        best = max(adjusted)
        index = max(j for j, value in enumerate(adjusted) if value >= best-1.e-12)
        return list(self.boundaries[index])


def paths(values):
    """Maximize conditional likelihood separately for each cut count by backward recursion."""
    p = matrix(values)
    n = len(p)
    if n == 0:
        return Paths((0.,), ((),))
    # arcs[j-1, i] covers all skips after start i and the cut at j, excluding earlier gaps.
    skip = np.tril(np.log(np.maximum(1.-p, 1.e-15)))
    cumulative = np.vstack((np.zeros((1, n)), skip.cumsum(axis=0)))
    arcs = np.where(np.tri(n, dtype=bool), cumulative[:-1]+np.log(np.maximum(p, 1.e-15)), -np.inf)
    best = np.r_[cumulative[-1], 0.]
    scores, cuts, pointers = [float(best[0])], [()], []
    for count in range(1, n+1):
        width = n-count+1
        candidates = arcs[:width, :width]+best[1:width+1, None]
        optimum = candidates.max(axis=0)
        pointers.append((candidates >= optimum-1.e-12).argmax(axis=0)+1)
        best = optimum
        scores.append(float(best[0]))
        start, answer = 0, []
        for idx in reversed(pointers):
            start = int(idx[start])
            answer.append(start)
        cuts.append(tuple(answer))
    return Paths(tuple(scores), tuple(cuts))


class PreviousSegmenter:
    def __init__(self, tables, models, threshold):
        if not models or not 0. < threshold < 1.:
            raise ValueError('Missing previous-boundary weights or threshold')
        self.tables, self.threshold = tables, threshold
        self.models = [model.eval() for model in models]

    @classmethod
    def load(cls, path):
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state['format'] != FORMAT:
            raise ValueError('Incompatible conditional checkpoint')
        nets = []
        for weights in state['states']:
            model = PreviousTagger(state['tables'], state['method'])
            model.load_state_dict(weights)
            nets.append(model)
        return cls(state['tables'], nets, state['threshold'])

    @torch.inference_mode()
    def conditional(self, texts):
        inputs = padded([encode(t, self.tables) for t in texts])
        p = torch.stack([model(*inputs).sigmoid() for model in self.models]).mean(0)
        return [row[:n-1, :n-1].numpy().copy() for row, n in zip(p, inputs[2].tolist(), strict=True)]

    def __call__(self, text, *, limit=5):
        p, = self.conditional([text])
        cuts = paths(p).choose(self.threshold, limit)
        return dict(cuts=cuts, spans=partition(text, cuts), probabilities=marginals(p))
