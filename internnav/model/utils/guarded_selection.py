"""Exact age-aware retrieval under a lower bound on full-history facility utility."""
from functools import lru_cache
from itertools import combinations

import numpy as np


@lru_cache(maxsize=48)
def subsets(n, take):
    options = np.array(list(combinations(range(n), take)), dtype=np.int32)
    options.flags.writeable = False
    return options


def utilities(weights, scores, fixed, proposals):
    baseline = scores[:, fixed].max(axis=1)
    values = np.maximum(scores[:, proposals[:, 0]], baseline[:, None])
    for j in range(1, proposals.shape[1]):
        np.maximum(values, scores[:, proposals[:, j]], out=values)
    return weights @ values


def guarded_selection(weights, score, aged_weights, aged_score, greedy, pinned):
    """Maximize age utility, then all-history utility, then take the earliest tied set."""
    if (not 1 <= pinned <= len(greedy) <= 5 or len(greedy) != len(set(greedy))
            or score.shape != (len(weights), len(weights)) or aged_score.shape != (len(aged_weights), len(weights))
            or len(weights) > 25):
        raise ValueError('Expected up to 24 visual representatives, an optional anchor and a five-frame budget')
    if pinned == len(greedy):
        return list(greedy)
    fixed = list(greedy[:pinned])
    free = np.array([k for k in range(len(weights)) if k not in fixed], dtype=int)
    offers = free[subsets(len(free), len(greedy)-pinned)]
    # Only scalar scores and indices are enumerated. No image is duplicated.
    w = weights/np.sum(weights)
    bound = float(w @ score[:, greedy].max(axis=1))
    full = utilities(w, score, fixed, offers)
    eligible = np.flatnonzero(full >= bound-1.e-12)
    if not len(eligible):
        raise ValueError('Original greedy solution should be feasible')
    aged = utilities(aged_weights, aged_score, fixed, offers[eligible])
    tied = eligible[aged >= aged.max()-1.e-12]
    best = tied[np.flatnonzero(full[tied] >= full[tied].max()-1.e-12)[0]]
    result = fixed+offers[best].tolist()
    if float(w @ score[:, result].max(axis=1)) < bound-2.e-12:
        raise ValueError('Selection violated full-history score floor')
    return result
