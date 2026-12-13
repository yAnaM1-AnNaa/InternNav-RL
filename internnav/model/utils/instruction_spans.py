"""Split a navigation instruction without deleting or generating any of its words.

Inference uses a small exported linear classifier and optionally one LoRA
outline. This module imports only the Python standard library.
"""
import json
import math
import re
from pathlib import Path

WORD = re.compile(r'[^\W_]+')
JOINERS = {'and', 'then', 'again'}
END = {'stop', 'wait', 'stand', 'halt', 'pause', 'remain', 'stay'}
BEFORE_VERBS = {'go', 'walk', 'turn', 'enter', 'exit', 'take', 'pass', 'continue',
                'move', 'make', 'head', 'cross', 'follow', 'leave', 'stop', 'wait'}


def words(text):
    return [s for s in WORD.findall(text.casefold()) if s not in JOINERS]


def stem(word):
    # Cheap equivalence for common changes introduced in the aligned labels.
    if len(word) > 4 and word.endswith('ies'):
        return word[:-3] + 'y'
    if len(word) > 4 and word.endswith('ing'):
        return word[:-3]
    if len(word) > 3 and word.endswith('s') and not word.endswith('ss'):
        return word[:-1]
    return word


def project(text, steps):
    """Monotone edit alignment, then take the first matched content token in each later step.

    A missing projection remains a separate unmatched boundary. It cannot disappear from
    either denominator, or match a similarly unprojectable position in another list.
    """
    source = words(text)
    seq = [(s, i) for i, step in enumerate(steps) for s in words(step)]
    n = len(source)
    dp = [list(range(0, (n+1)*4, 4))]
    src = [stem(s) for s in source]
    for i, (s, _) in enumerate(seq, 1):
        prev = dp[-1]
        new = [i*4]
        w = stem(s)
        for j, a in enumerate(src, 1):
            cost = 0 if s == source[j-1] else 1 if w == a else 6
            new.append(min(prev[j-1]+cost, prev[j]+4, new[j-1]+4))
        dp.append(new)
    i, j = len(seq), n
    first = [None]*len(steps)
    while i and j:
        token, part = seq[i-1]
        cost = 0 if token == source[j-1] else 1 if stem(token) == src[j-1] else 6
        if dp[i][j] == dp[i-1][j-1] + cost:
            if cost < 4:
                first[part] = j-1
            i, j = i-1, j-1
        elif dp[i][j] == dp[i][j-1] + 4:
            j -= 1
        else:
            i -= 1
    return [k if k and k > 0 else None for k in first[1:]]


def features(text):
    tokens = [m for m in WORD.finditer(text) if m[0].casefold() not in JOINERS]
    lower = [t[0].casefold() for t in tokens]
    for j in range(1, len(tokens)):
        fragment = text[tokens[j-1].end():tokens[j].start()].casefold()
        gap = ' '.join(re.findall(r'[.,;!?]|\w+', fragment))
        token = lower[j]
        out = {f'word{offset}': lower[j+offset] if 0 <= j+offset < len(tokens) else '#'
               for offset in range(-2, 3)}
        out.update(previous_pair=lower[j-1]+'|'+token, start_pair=token+'|'+out['word1'],
                   gap=gap, gap_word=gap+'|'+token, capital=tokens[j][0][0].isupper(),
                   punct=bool(re.search('[.!?]', fragment)), position=j/len(tokens),
                   before_verb=token in BEFORE_VERBS)
        yield out


def attach_end_verbs(text, cuts):
    """Keep a terminal verb with the phrase that immediately follows it across a proposed cut."""
    tokens = [t for t in WORD.finditer(text) if t[0].casefold() not in JOINERS]
    result = []
    for i in cuts:
        previous = result[-1] if result else 0
        if type(i) is not int or not previous < i < len(tokens):
            raise ValueError('Invalid source boundary')
        if (i > previous + 1 and tokens[i-1][0].casefold() in END and
                not text[tokens[i-1].end():tokens[i].start()].strip()):
            i -= 1
        result.append(i)
    return result


def partition(text, cuts):
    """Return half-open Python string offsets. Even spaces belong to exactly one span."""
    tokens = list(WORD.finditer(text))
    content = [i for i, token in enumerate(tokens) if token[0].casefold() not in JOINERS]
    points = [0]
    previous = 0
    for index in cuts:
        if type(index) is not int or not previous < index < len(content):
            raise ValueError('Expected ordered, distinct internal word boundaries')
        previous = index
        # Keep connecting words with the following action, e.g. "and then turn left".
        first = content[index-1]+1
        points.append(tokens[first].start())
    points.append(len(text))
    return [dict(start=a, end=b, text=text[a:b]) for a, b in zip(points, points[1:])]


class BoundaryModel:
    """Apply optional outline votes in log-odds space and keep up to five internal boundaries."""
    FORMAT = 'internnav-word-boundaries-v1'

    def __init__(self, data):
        if not isinstance(data, dict) or data.get('format') != self.FORMAT:
            raise ValueError('Unexpected word boundary model format')
        self.params = data.get('weights')
        self.intercept = data.get('intercept')
        threshold = data.get('threshold')
        if (not isinstance(self.params, dict) or
                any(type(x) not in (float, int) or not math.isfinite(x)
                    for x in [self.intercept, threshold, *self.params.values()]) or not 0 < threshold < 1):
            raise ValueError('Expected finite coefficients and a probability threshold')
        self.cutoff = math.log(threshold/(1.-threshold))

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_bytes()))

    def log_odds(self, features_i):
        total = self.intercept
        for key, value in features_i.items():
            if isinstance(value, str):
                key, value = key + '=' + value, 1.
            total += self.params.get(key, 0.) * value
        return total

    def __call__(self, text, outline=None, *, attach_end=False):
        if (not isinstance(text, str) or not 1 <= len(text) <= 1000 or '<|' in text or
                not WORD.search(text) or any(not c.isprintable() and c not in '\r\n\t' for c in text)):
            raise ValueError('Expected a navigation instruction of up to 1000 characters')
        votes = None
        if (isinstance(outline, list) and 1 <= len(outline) <= 6 and
                all(isinstance(s, str) and 0 < len(s) <= 180 and s.isprintable() and WORD.search(s)
                    for s in outline)):
            projected = project(text, outline)
            if None not in projected:
                votes = set(projected)
        candidates = []
        for i, values in enumerate(features(text), 1):
            score = self.log_odds(values)
            if votes is not None:
                score += math.log(2) if i in votes else -math.log(2)
            if score >= self.cutoff:
                candidates.append((-score, i))
        cuts = sorted(i for _, i in sorted(candidates)[:5])
        if attach_end:
            cuts = attach_end_verbs(text, cuts)
        return dict(used_outline=votes is not None, cuts=cuts, spans=partition(text, cuts))
