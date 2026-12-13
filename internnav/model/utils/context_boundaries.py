"""Learn word boundaries while retaining every character of the original instruction."""

import math
from collections import Counter

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

from .instruction_spans import WORD, JOINERS, features, partition

FORMAT = 'internnav-gap-tagger-v1'
VOCABS = ('word', 'gap', 'suffix')
PAD, UNK = 0, 1


def token_rows(text):
    """Represent each content word with the punctuation and connectors preceding it."""
    words = [token for token in WORD.finditer(text) if token[0].casefold() not in JOINERS]
    if not words:
        raise ValueError('Expected a navigation instruction with content words')
    first = dict(gap='<start>', position=0., capital=words[0][0][0].isupper(),
                 punct=False, before_verb=False)
    rows = []
    for token, info in zip(words, [first, *features(text)], strict=True):
        word = token[0].casefold()
        rows.append((word, info['gap'], word[-3:], float(info['capital']), float(info['punct']),
                     float(info['before_verb']), info['position'], float(token[0].isnumeric())))
    return rows


def build_vocab(texts):
    counts = [Counter() for _ in VOCABS]
    for text in texts:
        for row in token_rows(text):
            for i, counter in enumerate(counts):
                counter[row[i]] += 1
    tables = {}
    for key, counter in zip(VOCABS, counts, strict=True):
        tokens = sorted(k for k, n in counter.items() if n >= 2 or key == 'gap')
        tables[key] = {token: i for i, token in enumerate(tokens, start=2)}
    return tables


def encode(text, tables):
    rows = token_rows(text)
    ids = [[tables[name].get(word, UNK) for name, word in zip(VOCABS, row[:3], strict=True)] for row in rows]
    return torch.tensor(ids, dtype=torch.long), torch.tensor([r[3:] for r in rows], dtype=torch.float32)


def padded(examples):
    if not examples:
        raise ValueError('Cannot pad an empty batch')
    ids, numeric = zip(*examples, strict=True)
    lengths = torch.tensor([len(x) for x in ids], dtype=torch.long)
    return pad_sequence(ids, batch_first=True), pad_sequence(numeric, batch_first=True), lengths


class GapTagger(nn.Module):
    """One logit per internal gap. Both encoders use the same lexical inputs."""

    def __init__(self, tables, kind, width=64):
        super().__init__()
        self.kind = kind
        self.embeddings = nn.ModuleList(
            nn.Embedding(len(tables[name])+2, dim, padding_idx=PAD)
            for name, dim in zip(VOCABS, (64, 16, 12), strict=True)
        )
        self.dropout = nn.Dropout(.2)
        if kind == 'context':
            self.encoder = nn.GRU(97, width, batch_first=True, bidirectional=True)
        elif kind == 'local':
            self.encoder = nn.Conv1d(97, width*2, 5, padding=2)
        else:
            raise ValueError('Expected local or context')
        # Predict just before the word at the current position.
        self.output = nn.Sequential(nn.Linear(width*2, width), nn.GELU(), nn.Dropout(.2), nn.Linear(width, 1))

    def forward(self, ids, numeric, lengths):
        if self.training:
            # Simulate an unseen word. Preserve the known gap and morphology.
            word = ids[..., 0]
            drop = (torch.rand(word.shape, device=word.device) < .05) & (word != PAD)
            ids = ids.clone()
            ids[..., 0] = word.masked_fill(drop, UNK)
        embedded = [layer(ids[..., i]) for i, layer in enumerate(self.embeddings)]
        x = torch.cat([self.dropout(torch.cat(embedded, dim=-1)), numeric], dim=-1)
        if self.kind == 'context':
            packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
            output, _ = self.encoder(packed)
            encoded, _ = pad_packed_sequence(output, batch_first=True, total_length=x.shape[1])
        else:
            encoded = self.encoder(x.transpose(1, 2)).transpose(1, 2)
        return self.output(encoded).squeeze(-1)[:, 1:]


def decode(values, threshold, limit=5):
    if not 0 < threshold < 1 or any(not 0 <= p <= 1 for p in values):
        raise ValueError('Expected finite probabilities and an internal threshold')
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ValueError('Invalid cut limit')
    hits = [i for i, p in enumerate(values) if p >= threshold]
    order = sorted(hits, key=lambda i: (-values[i], i))
    return sorted(i+1 for i in order[:limit])


class ContextSegmenter:
    """Use frozen taggers on CPU with a single development-selected threshold."""

    def __init__(self, models, tables, threshold):
        if not models or not math.isfinite(threshold) or not 0 < threshold < 1:
            raise ValueError('Missing model or invalid threshold')
        self.models = [model.eval() for model in models]
        self.tables = tables
        self.threshold = threshold

    @classmethod
    def load(cls, file):
        record = torch.load(file, map_location='cpu', weights_only=True)
        if record['format'] != FORMAT:
            raise ValueError('Unexpected context segmenter format')
        models = []
        for state in record['states']:
            net = GapTagger(record['tables'], record['kind'])
            net.load_state_dict(state, strict=True)
            models.append(net)
        return cls(models, record['tables'], record['threshold'])

    @torch.inference_mode()
    def scores(self, texts):
        batch = padded([encode(text, self.tables) for text in texts])
        probs = torch.stack([net(*batch).sigmoid() for net in self.models]).mean(0)
        return [p[:n-1].tolist() for p, n in zip(probs, batch[-1].tolist(), strict=True)]

    def __call__(self, text):
        scores, = self.scores([text])
        cuts = decode(scores, self.threshold)
        return dict(cuts=cuts, spans=partition(text, cuts), probabilities=scores)
