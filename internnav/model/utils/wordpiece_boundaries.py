"""Whole-instruction, CPU WordPiece gap classification with optional Q/V LoRA."""

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from .context_boundaries import decode, token_rows
from .instruction_spans import JOINERS, WORD, partition

FORMAT = 'internnav-minilm-segments-v1'
REVISION = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
BASE = {
    'model.safetensors': '53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db',
    'config.json': '953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41',
    'special_tokens_map.json': '303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3',
    'tokenizer_config.json': 'acb92769e8195aabd29b7b2137a9e6d6e25c476a4f15aa4355c233426c61576b',
    'vocab.txt': '07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3',
    'tokenizer.json': 'be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037',
}
METHODS = ('frozen', 'lora', 'full')


def verify_base(root, *, tokenizer_only=False):
    for file, expected in BASE.items():
        if tokenizer_only and file == 'model.safetensors':
            continue
        if hashlib.sha256((Path(root)/file).read_bytes()).hexdigest() != expected:
            raise ValueError('Unexpected encoder file '+file)


def load_tokenizer(root):
    from transformers import BertTokenizerFast
    verify_base(root, tokenizer_only=True)
    return BertTokenizerFast.from_pretrained(root, local_files_only=True)


def load_encoder(root):
    from transformers import BertModel
    verify_base(root)
    model, info = BertModel.from_pretrained(root, local_files_only=True, use_safetensors=True,
                                           add_pooling_layer=False, output_loading_info=True)
    ignored = {'pooler.dense.weight', 'pooler.dense.bias', 'embeddings.position_ids'}
    if (info['missing_keys'] or set(info['unexpected_keys'])-ignored or info['mismatched_keys']
            or info['error_msgs'] or model.config.num_hidden_layers != 6 or model.config.hidden_size != 384):
        raise ValueError(f'Incompatible encoder state {info}')
    return model.eval()


@dataclass(frozen=True)
class Tokens:
    ids: torch.Tensor
    neighbors: torch.Tensor
    cues: torch.Tensor


def align(text, ids, offsets):
    words = [m for m in WORD.finditer(text) if m[0].casefold() not in JOINERS]
    if not words or len(ids) != len(offsets) or len(ids) > 512:
        raise ValueError('No content, unaligned tokenizer or sequence exceeding 512 pieces')
    positions = [(i, a, b) for i, (a, b) in enumerate(offsets) if b > a]
    mapping = []
    for word in words:
        indices = [i for i, a, b in positions if b > word.start() and a < word.end()]
        if not indices or (mapping and indices[0] <= mapping[-1][1]):
            raise ValueError('Cannot align a complete content word')
        mapping.append((indices[0], indices[-1]))
    neighbors = [[a[1], b[0]] for a, b in zip(mapping, mapping[1:])]
    cues = [row[3:] for row in token_rows(text)[1:]]
    return Tokens(torch.tensor(ids), torch.tensor(neighbors, dtype=torch.long).reshape(-1, 2),
                  torch.tensor(cues, dtype=torch.float32).reshape(-1, 5))


def tokenize(tokenizer, texts):
    if not texts:
        raise ValueError('Empty input')
    tokens = tokenizer(texts, return_offsets_mapping=True, truncation=False, padding=False,
                       return_attention_mask=False, return_token_type_ids=False)
    return [align(s, ids, offsets) for s, ids, offsets in zip(
        texts, tokens['input_ids'], tokens['offset_mapping'], strict=True)]


class LowRankProjection(nn.Module):
    """An initially zero delta. A maps the input down and B maps it back to the output."""

    def __init__(self, linear, rank=8, alpha=16):
        super().__init__()
        self.base = linear.requires_grad_(False)
        self.A = nn.Parameter(torch.empty(linear.in_features, rank))
        self.B = nn.Parameter(torch.zeros(rank, linear.out_features))
        nn.init.kaiming_uniform_(self.A.T, a=math.sqrt(5))
        self.scale = alpha/rank
        self.dropout = nn.Dropout(.05)

    def forward(self, x):
        return self.base(x) + ((self.dropout(x) @ self.A) @ self.B)*self.scale


class WordPieceTagger(nn.Module):
    def __init__(self, encoder, method):
        super().__init__()
        if method not in METHODS:
            raise ValueError('Unknown encoder adaptation')
        self.method = method
        self.encoder = encoder.requires_grad_(method == 'full')
        width = 2*encoder.config.hidden_size+5
        # Initialize the same head before any of the optional projections.
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128), nn.GELU(), nn.Dropout(.2),
                                  nn.Linear(128, 1))
        if method == 'lora':
            for block in encoder.encoder.layer:
                attention = block.attention.self
                attention.query = LowRankProjection(attention.query)
                attention.value = LowRankProjection(attention.value)
        self.eval()

    def train(self, mode=True):
        super().train(mode)
        # All treatments use a deterministic backbone. Only newly added parameters use dropout.
        self.encoder.eval()
        if self.method == 'lora':
            for layer in self.encoder.modules():
                if isinstance(layer, LowRankProjection):
                    layer.dropout.train(mode)
        return self

    def vectors(self, inputs):
        ids = pad_sequence([row.ids for row in inputs], batch_first=True, padding_value=0)
        mask = torch.arange(ids.shape[1])[None, :] < torch.tensor([len(row.ids) for row in inputs])[:, None]
        states = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        result = []
        width = 2*self.encoder.config.hidden_size
        for i, ex in enumerate(inputs):
            pair = states[i, ex.neighbors].reshape(-1, width)
            result.append(torch.cat((pair, ex.cues), dim=-1))
        return result

    def forward(self, batch):
        vectors = batch if isinstance(batch[0], torch.Tensor) else self.vectors(batch)
        return self.head(torch.cat(vectors)).squeeze(-1)

    def trainable(self):
        return {k: v for k, v in self.named_parameters() if v.requires_grad}

    def restore(self, state):
        current = self.trainable()
        if state.keys() != current.keys() or any(v.shape != state[k].shape for k, v in current.items()):
            raise ValueError('Missing or incompatible trainable parameters')
        with torch.no_grad():
            for key, value in current.items():
                value.copy_(state[key])


class EncoderSegmenter:
    def __init__(self, models, tokenizer, threshold):
        if not models or not 0 < threshold < 1:
            raise ValueError('Invalid encoder ensemble')
        self.models = [m.eval() for m in models]
        self.tokenizer = tokenizer
        self.threshold = threshold

    @classmethod
    def load(cls, base, checkpoint):
        obj = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if obj['format'] != FORMAT or obj['revision'] != REVISION or obj['base'] != BASE:
            raise ValueError('Wrong MiniLM model or format')
        models = []
        for state in obj['states']:
            model = WordPieceTagger(load_encoder(base), obj['method'])
            model.restore(state)
            models.append(model)
        return cls(models, load_tokenizer(base), obj['threshold'])

    @torch.inference_mode()
    def scores(self, texts):
        examples = tokenize(self.tokenizer, texts)
        probability = torch.stack([net(examples).sigmoid() for net in self.models]).mean(0)
        return [p.tolist() for p in probability.split([len(ex.cues) for ex in examples])]

    def __call__(self, text):
        values, = self.scores([text])
        cuts = decode(values, self.threshold)
        return dict(cuts=cuts, spans=partition(text, cuts), probabilities=values)
