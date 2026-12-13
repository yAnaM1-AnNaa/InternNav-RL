from copy import deepcopy
import hashlib

import pytest
import torch

from internnav.model.utils.action_boundaries import BoundaryModes, FORMAT, LAYERS, RANK, SCALE, merge
from internnav.model.utils.context_boundaries import ContextSegmenter, GapTagger, build_vocab, encode, padded
from scripts.eval.score_action_lora import series, verify_views
from scripts.train.fit_action_lora import frozen_digest, install, snapshot
from scripts.train.fit_context_boundaries import bundle

TEXTS = ['Follow the hallway and take a left.', 'Go around the rug. Stop by the doorway.']


def test_gru_updates_train_only_the_intended_parameters_and_merge_exactly():
    torch.manual_seed(3)
    tables = build_vocab(TEXTS*2)
    base = GapTagger(tables, 'context').eval()
    x = padded([encode(t, tables) for t in TEXTS])
    y = base(*x)
    net = deepcopy(base)
    params = install(net, 'action')
    assert sum(p.numel() for p in params.values()) == 5193
    assert torch.equal(y, net(*x))
    start = frozen_digest(net)
    optimizer = torch.optim.AdamW(params.values(), lr=.002)
    for _ in range(2):
        optimizer.zero_grad()
        net(*x).square().sum().backward()
        optimizer.step()
    assert all(p.grad is not None and torch.count_nonzero(p.grad) > 0 for p in params.values())
    assert frozen_digest(net) == start
    assert torch.equal(base(*x), y)
    assert not torch.equal(net(*x), y)
    assert torch.equal(merge(base, snapshot(net, 'action'))(*x), net(*x))
    assert sum(p.numel() for p in install(deepcopy(base), 'readout').values()) == 8321


def test_clause_mode_is_unchanged_when_action_adapter_is_installed_or_called(tmp_path):
    tables = build_vocab(TEXTS*2)
    net = GapTagger(tables, 'context').eval()
    src, side = tmp_path/'text.pt', tmp_path/'delta.pt'
    bundle(src, tables, 'context', .5, [net.state_dict()])
    original = ContextSegmenter.load(src)
    install(net, 'action')
    delta = snapshot(net, 'action')
    delta['output.3.bias'].add_(1.)
    doc = dict(format=FORMAT, rank=RANK, scale=SCALE, base=hashlib.sha256(src.read_bytes()).hexdigest(),
               updates=[delta], threshold=.34)
    torch.save(doc, side)
    modes = BoundaryModes.load(src, side)
    assert modes(TEXTS[0]) == original(TEXTS[0])
    assert modes(TEXTS[0], mode='action')['probabilities'] != original(TEXTS[0])['probabilities']
    assert modes(TEXTS[0], mode='clause') == original(TEXTS[0])
    refs = dict(context=series(original, TEXTS), action=series(modes.action, TEXTS))
    assert verify_views(refs['context'], modes, modes.action, TEXTS, refs)['texts'] == 2
    with pytest.raises(ValueError):
        modes(TEXTS[0], mode='unknown')
    doc['base'] = '0'*64
    torch.save(doc, side)
    with pytest.raises(ValueError, match='Wrong base'):
        BoundaryModes.load(src, side)
    delta[LAYERS[0]]['B'][0, 0] = float('nan')
    with pytest.raises(ValueError, match='Invalid shape'):
        merge(original.models[0], delta)
