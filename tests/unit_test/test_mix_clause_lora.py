from types import SimpleNamespace

import pytest
import torch
from torch import nn

from internnav.model.utils.route_outline import OutlineLoRA
from scripts.train.mix_clause_lora import GRID, blend, pick


def small():
    layer = SimpleNamespace(self_attn=SimpleNamespace(q_proj=nn.Linear(7, 5), v_proj=nn.Linear(7, 3)))
    return SimpleNamespace(model=SimpleNamespace(layers=[layer]))


def test_all_ten_mixtures_are_exact_sums_and_serialize(tmp_path):
    model = small()
    sources = [OutlineLoRA(model, 2) for _ in range(3)]
    x = torch.randn(3, 4, 7)
    with torch.no_grad():
        for a in sources:
            for b in a.branches.values():
                b[1].weight.normal_()
    assert len(set(GRID.values())) == len(GRID) == 10
    for weights in GRID.values():
        candidate = blend(model, sources, weights)
        assert candidate.rank == 2*sum(bool(w) for w in weights)
        path = tmp_path/'blend.pt'
        candidate.save(path)
        restored = OutlineLoRA.load(model, path)
        for name, branch in restored.branches.items():
            expected = sum(w*a.branches[name](x) for a, w in zip(sources, weights))
            torch.testing.assert_close(branch(x), expected, atol=2e-6, rtol=1e-5)
            assert not any(p.requires_grad for p in branch.parameters())


def test_blend_rejects_mismatched_backbones_and_bad_coefficients():
    model = small()
    a = OutlineLoRA(model, 2)
    with pytest.raises(ValueError, match='same outline'):
        blend(small(), [a], [1.])
    for weights in ([0.], [.6], [float('nan')], [1., 0.]):
        with pytest.raises(ValueError, match='convex'):
            blend(model, [a], weights)


def test_development_selection_keeps_original_order_with_ties():
    rows = [dict(rank=rank, dev={'token_ce': ce}) for rank, ce in ((8, .4), (16, .3), (8, .3), (8, .3))]
    assert pick(rows) is rows[2]
    rows[-1]['dev']['token_ce'] = float('inf')
    with pytest.raises(ValueError, match='finite'):
        pick(rows)
