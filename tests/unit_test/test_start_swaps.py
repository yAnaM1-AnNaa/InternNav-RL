import pytest

from scripts.eval.predict_start_swaps import assignments, verify


def routes(sizes):
    return [dict(uid=f'{s}/{r}_{i}', scene=s, route=str(r), sha256=f'id{s}{r//2}', image=f'{s}/{r}')
            for s, n in sizes for r in range(n) for i in range(3)]


def test_donors_are_exact_route_permutations_with_shared_views():
    rows = routes([('a', 5), ('b', 4), ('c', 1)])
    mapped = assignments(rows)
    assert assignments(list(reversed(rows)))[::-1] == mapped
    for name in ('within', 'across'):
        assert sorted(r['original'] for r in mapped) == sorted(r[name]['sha256'] for r in mapped)
    for i, r in enumerate(mapped):
        assert r['across']['scene'] != r['scene']
        assert r['within']['scene'] == r['scene']
        assert (r['within']['sha256'] != r['original']) == r['swappable']
        assert mapped[i-i % 3]['within'] == r['within']
        assert mapped[i-i % 3]['across'] == r['across']


def test_rejects_invalid_donors_repeats_and_misaligned_prediction_batches():
    with pytest.raises(ValueError, match='donor scene'):
        assignments(routes([('a', 6), ('b', 4)]))
    with pytest.raises(ValueError, match='Repeated'):
        assignments(routes([('a', 2), ('b', 2)]))
    rows = routes([('a', 4), ('b', 4)])
    with pytest.raises(ValueError, match='unique'):
        assignments(rows[:-1])
    mapping = assignments(rows)
    block = [dict(uid=r['uid'], across='x', within='y') for r in rows]
    verify(block, mapping)
    with pytest.raises(ValueError, match='Mismatched'):
        verify(block[::-1], mapping)
    with pytest.raises(ValueError, match='length'):
        verify(block[1:], mapping)
