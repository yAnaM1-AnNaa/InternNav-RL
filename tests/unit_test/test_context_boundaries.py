import pytest
import torch

from internnav.model.utils.context_boundaries import (
    FORMAT, UNK, ContextSegmenter, GapTagger, build_vocab, decode, encode, padded, token_rows,
)
from internnav.model.utils.instruction_spans import words

TEXTS = ['Go right and then turn left.', 'Stop.', 'Wait in the foyer. Go up the stairs and stand there.']


def test_tags_align_with_partition_and_unknowns():
    rows = token_rows(TEXTS[0])
    assert [r[0] for r in rows] == words(TEXTS[0])
    assert rows[2][1] == 'and then'
    tables = build_vocab(TEXTS+TEXTS)
    ids, _ = encode('Go downstairs.', tables)
    assert ids[0, 0] != UNK and ids[1, 0] == UNK
    with pytest.raises(ValueError):
        token_rows('and then...')


@pytest.mark.parametrize('kind', ['context', 'local'])
def test_gap_model_ignores_right_padding_and_handles_singletons(tmp_path, kind):
    torch.manual_seed(314)
    tables = build_vocab(TEXTS*2)
    model = GapTagger(tables, kind).eval()
    single = model(*padded([encode(TEXTS[0], tables)]))
    batch = model(*padded([encode(text, tables) for text in TEXTS]))
    torch.testing.assert_close(single[0], batch[0, :len(words(TEXTS[0]))-1])
    s = ContextSegmenter([model], tables, .5)
    assert s('Stop.')['cuts'] == []
    seq = s.scores(TEXTS)
    assert list(map(len, seq)) == [len(words(t))-1 for t in TEXTS]
    assert ''.join(part['text'] for part in s(TEXTS[0])['spans']) == TEXTS[0]
    state = dict(format=FORMAT, kind=kind, tables=tables, threshold=.5, states=[model.state_dict()])
    torch.save(state, tmp_path/'net.pt')
    assert ContextSegmenter.load(tmp_path/'net.pt').scores(TEXTS) == seq
    with pytest.raises(ValueError):
        ContextSegmenter([], tables, .5)


def test_probabilities_are_ranked_before_capping():
    values = [.5, .5, .9, .2, .6, .8, .95]
    assert decode(values, .5) == [1, 3, 5, 6, 7]
    assert decode(values, .5, None) == [1, 2, 3, 5, 6, 7]
    assert decode([], .5) == []
    for p in (float('nan'), 1.001, -.5):
        with pytest.raises(ValueError):
            decode([p], .5)
