import pytest

from internnav.model.utils.instruction_spans import words
from scripts.eval.score_partial_formats import PROBES, internal, partial, select_model


def test_single_period_cannot_change_internal_routing():
    source = 'Turn right, then go forward! Stop at the sofa.'
    bare = partial(source, 'test/2', 'plain')
    final = partial(source, 'test/2', 'final')
    assert final == bare.rstrip()+'.'
    assert select_model(bare) != select_model(final)
    assert internal(bare) == internal(final) == 'augment'
    assert internal(source) == 'context'
    assert internal('. Go and then!') == 'augment'


@pytest.mark.parametrize('style', PROBES)
def test_partial_changes_preserve_content(style):
    text = "Turn 45.5 degrees, don't stop! Enter the north-west room."
    result = partial(text, 'x/1', style)
    assert result == partial(text, 'x/1', style)
    assert words(result) == words(text)
    if style == 'comma':
        assert ',' in result and '.' not in result and '!' not in result
    assert internal('Go. Enter the room.') == 'context'
    with pytest.raises(ValueError):
        partial(text, 'x/1', 'new')
