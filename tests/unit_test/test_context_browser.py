import shutil

import pytest
import torch

from internnav.model.utils.context_boundaries import FORMAT, ContextSegmenter, GapTagger, build_vocab
from scripts.eval.export_context_lab import javascript, render, serialize


def demo(tmp_path):
    torch.manual_seed(42)
    words = ["Walk to the door and then turn left. Stand there.", "Go! Stop here.", "Exit 25."]
    tables = build_vocab(words*2)
    states = [GapTagger(tables, 'context').state_dict() for _ in range(2)]
    target = tmp_path/'context.pt'
    torch.save(dict(format=FORMAT, kind='context', tables=tables, states=states, threshold=.49), target)
    return serialize(target), ContextSegmenter.load(target)


@pytest.mark.skipif(not shutil.which('node'), reason='requires Node.js')
def test_portable_gru_matches_pytorch_on_new_input(tmp_path):
    bundle, net = demo(tmp_path)
    text = ["Leave the door and THEN turn left.", "Walk 25 ft. Now exit!", "Go!Stop here.",
            "\tExit.\r\nWait outside.  ", "word_1 again TURN to the West", "DONE.", "Stop.",
            "constructor __proto__ toString", "Go to <test>."]
    invalid = ["", "  then and  ", "<|tag|>", "试一试", "a"*1001]
    output = javascript(bundle, text+invalid)
    for sentence, y in zip(text, output[:len(text)], strict=True):
        result = net(sentence)
        assert y['probs'] == pytest.approx(result['probabilities'], abs=2.e-6)
        assert y['cuts'] == result['cuts']
        assert y['spans'] == [r['text'] for r in result['spans']]
        assert ''.join(y['spans']) == sentence
    assert all(output[i]['commands'] is None for i in [5, 6, 8])
    assert all('error' in y for y in output[len(text):])


def test_template_uses_escaped_inline_data(tmp_path):
    bundle, _ = demo(tmp_path)
    bundle['tables']['word']['</script><script>oops</script>'] = 1
    render(bundle, tmp_path/'index.html')
    html = (tmp_path/'index.html').read_text(encoding='utf8')
    assert '<script>oops' not in html and '__WEIGHTS__' not in html and '__ENGINE__' not in html
    assert 'connect-src \'none\'' in html and '<script src=' not in html
