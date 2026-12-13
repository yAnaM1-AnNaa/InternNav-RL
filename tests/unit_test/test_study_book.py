import json

import pytest

from scripts.eval.study.book import Book, ci, digest, local, table
from scripts.eval.study.recorded import one


def test_single_page_and_local_navigation(tmp_path):
    book = Book(tmp_path)
    book.add('overview', '研究', '总览', '120 步 < 500 步', '两种设定', '<!--contents-->', '证据')
    book.add('loss', '训练', '训练曲线', 'NLL', 'held', local('learning', '查看训练'), '结果')
    dest = tmp_path/'study.html'
    book.save(dest, '损失 & 基准', ['learning'])
    page = dest.read_text()
    assert '<title>损失 &amp; 基准</title>' in page and '120 步 &lt; 500 步' in page
    assert 'href="#loss"' in page and 'href="#overview"' in page and 'href="learning.html"' in page
    assert json.loads(dest.with_suffix('.json').read_bytes())['sha256'] == digest(dest.read_bytes())
    with pytest.raises(ValueError):
        book.add('loss', '', '', '', '', '', '')
    with pytest.raises(ValueError):
        local('learning', 'bad', '"')
    with pytest.raises(ValueError):
        local('http://example.org', 'bad')


def test_data_tables_and_matched_selectors():
    assert '&lt;' in table(['a', 'b'], [['<row>', 0]])
    with pytest.raises(ValueError):
        table(['heading'], [['wrong', 'length']])
    with pytest.raises(ValueError):
        one([{'group': 'g2'}, {'group': 'g2'}], group='g2')
    assert one([{'a': 1}, {'a': 2}], a=2) == {'a': 2}
    assert ci([-.01, .02]) == '[−1.00, +2.00]'
    with pytest.raises(ValueError):
        ci([.5, .2])


def test_figure_requires_source_data_and_unchanged_local_file(tmp_path):
    path = tmp_path/'exhibits/figures'
    path.mkdir(parents=True)
    (path/'fig_ok.csv').write_text('metric,value\nce,0.1\n')
    svg = path/'fig_ok.svg'
    svg.write_text('<svg height="1"></svg>')
    book = Book(tmp_path)
    assert 'data:image/svg+xml;base64' in book.fig('ok', 'A', 'B')
    with pytest.raises(ValueError):
        book.fig('ok', 'A', 'B')
    svg.write_text('<svg><script>bad()</script></svg>')
    with pytest.raises(ValueError):
        book.read('exhibits/figures/fig_ok.svg')
    with pytest.raises(ValueError):
        Book(tmp_path).fig('ok', 'A', 'B')
    with pytest.raises(ValueError):
        book.read('../outside')
