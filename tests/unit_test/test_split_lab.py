"""Check the offline splitter without a GPU. Full recorded parity needs the local review page."""
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from internnav.model.utils.instruction_spans import BoundaryModel
from scripts.eval.export_split_lab import decision, predictions, render


def test_split_lab_keeps_votes_separate_and_escapes_the_data_slot(tmp_path):
    weights = dict(format=BoundaryModel.FORMAT, intercept=-0.25, threshold=0.5, weights={})
    model = BoundaryModel(weights)
    text = 'Go right and stop.'
    assert model(text)['cuts'] == []
    voted = decision(text, ['Go right', 'and stop'], model)
    assert voted['votes'] == voted['cuts'] == [2]
    bad = decision(text, ['Go right', 'unrelated'], model)
    assert bad['votes'] is None and bad['cuts'] == []
    target = tmp_path / 'review.html'
    data = dict(model=weights, example='</script><script>alert(1)</script>&')
    render(data, target)
    html = target.read_text(encoding='utf8')
    assert '__SPLIT_LAB__' not in html and data['example'] not in html
    raw = html.split('<script id="dataset" type="application/json">', 1)[1].split('</script>', 1)[0]
    assert json.loads(raw) == data


def test_incomplete_or_misaligned_predictions_cannot_be_displayed(tmp_path):
    path = tmp_path / 'predictions.jsonl'
    path.write_bytes(b'')
    starts = [{'uid': 'scene/123', 'sha256': 'hash'}]
    with pytest.raises(ValueError, match='all predictions'):
        predictions(path, starts, paired=True)
    record = dict(uid='scene/123', sha256='wrong', answers=dict(original='', source='', gray=''))
    path.write_text(json.dumps(record), encoding='utf8')
    with pytest.raises(ValueError, match='Unmatched'):
        predictions(path, starts, paired=True)


def test_recorded_split_page_matches_python():
    # Execute only the trusted project template. Serialized instructions are passed as JSON data.
    node = shutil.which('node')
    root = Path(__file__).resolve().parents[2]
    page = root / 'results/dualvln/round3/split_lab.html'
    if not node or not page.is_file():
        pytest.skip('Full parity check needs Node.js and the server-side exported review')
    template = root / 'scripts/eval/split_lab.html'
    report = json.loads((root / 'docs/dualvln/recorded_results.json').read_bytes())
    check = r"""
    const fs = require('node:fs'), assert = require('node:assert/strict')
    const src = fs.readFileSync(process.argv[1], 'utf8')
    const page = fs.readFileSync(process.argv[2], 'utf8')
    const [before, after] = src.split('__SPLIT_LAB__')
    assert.ok(page.startsWith(before) && page.endsWith(after), 'Rebuild the archived page first')
    const dataset = page.slice(before.length, -after.length)
    const code = src.split('<script>')[1].split('</script>')[0]
    new Function(code)
    const library = new Function('document',
        code.split('function node(')[0] + '\nreturn {lab, classify, spans}')
    const {lab, classify, spans} = library({getElementById: () => ({textContent: dataset})})
    let held=0, text=0, guided=0, proposals=0
    for (const r of lab.rows) {
        assert.ok(lab.photos[r.photo], r.id)
        assert.deepEqual(classify(r.text), r.cuts, r.id)
        assert.equal(spans(r.text, r.cuts).join(''), r.text, r.id)
        for (const p of Object.values(r.proposals)) {
            assert.deepEqual(classify(r.text, p.votes), p.cuts, r.id)
            assert.equal(spans(r.text, p.cuts).join(''), r.text, r.id)
            proposals++
        }
        if (r.held) {
            held++
            text += JSON.stringify(r.cuts) === JSON.stringify(r.target)
            guided += JSON.stringify(r.proposals.source.cuts) === JSON.stringify(r.target)
        }
    }
    console.log(JSON.stringify({held,text,guided,proposals,total:lab.rows.length,sha:lab.sha256}))
    """
    result = subprocess.run([node, '-e', check, str(template), str(page)], check=True,
                            capture_output=True, text=True, timeout=60)
    stats = json.loads(result.stdout)
    comparison = report['additional']['fgr_compare']
    assert stats['sha'] == report['weight_sha256']['round3/fgr_split/large.json']
    assert stats['total'] == comparison['full']['instructions']
    assert stats['held'] == comparison['held']['instructions']
    assert stats['proposals'] >= 3 * stats['total']
    scores = comparison['held']['route_macro']
    assert stats['text'] / stats['held'] == pytest.approx(scores['large']['complete'])
    assert stats['guided'] / stats['held'] == pytest.approx(scores['large_vote']['complete'])
