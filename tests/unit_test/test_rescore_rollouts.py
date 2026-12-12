import json
from pathlib import Path

import pytest

from scripts.eval.rescore_rollouts import layout, rescore


def test_manifest_layout_disallows_alias_conflicts_and_paths():
    result, audited = layout(dict(primary=dict(long=True, stops=True),
                                  other=dict(diagnostics=False)))
    assert result == dict(primary='rescored/primary', primary_long='rescored/primary_long',
                          primary_stops='rescored/primary_stops', other='rescored/other')
    assert audited == ['primary']
    for bad in ({'../bad': {}}, dict(base=dict(stops=True), base_stops={}),
                dict(base_long={}, base=dict(long=True)), dict(primary_diagnostics={})):
        with pytest.raises(ValueError):
            layout(bad)


def test_rescore_rejects_missing_group_or_external_files(tmp_path):
    with pytest.raises(ValueError, match='missing'):
        rescore(tmp_path, {}, tmp_path, tmp_path, only=['test'])
    test = dict(arms=dict(arm='../other'))
    with pytest.raises(ValueError, match='root'):
        rescore(tmp_path, dict(test=test), tmp_path, tmp_path)


def test_source_groups_have_unique_names_and_reference():
    source = Path(__file__).resolve().parents[2] / 'docs' / 'dualvln' / 'report_sources.json'
    if not source.is_file():
        pytest.skip('Optional research reports are not in this installation')
    groups = json.loads(source.read_bytes())['rollouts']
    files, _ = layout(groups)
    assert len(files) == len(set(files.values()))
    for group in groups.values():
        assert group['reference'] in group['arms']
        assert group['episodes'] >= group['scenes'] >= 1
