import json

import numpy as np
import pytest

from internnav.model.utils.instruction_spans import BoundaryModel
from scripts.eval.capture_route_starts import capture, group_starts, sample_hash
from scripts.eval.interactive_vln import Episode
from scripts.eval.predict_start_outlines import read_starts, rgb, verify_rows
from scripts.eval.score_clause_transfer import estimate, excluded_routes, references, summarize


def inputs():
    tasks = [Episode('S1', str(i), (1., 2., 3.), .25, (3., 2., 9.), f'Go {i} steps and wait here.', 3., route='1')
             for i in range(3)]
    clauses = [[['Go', str(i), 'steps'], ['and', 'wait', 'here']] for i in range(3)]
    records = [dict(new_instructions=repr(clauses), scan='S1', instructions=[t.instruction for t in tasks], path_id=2)]
    return tasks, records


class Camera:
    def __init__(self, python, root, scene):
        self.sim = self
        self.calls = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        assert self.calls == 1

    def reset(self, start, yaw):
        self.calls += 1
        return dict(position=start, yaw=yaw)

    def image(self, state):
        return np.full((480, 640, 3), 97, dtype=np.uint8)


def test_capture_once_ignores_ground_truth_and_matches_every_description(tmp_path):
    tasks, records = inputs()
    capture(tasks, None, None, tmp_path, world_factory=Camera)
    path = tmp_path/'starts.jsonl'
    rows = read_starts(path)
    assert len(rows) == 3 and len({v['sha256'] for v in rows}) == 1
    assert not set(rows[0]) & {'goal', 'position', 'reference', 'chunk_view'}
    image = tmp_path/rows[0]['image']
    assert rgb(image, rows[0]['sha256']).getpixel((0, 0)) == (97,)*3
    with pytest.raises(ValueError, match='Changed start'):
        rgb(image, '0'*64)
    mapping = {t.uid: t for t in tasks}
    assert sample_hash(mapping) == sample_hash(reversed(mapping))
    refs = references(rows, mapping, records)
    assert refs['S1/1'] == ['Go 1 steps', 'and wait here']
    with pytest.raises(ValueError, match='unique text'):
        references(rows, mapping, records*2)
    rows[0]['instruction'] = 'Edited.'
    with pytest.raises(ValueError, match='Mismatched'):
        references(rows, mapping, records)
    with pytest.raises(ValueError, match='three descriptions'):
        group_starts(tasks[:2])
    with pytest.raises(FileExistsError):
        capture(tasks, None, None, tmp_path, world_factory=Camera)


def test_inference_denies_unexpected_fields_paths_and_partial_predictions(tmp_path):
    for wrong in [{'reference': 'valid answer'}, {'image': '../hidden.png'}, {'uid': 'other/1'}]:
        row = dict(uid='S/1', scene='S', route='5', instruction='Turn left.', image='frames/S/5.png', sha256='a')
        path = tmp_path/'test.jsonl'
        path.write_text(json.dumps({**row, **wrong}), encoding='utf8')
        with pytest.raises(ValueError):
            read_starts(path)
    pred = dict(uid='S/1', answers=dict(original='', source='', gray=''), sha256='a')
    verify_rows([row], [pred])
    for bad in [dict(pred, uid='bad'), dict(pred, sha256='b'), dict(pred, answers=dict(original=''))]:
        with pytest.raises(ValueError):
            verify_rows([row], [bad])


def test_projection_and_fallback_have_distinct_denominators():
    tasks, _ = inputs()
    clf = BoundaryModel(dict(format=BoundaryModel.FORMAT, intercept=-5., weights={'word0=wait': 8.}, threshold=.5))
    items = []
    for t in tasks:
        expected = [f'Go {t.key} steps', 'and wait here.']
        answers = dict(original='["Go outside."]', source='bad', gray=json.dumps(expected))
        row = dict(uid=t.uid, scene=t.scene, route=t.route, instruction=t.instruction)
        items.append(estimate(row, expected, answers, clf))
    scores = summarize(items, draws=0)
    assert scores['counts']['source']['invalid'] == 3
    assert scores['counts']['source_attach']['fallback'] == 3
    assert scores['route_macro']['source_attach']['complete'] == 1.
    assert scores['route_macro']['source']['complete'] == 0.
    assert scores['route_macro']['original']['word_sequence'] == 0.
    assert scores['paired']['source_attach_minus_lexical_attach']['complete']['delta'] == 0
    assert scores['routes'] == 1 and scores['scenes'] == 1
    with pytest.raises(ValueError, match='three variants'):
        summarize(items[:-1], draws=0)


def test_excluding_one_language_variant_excludes_the_route(tmp_path):
    tasks, _ = inputs()
    mapping = {t.uid: t for t in tasks}
    folder = tmp_path/'S1'
    folder.mkdir()
    record = dict(uid=tasks[1].uid, task=vars(tasks[1]))
    (folder/'1.json').write_text(json.dumps(record), encoding='utf8')
    found = excluded_routes([tmp_path], mapping)
    assert all((t.scene, t.route) in found for t in tasks)
    with pytest.raises(ValueError, match='Overlapping'):
        excluded_routes([tmp_path, tmp_path], mapping)
