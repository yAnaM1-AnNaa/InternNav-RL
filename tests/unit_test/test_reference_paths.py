import copy
import gzip
import json
import math
from dataclasses import asdict

import numpy as np
import pytest

from scripts.eval.reference_paths import ReferencePaths, ndtw


def test_dtw_has_path_order_and_ignores_only_stationary_predictions():
    a, b, c = [[0., 0., float(i)] for i in range(3)]
    target = [a, b, c]
    assert ndtw([a, a, b, b, c], target) == 1.
    assert ndtw([a, b, a, c], target) < 1.
    assert ndtw([a], target) == pytest.approx(math.exp(-3 / 9))
    assert ndtw([a, c], target, 1.) == pytest.approx(math.exp(-1 / 3))
    assert ndtw([a, b, c], [c, b, a]) < ndtw([a], target)
    for bad in ([], [[0., 1.]], [a, [0., np.nan, 1.]]):
        with pytest.raises(ValueError):
            ndtw(bad, target)
        with pytest.raises(ValueError):
            ndtw(target, bad)
    for distance in (0, np.inf, np.nan):
        with pytest.raises(ValueError):
            ndtw(target, target, distance)


def test_dense_reference_is_bound_to_the_rollout_and_split(tmp_path):
    def save(path, obj):
        path.parent.mkdir(exist_ok=True, parents=True)
        with gzip.open(path, 'wt') as stream:
            json.dump(obj, stream)
        return path

    a, b = [0., 0., 0.], [0., 0., -1.]
    task = dict(episode_id=1, trajectory_id=12, scene_id='room/room.glb', start_rotation=[0., 0., 0., 1.],
                instruction={'instruction_text': 'Go ahead.'}, start_position=a, goals=[dict(position=b)])
    p = save(tmp_path / 'split.json.gz', dict(episodes=[task]))
    directory = tmp_path / 'prepared'
    q = save(directory / p.name, dict(episodes=[task]))
    gt = save(directory / 'split_gt.json.gz', {'1': dict(locations=[a, b])})
    refs = ReferencePaths(p, directory)
    row = dict(positions=[a, a, b], uid='room/1', task=asdict(refs.tasks['1']),
               stats=dict(success=False), config=dict(manifest=refs.meta['manifest']))
    assert refs.score(row) == dict(ndtw=1., sdtw=0.)
    row['stats']['success'] = True
    assert refs.score(row)['sdtw'] == 1.
    invalid = [dict(row, config={'manifest': 'wrong'}), dict(row, uid='room/2'),
               dict(row, positions=[b]), dict(row, task=dict(row['task'], instruction='Turn.'))]
    for example in invalid:
        with pytest.raises(ValueError):
            refs.score(example)

    for bad in ({}, {'1': dict(locations=[b])}, {'1': dict(locations=[a, b, b])}, {'1': dict(locations=[a])}):
        save(gt, bad)
        with pytest.raises(ValueError):
            ReferencePaths(p, directory)
    save(gt, {'1': dict(locations=[a, b])})
    with pytest.raises(ValueError, match='separate'):
        ReferencePaths(q, directory)
    for key, value in [('trajectory_id', '7'), ('start_position', b), ('goals', [dict(position=a)]),
                       ('instruction', {'instruction_text': 'Turn.'}), ('start_rotation', [0., 1., 0., 0.])]:
        different = copy.deepcopy(task)
        different[key] = value
        save(q, dict(episodes=[different]))
        with pytest.raises(ValueError):
            ReferencePaths(p, directory)
    save(q, dict(episodes=[task, dict(task, scene_id='another/stage.glb')]))
    with pytest.raises(ValueError, match='unique'):
        ReferencePaths(p, directory)
