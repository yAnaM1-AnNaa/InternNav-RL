import pytest

from scripts.eval.route_boundaries import check_splits, evaluate, features, measures, project


def test_word_projection_ignores_joiners_and_common_inflections():
    goal = 'Walk past the doors and then turn right. Cross the room.'
    a = ['Walk past the door.', 'Turn right.', 'Cross the room.']
    assert project(goal, a) == [4, 6]
    assert project(goal, ['Walk past the doors and then turn right.', 'Cross the room.']) == [6]
    assert project(goal, ['Walk past the doors.', 'Search curtains.']) == [None]
    assert list(features(goal))[3]['gap'] == 'and then'
    assert measures([4, 6], [6])['boundary_f1'] == pytest.approx(2/3)
    assert measures([4, None], [4, None])['boundary_f1'] == .5
    assert not measures([4, None], [4, None])['exact_splits']
    assert measures([], [])['exact_splits'] and not measures([], [], valid=False)['exact_splits']
    assert measures([], [])['multi_f1'] is None


def test_text_control_rejects_scene_overlap_and_missing_predictions():
    rows = [dict(key=('k', '1', '2'), line=1, goal='Go left.', splits=[])]
    with pytest.raises(ValueError, match='overlapping'):
        check_splits(rows, rows)
    with pytest.raises(ValueError, match='Missing'):
        evaluate(rows, lambda x: [], stepwise=[])
    with pytest.raises(ValueError, match='Missing'):
        evaluate(rows, lambda x: [], outline=[])
    report = evaluate(rows, lambda x: [])
    assert report['instructions'] == 1 and report['route_macro']['logistic']['exact_splits'] == 1.
