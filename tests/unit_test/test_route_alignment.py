import numpy as np
import pytest

from scripts.eval.score_route_boundaries import commands, paired, predict
from scripts.train.fit_route_boundaries import check_inputs


def example(scene, text, splits):
    return dict(key=(scene, '1', '0'), goal=text, splits=splits)


def test_alignment_defends_scene_text_and_projection():
    row = example('a', 'Turn right.', [])
    check_inputs([row], [example('b', 'Stop.', [])])
    with pytest.raises(ValueError, match='scenes'):
        check_inputs([row], [example('a', 'Stop.', [])])
    with pytest.raises(ValueError, match='instruction'):
        check_inputs([row], [example('b', 'TURN    Right.', [])])
    for bad in ([None], [1, 1], [3, 2]):
        with pytest.raises(ValueError, match='alignment'):
            check_inputs([example('a', 'Walk forward and turn around.', bad)])


def test_adjust_changes_only_threshold():
    class Dummy:
        def __init__(self, t, p):
            self.threshold, self.p = t, p

        def scores(self, texts):
            return [[self.p] for _ in texts]

    models = dict(context=Dummy(.4, .3), adjust=Dummy(.2, .3))
    scores = predict(models, ['Turn right']*65)
    assert scores['context'][0] == .4 and scores['adjust'][0] == .2 and len(scores['adjust'][1]) == 65
    models['adjust'] = Dummy(.2, .4)
    with pytest.raises(ValueError, match='Threshold control'):
        predict(models, ['Go straight'])


def test_projection_tracks_offset_and_retains_rejected_instructions():
    text = 'Walk south. Turn left.'
    assert commands(text, [2]) == (['Walk south.', 'Turn left.'], [0, 2], False)
    long = 'forward '*28+'walk'
    assert commands(long, []) == ([long], [0], True)


def test_scene_bootstrap_keeps_all_instructions_together_and_paired():
    rows = [dict(scene=sc, route=r, loc=dict(a=dict(acc=.5), b=dict(acc=x))) for sc, r, x in
            [('a', '1', 1.), ('a', '1', 0.), ('a', '2', 1.), ('b', '1', .25)]]
    result = paired(rows, 'loc', ['a', 'b'], draws=500)
    assert result['means']['b']['acc'] == pytest.approx(1.75/3)
    delta = result['paired']['b_minus_a']
    assert delta['delta']['acc'] == pytest.approx(1/12)
    assert np.allclose(delta['ci95']['acc'], [-.25, .25])
