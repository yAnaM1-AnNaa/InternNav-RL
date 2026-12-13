import hashlib
import json
import math

import pytest
import torch

from internnav.model.utils.context_boundaries import FORMAT, GapTagger, build_vocab
from internnav.model.utils.selective_outline import (
    FLOOR, REGISTRY, SelectiveOutline, adjusted, joint, select_model,
)
from scripts.eval.score_outline_confidence import delta, fit, loss, reliability


def test_joint_accounts_for_excess_cuts_and_absences():
    assert joint([.6, .1, .3, .4]) == pytest.approx(.6*.9*.7*.4)
    assert joint([.6]*6) == pytest.approx(.6**5*.4)
    assert joint([]) == 1.-FLOOR
    assert joint([1.]*6) == FLOOR
    assert select_model("take first left") == 'augment'
    assert select_model("turn, then exit") == 'context'
    with pytest.raises(ValueError):
        joint([float('nan')])


def test_stable_map_and_regularized_objective():
    assert adjusted(.91, 1, 0) == pytest.approx(.91)
    assert adjusted(.5, 1, 10000) == 1 and adjusted(.5, 1, -10000) == 0
    assert adjusted(.12, 0., 0.) == .5
    x = [.1, .5, .9]*6
    y = [1, 1, 0]*6
    params = fit(x, y)
    assert params['slope'] >= 0
    assert sum(loss(k, adjusted(p, **params))[0] for p, k in zip(x, y)) < sum(
        loss(k, p)[0] for p, k in zip(x, y))
    with pytest.raises(ValueError):
        fit([], [])
    with pytest.raises(ValueError):
        adjusted(.7, -1., 0.)


def test_rejections_and_empty_groups():
    rows = [dict(scene='X', usable=0, valid=0, raw=0., calibrated=0.),
            dict(scene='Y', usable=1, valid=1, raw=.93, calibrated=.94)]
    scores = reliability(rows, 'calibrated')
    assert scores['logloss'] == pytest.approx(-math.log(.94*(1.-FLOOR))/2)
    assert scores['retained']['0.9'] == dict(count=1, usable=1, errors=0, coverage=.5, precision=1.)
    assert scores['retained']['0.95']['precision'] is None
    assert len(scores['bins']) == 10 and scores['bins'][0]['frequency'] == 0
    assert scores['bins'][5]['frequency'] is None
    assert delta(rows)['logloss']['delta'] == pytest.approx(math.log(.93/.94)/2)


def test_immutable_loading_and_abstention(tmp_path):
    phrases = ['Take the first left.', 'Walk to the door and stop']
    tables = build_vocab(phrases*2)
    model = GapTagger(tables, 'context')
    for p in model.parameters():
        p.data.zero_()
    model.output[-1].bias.data.fill_(-2.)
    weights, card = tmp_path/'model.pt', tmp_path/'card.json'
    torch.save(dict(format=FORMAT, kind='context', tables=tables, threshold=.4,
                    states=[model.state_dict()]), weights)
    checksum = hashlib.sha256(weights.read_bytes()).hexdigest()
    card.write_text(json.dumps(dict(version=REGISTRY, params=dict(slope=1., intercept=0.),
                                    weights=dict(context=checksum, augment=checksum))))
    planner = SelectiveOutline(weights, weights, card)
    row = planner.predict(phrases[0])
    assert row['model'] == 'context' and row['valid']
    assert planner.predict(phrases[1])['model'] == 'augment'
    assert planner.propose(phrases[0], minimum=0.) == row['commands']
    assert planner.propose(phrases[0], minimum=1.) is None
    with pytest.raises(ValueError):
        planner.propose(phrases[0], minimum=2.)
    weights.write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='Wrong checkpoint'):
        SelectiveOutline(weights, weights, card)


def test_augmented_checkpoint_uses_only_its_own_calibration(tmp_path):
    from internnav.model.utils.selective_outline import RobustOutline
    sentence = 'walk through the door turn left then stop at the sink'
    tables = build_vocab([sentence]*3)
    weights = tmp_path/'net.pt'
    net = GapTagger(tables, 'context')
    torch.save(dict(format=FORMAT, kind='context', tables=tables, threshold=.4, states=[net.state_dict()]), weights)
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    card = tmp_path/'card.json'
    card.write_text(json.dumps(dict(version='augmented-logit-v1', weights=digest, params=dict(slope=1., intercept=0.))))
    model = RobustOutline(weights, card)
    a, b = [model.predict(t) for t in (sentence, sentence+'.')]
    assert a['model'] == b['model'] == 'augment'
    for k in ('cuts', 'probabilities', 'text_confidence'):
        assert a[k] == b[k]
    card.write_text(json.dumps(dict(version=REGISTRY)))
    with pytest.raises(ValueError):
        RobustOutline(weights, card)
