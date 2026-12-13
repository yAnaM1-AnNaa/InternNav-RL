import copy
import json

import numpy as np
import pytest

from internnav.model.utils.route_outline import InvalidOutline
from scripts.eval.interactive_vln import Episode, Observation, run_episode
from scripts.eval.recover_contact import ContactRecovery, check_prefix, fork, triggered_prefix
from scripts.eval.route_progress import KINDS, estimate, evaluate, kind, progress, samples
from scripts.eval.summarize_interactive import summarize

LENGTHS = dict.fromkeys(KINDS, 1.)


def test_only_prior_forward_failures_count_and_need_a_new_observation():
    hit = dict(action='move_forward', collided=True)
    turn = dict(action='turn_right')
    free = dict(action='move_forward', collided=False)
    assert triggered_prefix([hit, turn, hit]) is None
    assert triggered_prefix([hit, free, hit, turn]) is None
    assert triggered_prefix([hit, turn, hit, {}]) == ('move_forward', 'turn_right', 'move_forward')
    assert triggered_prefix([hit, hit, dict(action='done')]) == ('move_forward', 'move_forward')
    assert triggered_prefix([dict(action='done'), hit, hit, {}]) is None


def test_progress_uses_only_labeled_training_distances(tmp_path):
    assert [kind(x) for x in ['Turn right.', 'Wait here.', 'Turn left at the chair.', 'Go.']] == list(KINDS)
    steps = ['Go.', 'Turn left.', 'Stop here.']
    assert [progress(steps, LENGTHS, d) for d in [0., 1.49, 1.5, 3., 100.]] == [0, 0, 1, 2, 2]
    with pytest.raises(ValueError):
        progress(steps, LENGTHS, float('nan'))
    folder = tmp_path / 'r' / '1'
    folder.mkdir(parents=True)
    np.savez(folder / 'state.npz', poses=np.array([[0., 0., 0.], [1., 0., 0.], [1., 0., 1.]]))
    row = dict(scene_id='r', route_id=1, episode_id=0, steps=[
        dict(image=f'frames/r/1/{i:06d}.png', target=t)
        for i, t in enumerate(['NEXT Move.', 'NEXT Turn left.', 'DONE'])])
    path = tmp_path / 'a.jsonl'
    path.write_text(json.dumps(row))
    examples = list(samples(path, tmp_path))
    model = estimate(examples)
    assert model['distances'] == dict(rotation=.25, move=1., stop=.5, turn=.5)
    with pytest.raises(ValueError, match='Overlap'):
        evaluate(examples, model)
    result = evaluate(examples, dict(model, scenes=['other']))
    assert result['accuracy']['first'] == .5
    path.write_text(json.dumps(row) + '\n' + json.dumps(row))
    with pytest.raises(ValueError, match='Duplicate'):
        list(samples(path, tmp_path))


class Nav:
    def reset(self, seed):
        self.actions = iter(['move_forward', 'turn_right', 'move_forward', 'move_forward'])
        self.texts = []

    def observe(self, obs):
        pass

    def move(self, obs, instruction, down_view, info):
        self.texts.append(instruction)
        return next(self.actions)


def obs(i, collision=False, moved=0.):
    return Observation(np.full((1, 1, 3), i, dtype=np.uint8), (0., 0., 0.), i, collision, moved)


def test_online_intervention_keeps_initial_image_and_counts_third_contact():
    def predict(goal, initial):
        assert initial.sum() == 0
        return ['Walk straight.', 'Stop at the lamp.']

    nav = Nav()
    controller = ContactRecovery(nav, outline=predict, lengths=LENGTHS)
    controller.reset('Walk and stop.', 79)
    assert controller.act(obs(0), None)[0] == 'move_forward'
    assert controller.act(obs(1, True, 1.), None)[0] == 'turn_right'
    assert controller.act(obs(2), None)[0] == 'move_forward'
    motion, info = controller.act(obs(3, True, .5), None)
    assert motion == 'turn_right' and info['recovery']['skipped'] == 1
    assert all(controller.act(obs(i), None)[0] == 'turn_right' for i in (4, 5))
    assert controller.act(obs(6), None)[0] == 'move_forward'
    assert nav.texts == ['Stop at the lamp.']
    assert controller.act(obs(7, True), None)[0] == 'blocked'
    controller.reset('Walk again.', 79)
    assert controller.trigger is None and controller.start_image is None and not controller.turns


class Simulator:
    def __init__(self):
        self.sim = self

    def reset(self, position, yaw):
        self.where = dict(position=position, yaw=yaw)
        return self.where

    def image(self, state):
        return np.zeros((1, 1, 3), dtype=np.uint8)

    def step(self, action):
        return dict(self.where, distance=0., collided=action == 'move_forward')

    def geodesic(self, start, goal):
        return 8.

    def down_view(self):
        raise AssertionError


def test_prefix_replays_exactly_and_cannot_read_a_future_action():
    def invalid(*args):
        raise InvalidOutline('bad')

    task = Episode('a', '1', (0., 0., 0.), 0., (0., 0., -8.), 'Walk.', 3.)
    cfg = dict(protocol=1, seed=42, budget=12, manifest='x', keep_near=False, dataset='r2r')
    from scripts.eval.interactive_policy import Hierarchy
    row = run_episode(Simulator(), task, Hierarchy(Nav(), 'direct'), seed=42, budget=12)
    row.update(config=cfg, elapsed_s=.1, rank=1, arm='direct')
    assert row['stats']['status'] == 'blocked'
    prefix = triggered_prefix(row['events'])
    replay = fork(Simulator(), row, task, Nav(), dict(cfg, recovery='resume'), 'resume',
                  planner=invalid, lengths=LENGTHS)
    assert replay['intervened'] and not replay['timing_available']
    first = replay['events'][len(prefix)]
    assert first['info']['outline_error'] and first['info']['recovery']['instruction'] == 'Walk.'
    assert replay['stats']['status'] == 'blocked'
    assert replay['stats']['moves'] == row['stats']['moves'] + 3
    summary = summarize({'direct': {task.uid: row}, 'resume': {task.uid: replay}}, draws=2)
    assert summary['arms']['resume']['recovery']['invalid_outlines'] == 1
    assert 'elapsed_s' not in summary['paired']['resume']['difference']
    assert summary['arms']['resume']['recovery']['turns'] == 3
    unknown = copy.deepcopy(replay)
    unknown['events'][0]['collided'] = False
    with pytest.raises(ValueError, match='movement'):
        check_prefix(row, unknown, len(prefix))
    with pytest.raises(ValueError, match='expected contact'):
        wrong = ContactRecovery(Nav(), prefix=('turn_left',))
        wrong.reset('Walk.', 42)
        wrong.act(obs(0), None)
        wrong.act(obs(1), None)


@pytest.mark.parametrize('arm', ['restart', 'resume', 'matched', 'tagger'])
def test_audit_checks_each_branch_and_the_third_strike(arm):
    from scripts.eval.interactive_policy import Hierarchy
    from scripts.eval.score_contact_recovery import audit_branch

    task = Episode('a', '1', (0., 0., 0.), 0., (0., 0., -8.), 'Walk. Stop by the door.', 3.)
    cfg = dict(protocol=1, seed=42, budget=12, manifest='x', keep_near=False, dataset='r2r')
    before = run_episode(Simulator(), task, Hierarchy(Nav(), 'direct'), seed=42, budget=12)
    before.update(config=cfg, elapsed_s=.1, rank=1, arm='direct')
    opts = {} if arm == 'restart' else dict(planner=lambda *args: ['Walk.', 'Stop by the door.'], lengths=LENGTHS)
    after = fork(Simulator(), before, task, Nav(), dict(cfg, recovery=arm), arm, **opts)
    results = audit_branch(before, after, arm, LENGTHS)
    assert results['turns'] == 3 and results['direction'] == 'turn_right'
    assert not results['changed'] and not results['invalid']
    changed = copy.deepcopy(after)
    changed['events'][results['index']]['info']['recovery']['skipped'] += 1
    with pytest.raises(ValueError, match='progress mismatch'):
        audit_branch(before, changed, arm, LENGTHS)
    changed = copy.deepcopy(after)
    changed['events'][-1]['action'] = 'done'
    with pytest.raises(ValueError, match='collision budget'):
        audit_branch(before, changed, arm, LENGTHS)


def test_recovery_cannot_modify_an_untriggered_episode():
    from scripts.eval.interactive_policy import Hierarchy
    from scripts.eval.score_contact_recovery import audit_branch

    task = Episode('a', '1', (0., 0., 0.), 0., (0., 0., -8.), 'Walk.', 3.)
    cfg = dict(protocol=1, seed=42, budget=3, manifest='x', keep_near=False, dataset='r2r')
    before = run_episode(Simulator(), task, Hierarchy(Nav(), 'direct'), seed=42, budget=3)
    before.update(config=cfg, elapsed_s=.1, rank=1, arm='direct')
    after = fork(Simulator(), before, task, Nav(), dict(cfg, recovery='restart'), 'restart')
    assert audit_branch(before, after, 'restart', LENGTHS) is None
    after['events'][0]['info'] = {'instruction': 'changed'}
    with pytest.raises(ValueError, match='non-triggered'):
        audit_branch(before, after, 'restart', LENGTHS)


def test_tracker_sees_exactly_the_contact_prefix_and_audit_recomputes_probabilities():
    from scripts.eval.interactive_policy import Hierarchy
    from scripts.eval.score_contact_recovery import audit_branch, compare_tracker

    class Tracker:
        mode = 'history'
        lengths = LENGTHS

        def reset(self):
            self.seen = []

        def observe(self, pose):
            self.seen.append(pose)

        def predict(self, steps):
            assert len(self.seen) == 4
            return dict(index=1, probabilities=[.2, .8])

    task = Episode('a', '1', (0., 0., 0.), 0., (0., 0., -8.), 'Walk. Stop by the door.', 3.)
    cfg = dict(protocol=1, seed=42, budget=12, manifest='x', keep_near=False, dataset='r2r')
    before = run_episode(Simulator(), task, Hierarchy(Nav(), 'direct'), seed=42, budget=12)
    before.update(config=cfg, elapsed_s=.1, rank=1, arm='direct')
    options = dict(planner=lambda *args: ['Walk.', 'Stop by the door.'], lengths=LENGTHS)
    reference = fork(Simulator(), before, task, Nav(), dict(cfg, recovery='tagger'), 'tagger', **options)
    model = Tracker()
    after = fork(Simulator(), before, task, Nav(), dict(cfg, recovery='tracker'), 'tracker', tracker=model, **options)
    assert model.seen == [e['pose'] for e in before['events'][:4]]
    info = audit_branch(before, after, 'tracker', LENGTHS, tracker=Tracker())
    assert info['changed'] and info['skipped'] == 1
    paired = compare_tracker({'a': reference}, {'a': after}, ['a'])
    assert paired['changed'] == 1 and paired['different_actions'] == 0
    with pytest.raises(ValueError, match='progress tracker'):
        audit_branch(before, after, 'tracker', LENGTHS)
    after['events'][3]['info']['recovery']['step_probabilities'][0] += .01
    with pytest.raises(ValueError, match='probabilities'):
        audit_branch(before, after, 'tracker', LENGTHS, tracker=Tracker())
    after['events'][3]['info']['outline'] = ['Wait.']
    with pytest.raises(ValueError, match='tagger outputs'):
        compare_tracker({'a': reference}, {'a': after}, ['a'])


def test_motion_opportunities_count_contact_as_the_preaction_position():
    from scripts.eval.score_contact_recovery import after_contact

    def row(ds, command, collided, status):
        events = [dict(action='move_forward', info={}, collided=True)]*2
        events.append(dict(action=command, info={'queries': [1]}, collided=collided))
        return dict(task=dict(radius=3.), stats=dict(status=status, success=False, moves=len(ds)-1),
                    distances=ds, events=events)

    items = dict(a=row([3., 3., 3., 2.8], 'move_forward', False, 'timeout'),
                 b=row([2., 2., 2., 2.], 'move_forward', True, 'blocked'),
                 c=row([4., 4., 4.], 'done', False, 'done'))
    counts = after_contact(items, dict.fromkeys(items, 2))
    assert counts['post_contact_visit'] == 2
    assert counts['reached_after_free'] == counts['near_at_trigger'] == counts['new_visit'] == 1
    assert counts['queried'] == 3
    assert counts['collided'] == counts['no_forward'] == counts['free'] == 1
    with pytest.raises(ValueError, match='distance at contact'):
        after_contact(items, {'c': 3})
