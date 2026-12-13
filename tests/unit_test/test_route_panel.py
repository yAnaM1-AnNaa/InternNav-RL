import json
import math
import os
from dataclasses import replace
from types import SimpleNamespace

import pytest

from internnav.model.utils.visual_history import VisualHistory
from scripts.eval.interactive_vln import Episode
from scripts.eval.route_panel import ordered, panel, resolve
from scripts.eval.run_route_panel import SWITCH, collect, history, verify_bank
from scripts.eval.summarize_interactive import read_arm, summarize


def data():
    return [Episode(sc, str(int(k) + off), (0., 0., 0.), 0., (4., 0., 0.), 'Go '+k, 3., route=str(off))
            for sc, off in [('A', 0), ('A', 50), ('B', 60)] for k in ('20', '1', '3')]


def test_panel_orders_all_phrasings_with_dense_ranks():
    ts = data()
    m = panel(ts, 'fixed', 'smoke')
    assert m == panel(ts[::-1], 'fixed', 'smoke')
    assert m['routes'] == 3 and m['scene_routes'] == {'A': 2, 'B': 1}
    planned = resolve(m, {t.uid: t for t in ts}, 'fixed')
    assert [p for p, _, _ in planned] == [1]*3+[2]*3+[3]*3
    assert [n for _, n, t in planned if t.scene == 'A'] == [1, 2, 3, 4, 5, 6]
    assert {t.instruction for p, _, t in planned if p == 1} == {'Go 1'}
    for bad in [ts[:-1], ts+[ts[0]], [replace(ts[0], goal=(5., 0., 0.)), *ts[1:]]]:
        with pytest.raises(ValueError):
            list(ordered(bad))
    for bad in [dict(m, uids=m['uids'][::-1]), dict(m, raw='other'), dict(m, routes=4)]:
        with pytest.raises(ValueError):
            resolve(bad, {t.uid: t for t in ts}, 'fixed')


def test_visual_history_modes_are_isolated(monkeypatch):
    monkeypatch.setenv(SWITCH, 'landmark')
    for mode in ('bounded', 'coverage', 'coverage_start', 'coverage_refine', 'coverage_age', 'coverage_guard'):
        with history(mode):
            bank = VisualHistory()
            verify_bank(bank, mode)
            if mode != 'coverage_start':
                with pytest.raises(RuntimeError):
                    verify_bank(bank, 'coverage_start')
            with pytest.raises(RuntimeError):
                verify_bank(bank, 'bounded' if mode != 'bounded' else 'coverage')
    assert os.environ[SWITCH] == 'landmark'


class Static:
    def __init__(self, *args, **kwargs):
        self.sim = self

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def reset(self, p, yaw):
        return dict(position=p, yaw=yaw)

    def geodesic(self, a, b):
        return math.dist(a, b)

    def down_view(self):
        raise AssertionError()


class Stop:
    needs_rgb = False

    def __init__(self):
        self.nav = SimpleNamespace(agent=SimpleNamespace())
        self.started = []

    def reset(self, instruction, seed, **kwargs):
        self.nav.agent._visual_history = VisualHistory()
        self.started.append((instruction, seed, os.environ[SWITCH]))

    def act(self, obs, down_view):
        return 'done', {}


def test_interrupted_pair_resumes_the_other_mode_without_repeating(tmp_path):
    ts = data()
    spec = panel(ts, 'fixed', 'smoke')
    todo = list(ordered(ts))
    modes = ['bounded', 'coverage_start']
    args = SimpleNamespace(capture_stride=0, max_new=1, output=tmp_path, modes=modes, resume=False,
                           seed=42, sim_python=None, root=None, device='cpu')
    settings = dict(protocol=1, dataset='r2r', budget=120, seed=42, keep_near=False, manifest='fixed')
    params = {mode: dict(settings, switches={'VISUAL_HISTORY_MODE': mode}) for mode in modes}
    policy = Stop()
    run = lambda: collect(args, spec, todo, params, policy, Static)
    assert not run()
    assert len(policy.started) == 1
    with pytest.raises(FileExistsError):
        run()
    args.resume, args.max_new = True, None
    assert run() and len(policy.started) == len(set(policy.started)) == 18
    assert run() and len(policy.started) == 18
    arms = {m: read_arm(tmp_path/m) for m in modes}
    report = summarize(arms, expected_scenes=2)
    assert report['episodes'] == 9
    file = next((tmp_path/'bounded').glob('*/*.json'))
    item = json.loads(file.read_bytes())
    item['task']['instruction'] = 'Unregistered paraphrase'
    file.write_text(json.dumps(item), encoding='utf8')
    with pytest.raises(ValueError, match='Different rollout'):
        run()


def test_triplets_score_parent_route_once_and_count_inconsistent_text(tmp_path):
    from scripts.eval.score_route_panel import robustness

    rows = [dict(scene='A', route='1', part=i+1,
                 scores={'bounded': dict(success=ref), 'coverage_start': dict(success=arm)})
            for i, (ref, arm) in enumerate(zip([1, 1, 1], [1, 0, 1]))]
    report = dict(arms={name: dict(by_scene={'A': dict(success=score)})
                        for name, score in [('bounded', 1.), ('coverage_start', 2/3)]},
                  scene_sizes={'A': 3})
    out = robustness(report, rows, 3)
    assert out['routes'] == 1
    assert out['agreement']['bounded']['all_correct'] == 1.
    assert out['agreement']['coverage_start']['inconsistent'] == 1.
    with pytest.raises(ValueError, match='partial'):
        robustness(report, rows[:-1], 3)
    with pytest.raises(ValueError, match='partial'):
        robustness(report, rows[:-1]+[rows[0]], 3)


def test_panel_scorer_accepts_only_declared_treatment(tmp_path):
    from scripts.eval.run_route_panel import FEATURES
    from scripts.eval.score_route_panel import check_conditions, MODES

    spec = dict(seed=42, panel='panel', policies=list(MODES))
    params = {m: dict(seed=42, dataset='r2r', budget=120, keep_near=False, manifest='raw', panel='panel',
                      run='run', down_limit=3, protocol=1, model='frozen',
                      switches=dict(FEATURES, VISUAL_HISTORY_MODE=m, MEMORY_GAIN=None)) for m in MODES}
    check_conditions(spec, params, 'raw', 'panel', 'run')
    params['bounded']['switches']['QUERY_ORDER'] = 'prefill'
    with pytest.raises(ValueError, match='treatment'):
        check_conditions(spec, params, 'raw', 'panel', 'run')
    params['bounded']['switches']['QUERY_ORDER'] = 'answer_first'
    params['bounded']['seed'] = 314
    with pytest.raises(ValueError, match='settings'):
        check_conditions(spec, params, 'raw', 'panel', 'run')
