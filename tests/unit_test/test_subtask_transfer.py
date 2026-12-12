"""CPU regressions for causal instruction-transfer replay."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.eval.record_irostraj import seed_at
from scripts.eval.subtask_transfer import METHODS, evaluate, read_predictions, select_routes


INDICES = (0, 2, 4, 6, 8, 12)
ANSWERS = ('NEXT Continue straight.', 'DONE', 'arbitrary output', 'NEXT Halt here.',
           'NEXT Continue straight.', 'BLOCKED')


def _jsonl(path, rows):
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    return path


def _episode(scene, route, episode):
    return {
        'scene_id': scene,
        'route_id': route,
        'episode_id': episode,
        'goal': 'Go to the destination.',
        'steps': [
            {'image': f'frames/{scene}/{route}/{frame:06d}.png',
             'target': 'DONE' if frame == INDICES[-1] else 'NEXT Follow the expert path.',
             'outcome': None if frame == INDICES[-1] else 'stop'}
            for frame in INDICES
        ],
    }


def _predictions(episode, answers=ANSWERS, *, label='adapter:/remote/goal_pair.pt', mode='self_history'):
    return [
        dict(adapter=label, mode=mode, scene_id=episode['scene_id'], route_id=episode['route_id'],
             episode_id=episode['episode_id'], step_index=offset, generated=raw,
             expected=step['target'], goal=episode['goal'], reference_image=step['image'])
        for offset, (step, raw) in enumerate(zip(episode['steps'], answers))
    ]


def _record(root, scene, route, episode_ids):
    folder = root / scene / route
    folder.mkdir(parents=True)
    rgb = np.broadcast_to(np.arange(13, dtype=np.uint8)[:, None, None, None], (13, 2, 3, 3))
    poses = np.column_stack((np.arange(13) * 0.2, np.zeros((13, 2))))
    np.save(folder / 'rgb.npy', rgb)
    np.savez(folder / 'state.npz', poses=poses)
    return {
        'scene_id': scene,
        'route_id': route,
        'eligible': True,
        'instructions': [{'episode_id': episode, 'instruction': f'Full R2R for episode {episode}.'}
                         for episode in episode_ids],
    }


class MockAgent:
    device = 'cpu'
    s1_steps = 4
    _planning_memory = _trajectory_selector = None

    def __init__(self):
        self.model = self
        self._s1_inputs = self
        self.calls = []
        self.runs = []
        self.s1_noise = SimpleNamespace(mode='independent', reset=lambda: None)
        self.query_order = 'answer_first'

    def reset(self):
        self._visual_history = SimpleNamespace(anchor=None, _recent=[])
        self.runs.append([])

    def get_system1_type(self):
        return 'nextdit_async'

    def step_no_infer(self, rgb, depth, pose):
        assert depth is pose is None
        frame = int(rgb[0, 0, 0])
        self.runs[-1].append(frame)
        self._visual_history._recent.append(frame)

    def step_s2(self, rgb, depth, pose, instruction, intrinsic, *, frame):
        assert depth is pose is intrinsic is None
        assert self.query_order == 'prefill'
        assert self._visual_history.anchor is None
        assert self._visual_history._recent == list(range(frame + 1))
        assert frame == int(rgb[0, 0, 0])
        self._visual_history.anchor = frame
        self.calls.append({'frame': frame, 'instruction': instruction, 'history': tuple(self.runs[-1])})
        stop = instruction == 'Halt here.' or (instruction == 'Go to the destination.' and frame == 2)
        self.llm_output = 'STOP' if stop else '120 100'
        return ([0], None, None) if stop else (None, instruction, [100, 120])

    def prepare(self, plan, rgb, depth, *, nextdit):
        assert nextdit and depth is None and plan.rgb_memory is rgb
        return rgb, None

    def generate_traj(self, latent, inputs, *, generator, num_sample_trajs, trajectory_noise, num_inference_steps):
        assert num_sample_trajs == 32 and num_inference_steps == 4 and trajectory_noise is self.s1_noise
        assert inputs[0, 0, 0] == self.calls[-1]['frame'] and latent == self.calls[-1]['instruction']
        self.calls[-1]['seed'] = generator.initial_seed()
        self.calls[-1]['noise'] = torch.randn(3, generator=generator).tolist()
        raw = torch.zeros((32, 32, 3))
        raw[..., 0] = 0.2
        if latent == 'Go to the destination.':
            raw[..., 1] = 0.08
        return raw


def test_replays_raw_history_and_transfers_only_the_chosen_instruction(tmp_path):
    episodes, predictions = [], []
    raw = tmp_path / 'raw'
    for scene in ('scene_a', 'scene_b'):
        manifest = _record(raw, scene, '7', ['2', '10'])
        _jsonl(raw / scene / 'manifest.jsonl', [manifest])
        primary = _episode(scene, '7', '2')
        episodes.extend((_episode(scene, '7', '10'), primary))
        predictions.extend(_predictions(primary))
        predictions.extend(_predictions(primary, mode='teacher'))
    args = SimpleNamespace(
        seed=42, device='cpu', model='mock', limit_per_scene=8, bootstrap_replicates=20,
        episodes=_jsonl(tmp_path / 'episodes.jsonl', episodes), routes=raw,
        predictions=_jsonl(tmp_path / 'predictions.jsonl', predictions), adapter='goal_pair.pt',
    )
    agent = MockAgent()
    report = evaluate(args, agent_factory=lambda _: agent)
    assert report['route_count'] == report['scene_count'] == 2
    assert report['adapter'] == 'adapter:/remote/goal_pair.pt'
    assert report['query_order'] == 'prefill'
    assert agent.runs == [list(range(13))] * (2 * len(METHODS))
    first = report['routes'][0]
    assert first['episode_id'] == '2'
    initial, early_done, invalid, s2_stop, resumed, terminal = first['decisions']
    assert initial['first_action'] and not initial['after_early_done']
    assert initial['methods']['direct']['instruction'] == 'Go to the destination.'
    assert initial['methods']['generated']['instruction'] == 'Continue straight.'
    assert initial['methods']['expert_subtask']['instruction'] == 'Follow the expert path.'
    assert initial['methods']['full_r2r']['instruction'] == 'Full R2R for episode 2.'
    assert initial['frame_seed'] == seed_at(42, 'scene_a', '7', 0)
    assert initial['methods']['generated']['expert_station_error_m']['0.5'] == pytest.approx(0.0, abs=1e-8)
    assert initial['methods']['direct']['expert_station_error_m']['0.5'] > 0.08
    assert early_done['methods']['generated']['status'] == 'DONE'
    assert early_done['methods']['direct']['status'] == 'S2_STOP'
    assert invalid['after_early_done'] and invalid['methods']['generated']['status'] == 'INVALID'
    assert s2_stop['methods']['generated']['status'] == 'S2_STOP'
    assert resumed['after_early_done'] and resumed['methods']['generated']['after_s2_stop']
    assert resumed['methods']['generated']['expert_station_error_m']['1.0'] is None
    assert terminal['methods']['generated']['status'] == 'BLOCKED'
    assert terminal['methods']['expert_subtask']['status'] == 'NO_EXPERT_NEXT'

    for index in (0, 8):
        calls = [item for item in agent.calls if item['frame'] == index][:len(METHODS)]
        assert len(calls) == len(METHODS)
        assert len({item['seed'] for item in calls}) == 1
        assert len({tuple(item['noise']) for item in calls}) == 1

    strata = report['strata']
    assert strata['all']['decisions'] == 12
    assert strata['expert_next']['decisions'] == 10
    assert strata['first_action']['decisions'] == 2
    assert strata['after_early_done']['decisions'] == 8
    assert strata['all']['coverage']['generated']['status_counts'] == {
        'TRAJECTORY': 4, 'DONE': 2, 'INVALID': 2, 'S2_STOP': 2, 'BLOCKED': 2,
    }
    summary = strata['all']['expert_station_error_m']
    assert summary['0.5']['all_methods']['matched_frames'] == 4
    assert summary['1.0']['all_methods']['matched_frames'] == 2
    paired = summary['0.5']['generated_pairs']['direct']
    assert paired['matched_scenes'] == paired['matched_routes'] == 2
    assert paired['paired_differences_m']['generated_minus_direct']['ci95'][1] < 0.0
    json.dumps(report, allow_nan=False)


def test_hashed_route_sample_and_lowest_episode_do_not_depend_on_predictions(tmp_path):
    scene = 'test_scene'
    keys = ('7', '19', '2')
    routes = [_episode(scene, key, episode) for key in keys for episode in ('10', '2')]
    episodes = _jsonl(tmp_path / 'episodes.jsonl', reversed(routes))
    expected = sorted(keys, key=lambda key: hashlib.sha256(key.encode()).digest())[:2]
    selected = select_routes(episodes, 2)
    assert [(route.route_id, route.episode_id) for route in selected] == [(key, '2') for key in expected]
    # Predictions for another episode or route cannot cause fallback to a different sample.
    unselected = next(episode for episode in routes if
                      episode['route_id'] == expected[0] and episode['episode_id'] == '10')
    predictions = _jsonl(tmp_path / 'predictions.jsonl', _predictions(unselected))
    assert read_predictions(predictions, 'goal_pair.pt', selected)[0] == {}


def test_reads_windows_adapter_basename_and_rejects_conflicting_reference(tmp_path):
    episode = _episode('scene', '1', '5')
    episodes = _jsonl(tmp_path / 'episodes.jsonl', [episode])
    selected = select_routes(episodes, 8)
    windows = r'adapter:C:\checkpoints\goal_pair.pt'
    rows = _predictions(episode, label=windows)
    path = _jsonl(tmp_path / 'predictions.jsonl', rows)
    predictions, chosen = read_predictions(path, 'goal_pair.pt', selected)
    assert chosen == windows
    assert predictions[('scene', '1', '5', 0)].instruction == 'Continue straight.'
    rows[0]['reference_image'] = 'frames/scene/1/000004.png'
    _jsonl(path, rows)
    with pytest.raises(ValueError, match='chosen episode disagree'):
        read_predictions(path, 'goal_pair.pt', selected)
