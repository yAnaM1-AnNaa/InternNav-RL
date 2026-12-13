from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from internnav.model.utils.landmark_memory import _view
from scripts.eval.interactive_vln import Episode
from scripts.eval.render_memory_tape import image_map, jpeg, render, rgb, selections, unpack
from scripts.eval.score_memory_tape import assess, summarize, thumb_error


class TinyWorld:
    def __init__(self):
        self.sim = self

    def reset(self, position, yaw):
        self.index = 0
        return dict(position=list(position), yaw=yaw)

    def image(self, state):
        return np.full((24, 32, 3), self.index, np.uint8)

    def down_view(self, level):
        return np.full((24, 32, 3), 100+level, np.uint8)

    def step(self, action):
        self.index += 1
        assert action == 'move_forward'
        return dict(position=[0., 0., -float(self.index)], distance=1., yaw=0., collided=False)

    def geodesic(self, position, goal):
        return abs(position[-1]-goal[-1])


def log(mode='bounded'):
    task = Episode('room', '17', (0., 0., 0.), 0., (0., 0., -2.), 'walk', 3., route='r')
    events = [dict(index=i, pose=(float(i), 0., 0.), action='move_forward', info={}, collided=False)
              for i in range(3)]
    del events[-1]['collided']
    events[-1]['action'] = 'done'
    events[0]['info']['queries'] = [dict(frames=[0], instruction='walk', reply='↓', down_replies=['↓', '0 12'])]
    frames = [2, 3, 4] if mode == 'bounded' else [0, 2, 3, 4]
    events[2]['info']['queries'] = [dict(frames=frames, instruction='walk', reply='stop')]
    return dict(uid=task.uid, task=asdict(task), part=1, arm=mode, config=dict(seed=42), seed=task.seed(42),
                events=events, stats=dict(status='done'), positions=[[0., 0., -i] for i in range(3)],
                distances=[2., 1., 0.])


@pytest.mark.parametrize('down', [True, False])
def test_compressed_thumbnail_matches_visual_features_exactly(down):
    frame = np.random.default_rng(3).integers(0, 256, (480, 640, 3), dtype=np.uint8)
    agent = Image.fromarray(frame)
    if not down:
        agent = agent.resize((384, 384))
    raw = _view(SimpleNamespace(image=agent), None).appearance
    small = Image.frombytes('RGB', (8, 6), rgb(frame, down=down))
    assert np.array_equal(_view(SimpleNamespace(image=small), None).appearance, raw)


@pytest.mark.parametrize('mode', ['bounded', 'coverage_start'])
def test_replay_preserves_two_tilts_and_frame_ids(mode, tmp_path):
    row = log(mode)
    for i in (0, 2):
        name = f'{i:04d}.jpg'
        row['events'][i]['rgb'] = name
        Image.fromarray(np.full((24, 32, 3), i, np.uint8)).resize((288, 216)).save(tmp_path/name, quality=80)
    files = image_map(row, tmp_path)
    data = render(TinyWorld(), row, files)
    assert data['jpeg'] == data['tilted'] == 2
    assert unpack(data)[:, 0, 0, 0].tolist() == [0, 101, 102, 1, 2]
    report = summarize([assess(row, data)])
    scores = report['stats']['tilted']['bounded-minus-coverage_start']
    assert scores['age64_upright'] is None
    assert scores['age64_matched'] is None
    assert report['stats']['all']['bounded-minus-coverage_start']['images']['difference'] == -.5
    with pytest.raises(ValueError, match='RGB'):
        render(TinyWorld(), row, {0: 'changed'})
    with pytest.raises(ValueError, match='bytes'):
        unpack(dict(data, sha256='0'))
    del row['events'][0]['rgb']
    with pytest.raises(ValueError, match='schedule'):
        image_map(row, tmp_path)


def test_wrong_pose_or_inferred_frame_count_invalidates_replay():
    row = log()
    img = {0: jpeg(np.zeros((24, 32, 3), np.uint8))}
    data = render(TinyWorld(), row, img)
    with pytest.raises(ValueError, match='ordinary'):
        list(selections(row, dict(data, frames=2, tilted=3), ['bounded']))
    row['events'][1]['pose'] = (3., 0., 0.)
    with pytest.raises(ValueError, match='Pose'):
        render(TinyWorld(), row, img)


def test_rgb_error_requires_real_upright_past_and_handles_absence():
    pixels = np.array([[.1], [.1], [.3], [.6]])
    captures = {0: (0, False), 1: (0, True), 2: (1, False), 3: (2, False)}
    normal = [0, 2, 3]
    assert thumb_error(pixels, normal, captures, [1, 3], age=2) == (1., 0.)
    assert thumb_error(pixels, normal, captures, [0, 3], age=2) == pytest.approx((.1, 1.))
    with pytest.raises(ValueError, match='too early'):
        thumb_error(pixels, normal, captures, [0, 3], age=4)
