import gzip
import json

import numpy as np
import pytest
from PIL import Image

from scripts.dataset_converters.fgr2r_alignment import Clause
from scripts.dataset_converters.iros_decisions import FrameAlignment, align_waypoints, convert, decisions, destination


def clause(text, start, end):
    return Clause(tuple(text.split()), start, end, str(start), str(end))


def test_aligns_entire_waypoint_sequence_in_capture_order():
    waypoints = [[0, 0], [1, 0], [2, 0], [3, 0]]
    poses = [[0, 0], [1.1, 0], [2, 0], [1, 0], [3, 0]]
    alignment = align_waypoints(waypoints, poses, max_waypoint_error_m=0.2)
    assert alignment.frames == (0, 1, 2, 4)
    assert alignment.residuals == pytest.approx((0, 0.1, 0, 0))
    assert align_waypoints(waypoints, poses, max_waypoint_error_m=0.05) is None


def test_alignment_cannot_skip_the_first_or_last_image():
    waypoints = [[0, 0], [1, 0], [2, 0]]
    assert align_waypoints(waypoints, [[2, 0], *waypoints]) is None
    assert align_waypoints(waypoints, [*waypoints, [4, 0]]) is None


def test_destination_retains_only_terminal_landmark_and_its_relation():
    clauses = [
        clause('walk past the kitchen turn right', 0, 1),
        clause('wait next to the blue couch on your right then face the window', 1, 2),
    ]
    assert destination(clauses) == 'Stop next to the blue couch.'
    assert destination([clause('turn right into the office', 0, 1), clause('stop there', 1, 1)]) == 'Go to the office.'
    assert destination([clause('turn right at the sofa', 0, 1), clause('wait there', 1, 1)]) is None
    assert destination([clause('stop at the table and wait there', 0, 1)]) == 'Go to the table.'
    assert destination([clause('stop at the table and then enter the kitchen', 0, 1)]) == 'Stop in the kitchen.'
    assert destination([clause('go to the blue room', 0, 1), clause('walk there', 1, 2)]) is None
    assert destination([clause('stop on your left', 0, 1)]) is None
    assert destination([clause('stop in the room', 0, 1)]) is None


def test_decisions_preserve_nonempty_clauses_and_merge_rotation_at_a_shared_waypoint():
    clauses = [
        clause('leave the lobby', 0, 1),
        clause('turn left', 1, 1),
        clause('through the doorway', 1, 2),
        clause('wait beside the table', 2, 2),
    ]
    goal = destination(clauses)
    assert decisions(clauses, FrameAlignment((0, 4, 10), (0, 0, 0)), goal) == [
        (0, 'NEXT Leave the lobby.'),
        (4, 'NEXT Turn left then walk through the doorway.'),
        (10, 'DONE'),
    ]
    terminal = [clause('climb the stair', 0, 1), clause('wait beside the table', 1, 2)]
    assert decisions(terminal, FrameAlignment((0, 4, 10), (0, 0, 0)), destination(terminal))[-2] == (
        4,
        'NEXT Stop beside the table.',
    )
    assert decisions([clause('there', 0, 1), *terminal[1:]], FrameAlignment((0, 4, 10), ()), goal) is None


def _fixture(tmp_path):
    scene, route = 'SceneTrain', '37'
    routes, connectivity = tmp_path / 'routes', tmp_path / 'connectivity'
    track = routes / scene / route
    track.mkdir(parents=True)
    connectivity.mkdir()
    path = ['a', 'b', 'c']
    positions = [[0, 0, -1], [1, 0, -1], [2, 0, -1]]
    assert len(positions) == len(path)
    nodes = []
    for viewpoint, (x, y, z) in zip(path, positions):
        pose = [0.0] * 16
        pose[3], pose[7], pose[11] = x, -z, y + 1.5
        nodes.append(dict(image_id=viewpoint, included=True, height=1.5, pose=pose))
    (connectivity / f'{scene}_connectivity.json').write_text(json.dumps(nodes), encoding='utf-8')
    literals = [
        ['leave the lobby', 'wait next to the blue couch'],
        ['walk through the doorway', 'go to the reading chair'],
    ]
    instructions = ['. '.join(piece.capitalize() for piece in chunks) + '.' for chunks in literals]
    episodes = tmp_path / 'official.json.gz'
    rows = [
        dict(
            episode_id=i + 1,
            trajectory_id=int(route),
            scene_id=f'mp3d/{scene}/{scene}.glb',
            instruction={'instruction_text': text},
            reference_path=positions,
        )
        for i, text in enumerate(instructions)
    ]
    with gzip.open(episodes, 'wt', encoding='utf-8') as stream:
        json.dump(dict(episodes=rows), stream)
    fgr2r = tmp_path / 'fgr2r.json'
    annotation = dict(
        scan=scene,
        path_id=int(route),
        path=path,
        instructions=instructions,
        new_instructions=repr([[phrase.split() for phrase in chunks] for chunks in literals]),
        chunk_view=[[[1, 2], [2, 3]]] * 2,
    )
    fgr2r.write_text(json.dumps([annotation]), encoding='utf-8')
    xy = np.array([[0.0, 1.0], [1.0, 1.0], [2.0, 1.0]])
    poses = np.column_stack((np.linspace(0, 2, 5), np.ones(5), np.zeros(5)))
    np.savez(track / 'state.npz', poses=poses, reference=xy)
    np.save(track / 'rgb.npy', np.broadcast_to(np.arange(5, dtype=np.uint8)[:, None, None, None], (5, 4, 4, 3)))
    manifest = dict(
        scene_id=scene,
        route_id=route,
        eligible=True,
        status='success',
        frames=len(poses),
        reference_xy=xy.tolist(),
        instructions=[dict(episode_id=str(i + 1), instruction=text) for i, text in enumerate(instructions)],
    )
    failed = dict(scene_id=scene, route_id='38', eligible=False, status='failure', reason='timed out')
    (track.parent / 'manifest.jsonl').write_text(
        ''.join(json.dumps(row) + '\n' for row in [manifest, failed]), encoding='utf-8'
    )
    splits = tmp_path / 'splits.json'
    splits.write_text(json.dumps(dict(train=[scene], dev=[], test=[], calibration=['Calibration'])), encoding='utf-8')
    return dict(
        routes=routes,
        episodes=episodes,
        fgr2r=fgr2r,
        connectivity=connectivity,
        splits=splits,
        output=tmp_path / 'dataset',
    )


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def test_export(tmp_path):
    from scripts.train.train_goal_lora import examples

    paths = _fixture(tmp_path)
    summary = convert(**paths)
    output = paths['output']
    assert summary['splits']['train']['totals'] == dict(routes=2, episodes=2, decisions=6)
    assert summary['splits']['train']['route_status'] == dict(kept=1, recording_failed=1)
    train = _read_jsonl(output / 'train.jsonl')
    assert [row['goal'] for row in train] == ['Stop next to the blue couch.', 'Go to the reading chair.']
    assert all(set(row) == {'goal', 'scene_id', 'route_id', 'episode_id', 'steps'} for row in train)
    assert all(row['steps'][-1]['target'] == 'DONE' for row in train)
    assert [step['image'] for step in train[0]['steps']] == [step['image'] for step in train[1]['steps']]
    assert len(list((output / 'frames').rglob('*.png'))) == 3
    with Image.open(output / train[0]['steps'][-1]['image']) as image:
        assert image.getpixel((0, 0)) == (4, 4, 4)
    loaded = list(examples(output / 'train.jsonl'))
    assert [example.target for example in loaded][-1] == 'DONE'
    assert len(loaded[-1].history) == 2
    alignment = _read_jsonl(output / 'alignment.jsonl')
    assert alignment[0]['waypoint_frames'] == [0, 2, 4]
    assert alignment[0]['instructions'][0]['frame_spans'] == [[0, 2], [2, 4]]
    assert 'reference_xy' not in (output / 'alignment.jsonl').read_text(encoding='utf-8')
    assert not _read_jsonl(output / 'dev.jsonl') and not _read_jsonl(output / 'test.jsonl')
    assert summary['calibration_scenes_excluded'] == 1


def test_split_overlap(tmp_path):
    paths = _fixture(tmp_path)
    paths['splits'].write_text(
        json.dumps(dict(train=['SceneTrain'], dev=['SceneTrain'], test=[], calibration=[])), encoding='utf-8'
    )
    with pytest.raises(ValueError, match='Duplicate scene'):
        convert(**paths)
    assert not paths['output'].exists()


def test_end_gate(tmp_path):
    paths = _fixture(tmp_path)
    state_path = paths['routes'] / 'SceneTrain' / '37' / 'state.npz'
    with np.load(state_path, allow_pickle=False) as state:
        reference, poses = state['reference'], state['poses']
    poses[-1, 0] = 3.2
    np.savez(state_path, poses=poses, reference=reference)
    summary = convert(**paths)
    assert summary['splits']['train']['route_status']['frame_alignment_failed'] == 1
    assert not _read_jsonl(paths['output'] / 'train.jsonl')
    assert not (paths['output'] / 'frames').exists()
