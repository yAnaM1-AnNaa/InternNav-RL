import json

import pytest

from scripts.dataset_converters.fgr2r_alignment import FGR2RIndex, load_matterport_viewpoints


SCAN = '7y3sRwLe3Va'
PATH = ['lobby', 'door', 'hall']
INSTRUCTION = 'Walk to the door. Turn right. Stop in the hall.'
TOKENS = [[['walk', 'to', 'the', 'door'], ['turn', 'right'], ['stop', 'in', 'the', 'hall']]]
BOUNDS = [[[1, 2], [2, 2], [2, 3]]]


def route(**updates):
    return (
        dict(
            scan=SCAN,
            path_id=4,
            path=PATH,
            instructions=[INSTRUCTION],
            new_instructions=repr(TOKENS),
            chunk_view=BOUNDS,
        )
        | updates
    )


def episode(**updates):
    return (
        dict(
            episode_id=99,
            trajectory_id=4,
            scene_id=rf'mp3d\{SCAN}\{SCAN}.glb',
            instruction={'instruction_text': INSTRUCTION},
        )
        | updates
    )


def test_uses_trajectory_id_and_original_instruction_without_pose(tmp_path):
    fgr2r = tmp_path / 'FGR2R_train.json'
    fgr2r.write_text(json.dumps([route()]), encoding='utf-8')
    alignment = FGR2RIndex.from_json(fgr2r).align_episode(
        episode(instruction={'instruction_text': '  ' + INSTRUCTION.upper().replace('. ', '.\n')})
    )
    assert alignment.reliable
    assert alignment.path_id == 4
    assert alignment.instruction_index == 0
    assert alignment.reference_status == 'unavailable'
    assert [(c.start_index, c.end_index, c.start_viewpoint, c.end_viewpoint) for c in alignment.clauses] == [
        (0, 1, 'lobby', 'door'),
        (1, 1, 'door', 'door'),
        (1, 2, 'door', 'hall'),
    ]
    assert alignment.clauses[1].tokens == ('turn', 'right')


def test_route_identity_requires_both_scan_and_independent_route_evidence():
    index = FGR2RIndex([route(), route(path_id=5, path=['hall', 'door', 'lobby'])])
    assert index.align(SCAN, instruction=INSTRUCTION).status == 'unmatched'
    assert index.align('differentScan', path_id=4, instruction=INSTRUCTION).status == 'unmatched'
    assert index.align(SCAN, path_id='4', instruction=INSTRUCTION).reliable
    assert index.align(SCAN, viewpoint_path=PATH, instruction=INSTRUCTION).reliable
    assert index.align(SCAN, path_id=5, viewpoint_path=PATH, instruction=INSTRUCTION).status == 'conflict'


def test_wont_transfer_annotations_for_rewritten_direction_or_ambiguous_text():
    index = FGR2RIndex([route()])
    rewritten = index.align_episode(episode(instruction={'instruction_text': INSTRUCTION.replace('right', 'left')}))
    assert rewritten.status == 'route_only'
    assert rewritten.reason == 'instruction_changed'
    assert not rewritten.reliable
    assert rewritten.viewpoints == tuple(PATH)
    assert not rewritten.clauses
    assert index.align_episode(episode(instruction=None)).reason == 'instruction_missing'

    duplicates = FGR2RIndex([route(instructions=[INSTRUCTION] * 2, new_instructions=TOKENS * 2, chunk_view=BOUNDS * 2)])
    assert duplicates.align_episode(episode()).status == 'ambiguous'


def test_missing_fourth_annotation_does_not_shift_first_three():
    index = FGR2RIndex(
        [
            route(
                instructions=[INSTRUCTION, 'Second.', 'Third.', 'Fourth.'],
                new_instructions=TOKENS * 3,
                chunk_view=BOUNDS * 3,
            ),
        ]
    )
    assert index.align(SCAN, path_id=4, instruction='Third.').instruction_index == 2
    fourth = index.align(SCAN, path_id=4, instruction='Fourth.')
    assert fourth.status == 'route_only'
    assert fourth.reason == 'annotation_missing_or_invalid'
    assert fourth.instruction_index == 3
    assert not fourth.clauses


@pytest.mark.parametrize(
    'bounds',
    [[], [[[1, 2], [2, 4], [4, 4]]], [[[1, 2], [1, 2], [2, 3]]], [[[1, 2], [2, 2], [2, 2]]]],
)
def test_invalid_human_boundaries_never_produce_partial_supervision(bounds):
    alignment = FGR2RIndex([route(chunk_view=bounds)]).align_episode(episode())
    assert alignment.status == 'route_only'
    assert not alignment.clauses


def test_reference_coordinates_need_independent_ordered_geometry(tmp_path):
    coordinates = [[0, 0, -2], [1, 0, -3], [2, 0, -4]]
    nodes = []
    for viewpoint, (x, y, z) in zip(PATH, coordinates):
        pose = [0] * 16
        pose[3], pose[7], pose[11] = x, -z, y + 1.5
        nodes.append({'image_id': viewpoint, 'included': True, 'height': 1.5, 'pose': pose})
    (tmp_path / f'{SCAN}_connectivity.json').write_text(json.dumps(nodes), encoding='utf-8')

    fgr_only = FGR2RIndex([route()]).align_episode(episode(reference_path=coordinates))
    assert fgr_only.reliable
    assert fgr_only.reference_status == 'unverified'

    index = FGR2RIndex([route()], viewpoint_positions=load_matterport_viewpoints(tmp_path))
    verified = index.align_episode(episode(reference_path=coordinates))
    assert verified.reliable
    assert verified.reference_status == 'verified'
    assert verified.max_horizontal_error_m == 0
    assert verified.max_vertical_error_m == 0

    shifted = [coordinates[0], [1.11, 0, -3], coordinates[2]]
    reordered = [coordinates[1], coordinates[0], coordinates[2]]
    wrong_floor = [coordinates[0], [1, 2, -3], coordinates[2]]
    invalid = [coordinates[0], [float('nan'), 0, -3], coordinates[2]]
    for path in (shifted, reordered, wrong_floor, invalid, coordinates[:2]):
        result = index.align_episode(episode(reference_path=path))
        assert result.reliable
        assert result.reference_status == 'mismatch'
