"""Build destination-conditioned decisions from IROS recordings and FGR2R labels."""

import argparse
import gzip
import json
import math
import re
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from scripts.dataset_converters.fgr2r_alignment import FGR2RIndex, load_matterport_viewpoints


SPLITS = ('train', 'dev', 'test')
TERMINATE = re.compile(r'\b(?:stop(?! sign\b)|wait|stand|stay|pause|finish)\b')
MOVE = re.compile(r'\b(?:walk|go|head|move|proceed|step|cross|continue|approach|enter|reach)\b')
LATER_MOVEMENT = re.compile(
    r'(?:[,;.]\s*|\b(?:and|then)\s+)(?:(?:then|immediately|again)\s+)*'
    r'(?:walk|go|head|move|continue|proceed|enter|cross|exit|leave)\b'
)
RELATION = (
    r'in front of|on top of|at the foot of|to the (?:left|right) of|next to|'
    r'close to|inside(?: of)?|beside|behind|between|underneath|under|near|by|at|in|on'
)
DEICTIC_STOP = re.compile(r'(?:stop|wait|stand|stay|pause)(?: and (?:stop|wait))?(?: (?:right |just )?(?:there|here))?')
ROTATE = re.compile(r'(?:(?:turn|look|face|take a) (?:slightly |sharply )?(?:left|right|around|back|forward))')
TERMINAL_PREFIX = re.compile(r'^(?:stop|wait|stand|stay|pause)\b')
NAVIGATION = re.compile(
    r'\b(?:walk|go|head|move|proceed|step|cross|continue|approach|enter|reach|pass|exit|leave|take|turn|'
    r'climb|follow|find|veer|stop|wait|stand|stay|left|right|straight|forward|upstairs|downstairs)\b'
)
MOVEMENT_FRAGMENT = re.compile(r'^(?:up|down|through|along|across|past|into|out of|towards?) (?:the |a |an )?\w')


@dataclass(frozen=True)
class FrameAlignment:
    frames: tuple[int, ...]
    residuals: tuple[float, ...]


def align_waypoints(reference, poses, *, max_waypoint_error_m=1.0, max_start_error_m=0.6, max_end_error_m=1.0):
    """Minimize total squared waypoint residual with strictly increasing frame IDs.

    Endpoints are pinned to the first and last captured observations. Applying
    the distance gates in the DP preserves feasible paths even when the ungated
    least-squares solution would select one very distant frame.
    """
    reference, poses = np.asarray(reference, dtype=float), np.asarray(poses, dtype=float)
    if any(points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all() for points in (reference, poses)):
        raise ValueError('Expected finite planar waypoint and frame positions')
    if len(reference) < 2 or len(poses) < len(reference):
        return None
    distances = np.linalg.norm(reference[:, None, :] - poses[None, :, :], axis=2)
    if distances[0, 0] > max_start_error_m or distances[-1, -1] > max_end_error_m:
        return None

    waypoint_count, frame_count = distances.shape
    previous = np.full(frame_count, np.inf)
    previous[0] = distances[0, 0] ** 2
    predecessors = np.full(distances.shape, -1, dtype=int)
    for waypoint in range(1, waypoint_count):
        current = np.full(frame_count, np.inf)
        best_cost, best_index = np.inf, -1
        terminal = waypoint == waypoint_count - 1
        for frame in range(1, frame_count):
            if previous[frame - 1] < best_cost:
                best_cost, best_index = previous[frame - 1], frame - 1
            if terminal and frame != frame_count - 1:
                continue
            residual = distances[waypoint, frame]
            tolerance = max_end_error_m if terminal else max_waypoint_error_m
            if best_index >= 0 and residual <= tolerance:
                current[frame] = best_cost + residual**2
                predecessors[waypoint, frame] = best_index
        previous = current
    if not np.isfinite(previous[-1]):
        return None

    frames = [frame_count - 1]
    for waypoint in range(waypoint_count - 1, 0, -1):
        frames.append(int(predecessors[waypoint, frames[-1]]))
    frames.reverse()
    residuals = tuple(float(distances[waypoint, frame]) for waypoint, frame in enumerate(frames))
    return FrameAlignment(tuple(frames), residuals)


def _clause_text(tokens):
    text = ' '.join(tokens).casefold()
    text = re.sub(r'\s+([,.;:!?])', r'\1', text).strip(' ,.;:!?')
    return re.sub(r'^(?:(?:and|then|again)\s+)+', '', text)


def _landmark(text):
    text = re.sub(r'\b(?:in front of|behind|ahead of|next to) you\b', '', text)
    text = re.split(
        r'[,;.!?]|\b(?:then|until|before|once|when|you|there|here|facing|face|walk|turn|wait|look)\b|'
        r'\bstop\b(?! sign\b)|\b(?:on|to|at) (?:your|the) (?:left|right)(?! of\b)|'
        r'\b(?:up|down|along) (?:the |a )?(?:stair(?:case)?|hall(?:way)?|corridor|path)\b',
        text,
        maxsplit=1,
    )[0].strip()
    text = re.sub(r'\s+(?:and|or|with|in|on|at|to|of|the|a|an)$', '', text)
    text = re.sub(r'^(?:this|that|these|those|its) ', 'the ', text)
    name = re.sub(r'^(?:a|an|the|your) ', '', text)
    if (
        not re.fullmatch(r"[a-z][a-z0-9' -]*(?: [0-9]+)?", name)
        or len(name.split()) > 10
        or len(name) > 70
        or name
        in {
            'it',
            'one',
            'there',
            'here',
            'left',
            'right',
            'side',
            'end',
            'top',
            'bottom',
            'middle',
            'corner',
            'other side',
            'next',
            'front',
            'back',
            'area',
            'room',
            'spot',
            'place',
            'room on',
            'the',
        }
    ):
        return None
    if name.split()[-1] in {'as', 'be', 'go', 'get', 'see', 'will', 'would', 'have', 'do', 'that', 'this', 'just'}:
        return None
    if re.search(r'\b(?:go|proceed|move|continue|enter|reach|your|straight|ahead)\b', name):
        return None
    return text if text.startswith(('a ', 'an ', 'the ')) else 'the ' + name


def _location_goal(relation, landmark):
    name = _landmark(landmark)
    if not name:
        return None
    if relation in {'', 'at', 'to', 'into', 'toward', 'towards'}:
        return f'Go to {name}.'
    if relation == 'between' and ' and ' not in name:
        return None
    return f'Stop {relation} {name}.'


def _stop_goal(suffix):
    suffix = re.sub(r'^(?:(?:just|right|directly|immediately) +)+', '', suffix.strip(' ,'))
    relation = re.match(rf'({RELATION})\s+(.+)', suffix)
    if relation:
        return _location_goal(*relation.groups())
    arrival = re.match(
        r'(?:once|when|as soon as|until) (?:you )?(?:just )?(reach|get to|arrive at|enter|be|are) (.+)',
        suffix,
    )
    if arrival:
        action, landmark = arrival.groups()
        if action in ('be', 'are'):
            return _stop_goal(landmark)
        return _location_goal('in' if action == 'enter' else 'at', landmark)
    return None


def destination(clauses):
    """Extract one destination from language anchored at the final R2R waypoint."""
    if not clauses:
        return None
    end = clauses[-1].end_index
    for clause in reversed(clauses):
        if clause.end_index != end:
            break
        text = _clause_text(clause.tokens)
        text = re.sub(r'\s+(?:and|then) (?:stop|wait)(?: (?:there|here))?$', '', text)
        stops = [marker for marker in TERMINATE.finditer(text) if not LATER_MOVEMENT.search(text[marker.end() :])]
        if stops:
            terminal = stops[-1]
            suffix = text[terminal.end() :].strip(' ,')
            goal = _stop_goal(suffix)
            if goal:
                return goal
            if suffix and not DEICTIC_STOP.fullmatch(text[terminal.start() :]) and not suffix.startswith('and face '):
                return None
            text = text[: terminal.start()].strip(' ,')
            text = re.sub(r'\s+(?:and|then)$', '', text)
        if (
            not text
            or ROTATE.fullmatch(text)
            or re.fullmatch(r'(?:turn|face|look)\b.*', text)
            and clause.start_index == end
        ):
            continue

        # An explicit arrival verb or preposition can name the destination in
        # the last moving clause when the terminal clause simply says to stop.
        arrival = re.search(r'\b(?:until|till) (?:you )?(?:get to|reach|arrive at|enter) (.+)', text)
        if arrival and not LATER_MOVEMENT.search(arrival.group(1)):
            return _location_goal('at', arrival.group(1))
        move = list(MOVE.finditer(text))
        last_move = move[-1] if move else None
        if last_move and last_move.group() in {'enter', 'reach', 'approach'}:
            after_move = text[last_move.end() :].strip()
            if not re.match(r'^(?:through|the next|to)\b', after_move):
                goal = _location_goal('in' if last_move.group() == 'enter' else 'at', after_move)
                if goal:
                    return goal
        if last_move or re.search(r'\bturn\b.*\binto\b', text):
            start = last_move.end() if last_move else 0
            targets = re.finditer(r'\b(into|towards?|to) (?!the (?:left|right)\b|your\b)', text[start:])
            for target in reversed(list(targets)):
                landmark = text[start + target.end() :]
                if not re.search(r'\b(?:past|through|across)\b', landmark):
                    goal = _location_goal(target.group(1), landmark)
                    if goal:
                        return goal
        return None
    return None


def decisions(clauses, frame_alignment, goal):
    """Use each positive-length clause's start frame, with final DONE pinned."""
    output, pending = [], []
    final_waypoint = clauses[-1].end_index
    for clause in clauses:
        start, end = clause.start_index, clause.end_index
        text = _clause_text(clause.tokens)
        if start == end:
            if ROTATE.fullmatch(text):
                if start < final_waypoint:
                    pending.append(text)
                elif output:
                    frame, previous = output[-1]
                    output[-1] = (frame, previous.rstrip('.') + ' then ' + text + '.')
            continue
        if DEICTIC_STOP.fullmatch(text) or re.fullmatch(r'(?:go|walk|move) (?:there|here)', text):
            if end != final_waypoint:
                return None
            text = goal.rstrip('.').casefold()
        elif TERMINAL_PREFIX.match(text) and end == final_waypoint:
            text = goal.rstrip('.').casefold()
        elif MOVEMENT_FRAGMENT.match(text):
            text = 'walk ' + text
        parts = [*pending, text.strip()]
        pending.clear()
        if parts[-1] in {'', 'walk', 'go', 'turn', 'move', 'there', 'here'} or not NAVIGATION.search(parts[-1]):
            return None
        instruction = ' then '.join(parts)
        output.append((frame_alignment.frames[start], instruction[0].upper() + instruction[1:] + '.'))
    if not output or any(len(text) > 145 or not re.fullmatch(r"[A-Za-z0-9 ,.:'!?/()-]+", text) for _, text in output):
        return None
    return [(frame, 'NEXT ' + text) for frame, text in output] + [(frame_alignment.frames[-1], 'DONE')]


def _scene_splits(file):
    groups = json.loads(file.read_text(encoding='utf-8'))
    if not isinstance(groups, dict) or set(groups) != {*SPLITS, 'calibration'}:
        raise ValueError('Expected train, dev, test and calibration scene lists')
    assigned = set()
    for split, scenes in groups.items():
        if not isinstance(scenes, list) or not all(
            isinstance(scene, str) and re.fullmatch(r'[A-Za-z0-9_]+', scene) for scene in scenes
        ):
            raise ValueError(f'Invalid scene list in {split}')
        if assigned.intersection(scenes) or len(set(scenes)) != len(scenes):
            raise ValueError(f'Duplicate scene in {split}')
        assigned.update(scenes)
    return groups


def _official_episodes(file):
    groups = defaultdict(dict)
    with gzip.open(file, 'rt', encoding='utf-8') as stream:
        for episode in json.load(stream)['episodes']:
            key = PurePosixPath(episode['scene_id']).stem, str(episode['trajectory_id'])
            episode_id = str(episode['episode_id'])
            if episode_id in groups[key]:
                raise ValueError(f'Duplicate official episode {key}/{episode_id}')
            groups[key][episode_id] = episode
    return groups


def _reference_xy(episode):
    return np.asarray(episode['reference_path'], dtype=float)[:, [0, 2]] * [1, -1]


def _same_positions(a, b):
    return a.shape == b.shape and np.allclose(a, b, atol=1e-4, rtol=0)


def _write_jsonl(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')


def _write_frames(rgb, prefix, frames, output):
    (output / prefix).mkdir(parents=True, exist_ok=True)
    for frame in sorted(frames):
        target = output / prefix / f'{frame:06d}.png'
        tmp = target.with_suffix('.tmp')
        Image.fromarray(rgb[frame]).save(tmp, format='PNG', compress_level=2)
        tmp.replace(target)


def _route_examples(manifest, scene_root, split, indexed, index, output, limits):
    scene, route = manifest['scene_id'], str(manifest['route_id'])
    audit = dict(split=split, scene_id=scene, route_id=route, instructions=[])
    if manifest.get('status') not in (None, 'success'):
        return [], dict(audit, status='recording_failed')
    if manifest.get('eligible') is not True or manifest.get('status') != 'success':
        return [], dict(audit, status='recording_ineligible')
    if not indexed:
        return [], dict(audit, status='official_route_missing')

    results, seen_episodes = [], set()
    for row in manifest.get('instructions', []):
        episode_id = str(row['episode_id'])
        if episode_id in seen_episodes:
            raise ValueError(f'Duplicate episode {scene}/{route}/{episode_id} in route manifest')
        seen_episodes.add(episode_id)
        episode = indexed.get(episode_id)
        item = dict(episode_id=episode_id)
        audit['instructions'].append(item)
        if not episode or episode['instruction']['instruction_text'].strip() != row['instruction'].strip():
            item['status'] = 'official_instruction_mismatch'
            continue
        match = index.align_episode(episode)
        if not match.reliable:
            item['status'] = match.reason
            continue
        if match.reference_status != 'verified':
            item['status'] = 'reference_' + match.reference_status
            continue
        goal = destination(match.clauses)
        if goal is None:
            item['status'] = 'no_destination'
            continue
        item.update(status='annotation_eligible', instruction_index=match.instruction_index)
        results.append((item, episode, match.clauses, goal))
    if not results:
        return [], dict(audit, status='no_eligible_instruction')

    reference = _reference_xy(results[0][1])
    route_dir = scene_root / route
    state_file, rgb_file = route_dir / 'state.npz', route_dir / 'rgb.npy'
    if not state_file.is_file() or not rgb_file.is_file():
        return [], dict(audit, status='recording_files_missing')
    with np.load(state_file, allow_pickle=False) as state:
        poses = state['poses']
        state_reference = state['reference']
    if not _same_positions(reference, state_reference) or not _same_positions(
        reference, np.asarray(manifest['reference_xy'], dtype=float)
    ):
        return [], dict(audit, status='recording_reference_mismatch')
    frames = manifest['frames']
    if poses.shape != (frames, 3) or not np.isfinite(poses).all():
        return [], dict(audit, status='recording_pose_mismatch')

    audit['frame_count'] = frames
    frame_match = align_waypoints(reference, poses[:, :2], **limits)
    if frame_match is None:
        return [], dict(audit, status='frame_alignment_failed')
    audit.update(waypoint_frames=frame_match.frames, waypoint_residual_m=frame_match.residuals)
    rgb = np.load(rgb_file, allow_pickle=False, mmap_mode='r')
    if rgb.ndim != 4 or rgb.shape[0] != frames or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
        return [], dict(audit, status='recording_rgb_mismatch')

    examples = []
    needed_frames = set()
    prefix = Path('frames') / scene / route
    for item, episode, clauses, goal in results:
        if not _same_positions(reference, _reference_xy(episode)):
            item['status'] = 'official_reference_mismatch'
            continue
        labels = decisions(clauses, frame_match, goal)
        if not labels:
            item['status'] = 'invalid_decision'
            continue
        item.update(
            status='kept',
            waypoint_spans=[(clause.start_index, clause.end_index) for clause in clauses],
            frame_spans=[
                (frame_match.frames[clause.start_index], frame_match.frames[clause.end_index]) for clause in clauses
            ],
            decision_frames=[frame for frame, _ in labels],
        )
        steps = []
        for frame, label in labels:
            step = dict(image=(prefix / f'{frame:06d}.png').as_posix(), target=label)
            if label.startswith('NEXT '):
                step['outcome'] = 'stop'
            steps.append(step)
            needed_frames.add(frame)
        examples.append(dict(scene_id=scene, route_id=route, episode_id=item['episode_id'], goal=goal, steps=steps))
    if needed_frames:
        _write_frames(rgb, prefix, needed_frames, output)
    return examples, dict(audit, status='kept' if examples else 'no_valid_decisions')


def convert(
    routes,
    episodes,
    fgr2r,
    connectivity,
    splits,
    output,
    *,
    max_waypoint_error_m=1.0,
    max_start_error_m=0.6,
    max_end_error_m=1.0,
    allow_missing_scenes=False,
):
    """Build the trainable splits and a separate coordinate-free alignment audit."""
    limits = dict(
        max_waypoint_error_m=max_waypoint_error_m, max_start_error_m=max_start_error_m, max_end_error_m=max_end_error_m
    )
    if not all(math.isfinite(value) and value > 0 for value in limits.values()):
        raise ValueError('Frame residual boundaries must be positive and finite')
    routes, output, splits = Path(routes), Path(output), _scene_splits(Path(splits))
    manifest_path = {scene: routes / scene / 'manifest.jsonl' for split in SPLITS for scene in splits[split]}
    missing = {scene for scene, file in manifest_path.items() if not file.is_file()}
    if missing and not allow_missing_scenes:
        raise ValueError('Missing route manifests: ' + ', '.join(sorted(missing)))

    positions = load_matterport_viewpoints(connectivity)
    if not positions:
        raise ValueError('No Matterport connectivity positions found')
    index = FGR2RIndex.from_json(fgr2r, viewpoint_positions=positions)
    source = _official_episodes(Path(episodes))
    output.mkdir(parents=True, exist_ok=True)
    summary = dict(tolerances_m=limits, calibration_scenes_excluded=len(splits['calibration']), splits={})
    names = [*(f'{split}.jsonl' for split in SPLITS), 'alignment.jsonl', 'audit.json']
    with TemporaryDirectory(prefix='.iros-decisions-', dir=output) as staging:
        staging = Path(staging)
        with ExitStack() as stack:
            streams = {name: stack.enter_context((staging / name).open('w', encoding='utf-8')) for name in names}
            for split in SPLITS:
                totals = Counter(routes=0, episodes=0, decisions=0)
                route_states, instruction_states = Counter(), Counter()
                for scene in sorted(set(splits[split]) - missing):
                    seen_routes = set()
                    manifest = manifest_path[scene]
                    with manifest.open(encoding='utf-8') as rows:
                        for line in rows:
                            if not line.strip():
                                continue
                            row = json.loads(line)
                            route = str(row['route_id'])
                            if row['scene_id'] != scene or not re.fullmatch(r'[0-9]+', route) or route in seen_routes:
                                raise ValueError(f'Invalid or duplicate route {scene}/{route} in {manifest}')
                            seen_routes.add(route)
                            examples, audit = _route_examples(
                                row, manifest.parent, split, source.get((scene, route)), index, output, limits
                            )
                            _write_jsonl(streams['alignment.jsonl'], audit)
                            for example in examples:
                                _write_jsonl(streams[f'{split}.jsonl'], example)
                            route_states[audit['status']] += 1
                            instruction_states.update(item['status'] for item in audit['instructions'])
                            totals.update(
                                routes=1, episodes=len(examples), decisions=sum(len(x['steps']) for x in examples)
                            )
                summary['splits'][split] = dict(
                    scenes=sorted(set(splits[split]) - missing),
                    missing_scenes=sorted(set(splits[split]) & missing),
                    totals=dict(totals),
                    route_status=dict(route_states),
                    instruction_status=dict(instruction_states),
                )
            _write_jsonl(streams['audit.json'], summary)
        for name in names:
            (staging / name).replace(output / name)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--routes', type=Path, required=True, help='Directory containing one manifest per scene')
    parser.add_argument('--episodes', type=Path, required=True, help='Official IROS train.json.gz')
    parser.add_argument('--fgr2r', type=Path, required=True, help='Original FGR2R_train.json')
    parser.add_argument('--connectivity', type=Path, required=True, help='Matterport connectivity JSON directory')
    parser.add_argument('--splits', type=Path, required=True, help='JSON with train, dev, test and calibration scenes')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-waypoint-error-m', type=float, default=1.0)
    parser.add_argument('--max-start-error-m', type=float, default=0.6)
    parser.add_argument('--max-end-error-m', type=float, default=1.0)
    parser.add_argument('--allow-missing-scenes', action='store_true')
    args = parser.parse_args()
    print(json.dumps(convert(**vars(args)), ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
