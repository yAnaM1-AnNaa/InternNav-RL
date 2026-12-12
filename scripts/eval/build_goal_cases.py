"""Render paired IROS goal diagnostics locally. The resulting HTML contains dataset frames."""
import argparse
import base64
import json
import tarfile
from collections import defaultdict
from pathlib import Path, PurePosixPath


def _rows(file):
    with file.open(encoding='utf8') as stream:
        for row in stream:
            if row.strip():
                yield json.loads(row)


def _key(row):
    return (str(row['scene_id']), str(row['route_id']), str(row['episode_id']))


def _arm(row):
    return PurePosixPath(row['adapter'].removeprefix('adapter:').replace('\\', '/')).name


def _embed(archive, names):
    images = []
    with tarfile.open(archive, mode='r:*') as tar:
        for name in names:
            path = PurePosixPath(name)
            if path.is_absolute() or '..' in path.parts or not name.endswith('.png'):
                raise ValueError(f'Unexpected image path {name!r}')
            item = tar.getmember(name)
            if not item.isfile() or not 0 < item.size <= 2_000_000:
                raise ValueError(f'Unexpected image member {name!r}')
            with tar.extractfile(item) as stream:
                data = stream.read()
            if not data.startswith(b'\x89PNG\r\n\x1a\n'):
                raise ValueError(f'Expected a PNG at {name!r}')
            images.append(base64.b64encode(data).decode('ascii'))
    return images


def build(interventions, diagnostics, archive, output):
    arms, views = ('goal1.pt', 'goal_pair.pt'), ('failure', 'endpoint')
    pairs, histories = defaultdict(dict), defaultdict(dict)
    for row in _rows(interventions):
        key, arm, view = _key(row), _arm(row), row['view']
        if arm not in arms or view not in views:
            continue
        if (arm, view) in pairs[key]:
            raise ValueError(f'Duplicate intervention entry {key} / {arm} / {view}')
        pairs[key][arm, view] = row
    for row in _rows(diagnostics):
        key = _key(row)
        if key not in pairs or _arm(row) != arms[1] or row['mode'] != 'self_history':
            continue
        index = row['step_index']
        if index in histories[key]:
            raise ValueError(f'Duplicate logged action at {key}/{index}')
        histories[key][index] = dict(text=row['generated'], action=row['generated_action'],
                                     expected=row['expected_action'])
    image_ids, cases = {}, []
    for key, paired in sorted(pairs.items()):
        if len(paired) != 4:
            raise ValueError(f'Unpaired rows at {key}')
        reference = paired[arms[0], views[0]]
        for (arm, view), row in paired.items():
            if any(row[k] != reference[k] for k in ('goal', 'history', 'final_attempt_displacement_m')):
                raise ValueError(f'Inconsistent control at {key}')
            if row['input_image'] != paired[arms[0], view]['input_image']:
                raise ValueError(f'Images changed across arms at {key}')
        images = [paired[arms[0], view]['input_image'] for view in views]
        actions = [[dict(text=paired[arm, view]['generated'], action=paired[arm, view]['generated_action'])
                    for arm in arms] for view in views]
        answers = histories[key]
        if not answers or sorted(answers) != list(range(len(answers))):
            raise ValueError(f'Incomplete self history for {key}')
        cases.append(dict(scene=key[0], route=key[1], episode=key[2], goal=reference['goal'],
                          metres=reference['final_attempt_displacement_m'], history=reference['history'],
                          images=[image_ids.setdefault(im, len(image_ids)) for im in images],
                          actions=actions, logged=[answers[i] for i in range(len(answers))]))
    if not cases:
        raise ValueError('No paired interventions')
    payload = dict(images=_embed(archive, image_ids), cases=cases)
    template = Path(__file__).with_name('goal_cases.html').read_text(encoding='utf8')
    text = json.dumps(payload, separators=(',', ':'), ensure_ascii=False, allow_nan=False).replace('<', r'\u003c')
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(template.replace('__GOAL_DATA__', text), encoding='utf8')
    print(f'{len(cases)} instructions, {len(set(k[:2] for k in pairs))} routes, {len(image_ids)} images')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--interventions', type=Path, required=True)
    parser.add_argument('--diagnostics', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True, help='Tar containing source PNGs at the logged paths')
    parser.add_argument('--output', type=Path, required=True)
    build(**vars(parser.parse_args()))
