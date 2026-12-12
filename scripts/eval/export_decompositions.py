"""Build an offline, private viewer of actual decompositions and their decision frames."""
import argparse
import base64
import io
import json
from collections import defaultdict
from pathlib import Path, PurePosixPath

from PIL import Image

from scripts.eval.goal_diagnostics import WORD, direction, token_f1
from scripts.eval.interactive_policy import split_sentences
from scripts.eval.outline_diagnostics import commands
from scripts.eval.route_fidelity import collect_actions


def read(path):
    for raw in path.read_bytes().splitlines():
        if raw.strip():
            yield json.loads(raw)


def jpeg(path):
    with Image.open(path) as image:
        if image.size != (256, 256):
            raise ValueError('Expected an IROS decision frame')
        if image.format == 'JPEG':
            image.verify()
            body = path.read_bytes()
        else:
            stream = io.BytesIO()
            image.convert('RGB').save(stream, format='JPEG', quality=82, optimize=True)
            body = stream.getvalue()
    return base64.b64encode(body).decode('ascii')


def compare(reference, answers):
    steps, end = collect_actions(answers)
    matches, wrong_direction, f1 = [], [], []
    for i, text in enumerate(reference):
        step = steps[i] if i < len(steps) else ''
        matches.append(WORD.findall(step.casefold()) == WORD.findall(text.casefold()))
        if direction(text) and direction(text) != direction(step):
            wrong_direction.append(i)
        f1.append(token_f1(text, step))
    complete = end == 'DONE' and len(steps) == len(reference)
    return dict(steps=steps, end=end, exact=complete and all(matches), matches=matches,
                early=end == 'DONE' and len(steps) < len(reference), direction=wrong_direction,
                word_f1=sum(f1)/len(reference))


def cases(episodes, predictions, outlines, frame_dir, tag, images):
    sequential = defaultdict(list)
    for item in predictions:
        if item['mode'] == 'self_history':
            sequential[item['episode_line']].append(item)
    planned = {}
    for item in outlines:
        if item['line'] in planned:
            raise ValueError('Duplicate outline')
        planned[item['line']] = item
    results = []
    for i, episode in enumerate(episodes, 1):
        goal = episode['goal']
        scene, route, key = (str(episode[n]) for n in ('scene_id', 'route_id', 'episode_id'))
        if not scene.isalnum() or not route.isdecimal() or not key.isdecimal():
            raise ValueError('Invalid IROS identity')
        decisions, plan = sequential.pop(i, []), planned.pop(i, None)
        targets = [v['target'] for v in episode['steps']]
        reference, end = collect_actions(targets)
        if (not plan or not reference or end != 'DONE' or len(reference)+1 != len(targets)
                or (plan['scene'], plan['route'], plan['instruction'], plan['reference'])
                != (scene, route, goal, targets) or len(decisions) != len(targets)):
            raise ValueError('Missing or mismatched predictions')
        frames = []
        for j, (row, item) in enumerate(zip(decisions, episode['steps'])):
            path = PurePosixPath(item['image'])
            observed = PurePosixPath(row['input_image'].replace('\\', '/'))
            if (path.parent != PurePosixPath('frames', scene, route) or not path.stem.isdecimal()
                    or path.suffix != '.png' or observed.parts[-4:] != path.parts):
                raise ValueError('Inconsistent observation')
            if (row['scene_id'], str(row['route_id']), str(row['episode_id']), row['input_goal'],
                    row['expected'], row['step_index']) != (scene, route, key, goal, targets[j], j):
                raise ValueError('Inconsistent input, reference or decision time')
            name = f'{tag}/{path}'
            if name not in images:
                source = frame_dir / tag / path
                preview = source.with_suffix('.jpg')
                images[name] = jpeg(preview if preview.is_file() else source)
            frames.append(name)
        methods = dict(
            sentence=['NEXT ' + step for step in split_sentences(goal)] + ['DONE'],
            stepwise=[row['generated'] for row in decisions],
            rgb=commands(plan['answers']['rgb']), gray=commands(plan['answers']['gray']))
        results.append(dict(
            id=f'{scene}/{route}/{key}', split=tag, instruction=goal, frames=frames,
            reference=reference, methods={k: compare(reference, v) for k, v in methods.items()}))
    if not results or sequential or planned:
        raise ValueError('Unexpected or empty set of predictions')
    return results


def build(root, datasets, frames, output):
    images, rows = {}, []
    for index, (tag, name) in enumerate((('g2', 'full_diag'), ('g3', 'full_confirm'))):
        split = root / 'outline_eval' / str(index)
        part = cases(read(datasets/tag/'test.full.jsonl'), read(root/name/'predictions.jsonl'),
                     read(split/'predictions.jsonl'), frames, tag, images)
        summary = json.loads((split/'summary.json').read_bytes())
        if (len(part) != summary['instructions'] or any(
                sum(row['methods'][method]['exact'] for row in part) != n
                for method, n in summary['exact_counts'].items())):
            raise ValueError('Mismatch with reported exact scores')
        rows.extend(part)
    if len(rows) != len({r['id'] for r in rows}):
        raise ValueError('Duplicate evaluation ID')
    data = json.dumps(dict(rows=rows, images=images), ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    data = data.replace('&', r'\u0026').replace('<', r'\u003c').replace('>', r'\u003e')
    page = Path(__file__).with_name('decompositions.html').read_text(encoding='utf8')
    if page.count('__VLN_CASES__') != 1:
        raise ValueError('Expected one embedded data slot')
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(page.replace('__VLN_CASES__', data), encoding='utf8')
    print(len(rows), 'instructions and', len(images), 'distinct images')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Round 3 results')
    parser.add_argument('--datasets', type=Path, required=True, help='Location of the g2 and g3 directories')
    parser.add_argument('--frames', type=Path, help='Optional JPEG previews with identical folder structure')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    build(args.root, args.datasets, args.frames or args.datasets, args.output)
