import base64
import json

import pytest
from PIL import Image

from scripts.eval.export_decompositions import build, cases, compare


def fixture_rows(folder, scene):
    targets = ['NEXT Turn left.', 'NEXT Go upstairs.', 'DONE']
    goal = 'Turn left. Go upstairs. </script>'
    images, decisions = [], []
    for i, target in enumerate(targets):
        image = f'frames/{scene}/123/{i}.png'
        path = folder/image
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new('RGB', (256, 256)).save(path)
        images.append(dict(target=target, image=image))
        decisions.append(dict(
            mode='self_history', input_goal=goal, episode_line=1, step_index=i,
            input_image='C:\\data\\' + image.replace('/', '\\'), expected=target, generated=target,
            scene_id=scene, route_id='123', episode_id=1))
    episode = dict(scene_id=scene, route_id=123, episode_id='1', goal=goal, steps=images)
    outline = dict(scene=scene, route='123', instruction=goal, line=1, reference=targets,
                   answers=dict(rgb=json.dumps(['Turn left.', 'Go upstairs.']), gray='bad'))
    return episode, decisions, outline


def test_export_rejects_misaligned_predictions(tmp_path):
    episode, rows, plan = fixture_rows(tmp_path/'g2', 'C1')

    def run():
        return cases([episode], rows, [plan], tmp_path, 'g2', {})

    methods = run()[0]['methods']
    assert methods['stepwise']['exact'] and methods['rgb']['exact']
    assert methods['gray']['end'] == 'invalid_plan'
    assert compare(['Turn left.'], ['DONE'])['early']
    assert compare(['Turn right.'], ['NEXT Turn left.', 'DONE'])['direction'] == [0]
    rows[0]['step_index'] = 1
    with pytest.raises(ValueError, match='decision time'):
        run()
    rows[0]['step_index'] = 0
    rows[0]['input_image'] = 'frames/C1/123/1.png'
    with pytest.raises(ValueError, match='observation'):
        run()
    rows.pop()
    with pytest.raises(ValueError, match='Missing'):
        run()


def test_export_checks_scores_and_embeds_only_escaped_case_data(tmp_path):
    def save(path, items):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('\n'.join(json.dumps(x) for x in items), encoding='utf8')

    for i, (tag, name) in enumerate([('g2', 'full_diag'), ('g3', 'full_confirm')]):
        episode, rows, plan = fixture_rows(tmp_path/tag, f'C{i}')
        save(tmp_path/tag/'test.full.jsonl', [episode])
        save(tmp_path/name/'predictions.jsonl', rows)
        part = tmp_path/'outline_eval'/str(i)
        save(part/'predictions.jsonl', [plan])
        save(part/'summary.json', [dict(instructions=1, exact_counts=dict(stepwise=1, rgb=1, gray=0))])
    output = tmp_path/'export'/'cases.html'
    build(tmp_path, tmp_path, tmp_path, output)
    html = output.read_text(encoding='utf8')
    assert 'upstairs. </script>' not in html and r'upstairs. \u003c/script\u003e' in html
    assert base64.b64encode(b'\xff\xd8\xff').decode() in html
    save(part/'summary.json', [dict(instructions=1, exact_counts=dict(stepwise=0))])
    with pytest.raises(ValueError, match='reported exact scores'):
        build(tmp_path, tmp_path, tmp_path, output)
