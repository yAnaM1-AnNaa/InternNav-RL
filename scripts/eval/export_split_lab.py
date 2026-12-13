"""Build an offline English route splitter, with optional, clearly separated recorded LoRA votes."""
import argparse
import base64
import io
import json
from pathlib import Path

from internnav.model.utils.instruction_spans import BoundaryModel, project
from scripts.eval.predict_start_outlines import digest, read_starts, rgb, verify_rows
from scripts.eval.score_clause_adapter import cohort
from scripts.eval.score_clause_transfer import FROZEN, references
from scripts.eval.source_retention import outline


def preview(image):
    buffer = io.BytesIO()
    image.resize((320, 240)).save(buffer, format='JPEG', quality=80)
    return base64.b64encode(buffer.getvalue()).decode('ascii')


def predictions(path, starts, *, paired):
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    verify_rows(starts, rows, paired=paired)
    if len(starts) != len(rows):
        raise ValueError('Expected all predictions')
    return {v['uid']: v['answers'] for v in rows}


def decision(text, steps, model):
    result = model(text, steps)
    votes = project(text, steps) if result['used_outline'] else None
    return dict(steps=steps, votes=votes, cuts=result['cuts'])


def build(root, clauses, *, adapted=False):
    held, starts, tasks = cohort(root)
    reserved = {s['uid'] for s in held}
    base = root/'ce_starts'
    old = root/'ce_predict/predictions.jsonl'
    report = json.loads((root/'transfer.json').read_bytes())
    if (report['fingerprints'] != FROZEN or digest(old) != report['predictions']
            or digest(clauses) != FROZEN['clauses'] or report['camera'] != digest(base/'starts.jsonl')):
        raise ValueError('Original data have changed since scoring')
    reference = references(starts, tasks, json.loads(clauses.read_bytes()))
    trained = root/'fgr_split/large.json'
    metrics = json.loads((root/'fgr_split/summary.json').read_bytes())
    if metrics['weights']['large'] != digest(trained):
        raise ValueError('Unexpected classifier')
    model = BoundaryModel.load(trained)
    answers = predictions(old, starts, paired=True)
    if adapted:
        new_scores = json.loads((root/'fgr_predict/summary.json').read_bytes())
        new = root/'fgr_predict/predictions.jsonl'
        if (new_scores['predictions'] != digest(new) or new_scores['lexical'] != digest(trained) or
                read_starts(base/'held.jsonl') != held or new_scores['adapter'] != digest(root/'fgr_outline.pt')):
            raise ValueError('Adapted model control mismatch')
        for key, v in predictions(new, held, paired=False).items():
            answers[key].update(fgr=v['source'], fgr_gray=v['gray'])
    pictures, seen_files, rows = {}, set(), []
    for row in starts:
        image_id = row['sha256']
        if row['image'] not in seen_files:
            image = rgb(base/row['image'], image_id)
            seen_files.add(row['image'])
            if image_id not in pictures:
                pictures[image_id] = preview(image)
        key, text = row['uid'], row['instruction']
        if not text.isascii():
            raise ValueError('Browser classifier is verified for ASCII English only')
        plans = {name: decision(text, outline(raw), model) for name, raw in answers[key].items()}
        rows.append(dict(id=key, route=row['route'], text=text, ref=reference[key],
                         target=project(text, reference[key]), held=key in reserved, photo=image_id,
                         cuts=model(text)['cuts'], proposals=plans))
    return dict(model=json.loads(trained.read_bytes()), sha256=digest(trained), photos=pictures, rows=rows)


def render(data, path):
    page = Path(__file__).with_name('split_lab.html').read_text(encoding='utf8')
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    payload = payload.replace('&', r'\u0026').replace('<', r'\u003c').replace('>', r'\u003e')
    if page.count('__SPLIT_LAB__') != 1:
        raise ValueError('Expected a single data slot')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page.replace('__SPLIT_LAB__', payload), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--clauses', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--adapted', action='store_true', help='Include the independently trained original-clause LoRA')
    args = parser.parse_args()
    lab = build(args.root, args.clauses, adapted=args.adapted)
    render(lab, args.output)
    print(len(lab['rows']), 'instructions,', len(lab['photos']), 'unique starts,', args.output.stat().st_size, 'bytes')
