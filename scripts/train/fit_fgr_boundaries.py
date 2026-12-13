"""Supervise the existing word boundary model with original training clauses only."""
import argparse
import ast
import hashlib
import json
from collections import Counter
from pathlib import Path

from internnav.model.utils.instruction_spans import project
from scripts.eval.predict_start_outlines import digest, read_starts
from scripts.eval.route_boundaries import check_splits, fit, load
from scripts.eval.run_interactive import write_record
from scripts.eval.score_clause_transfer import FROZEN, normalize, sample_hash

ARCHIVE = '703837ee87a14d1b1fcb7d5bd6ce261faacc82e0d911a16396792cfa53d54fbc'


def split_examples(rows, held_scenes, dev_scenes, reserved):
    if held_scenes & dev_scenes:
        raise ValueError('Overlapping held and development scenes')
    train, dev, excluded = [], [], Counter()
    seen = set()
    for task in rows:
        scene, path = task['scan'], str(task['path_id'])
        if (scene, path) in seen:
            raise ValueError('Duplicate training route')
        seen.add((scene, path))
        texts = task['instructions']
        labels = task['new_instructions']
        if isinstance(labels, str):
            labels = ast.literal_eval(labels)
        if scene in held_scenes:
            excluded['held_scenes'] += len(texts)
            continue
        if len(texts) != len(labels):
            excluded['inconsistent_count'] += len(texts)
            continue
        for i, (text, clauses) in enumerate(zip(texts, labels, strict=True)):
            key = (scene, path, str(i))
            if normalize(text) in reserved:
                excluded['duplicate_held_text'] += 1
                continue
            if not clauses or not all(isinstance(c, list) and c for c in clauses):
                raise ValueError('Expected nonempty clause lists')
            boundaries = project(text, [' '.join(c) for c in clauses])
            if None in boundaries or boundaries != sorted(set(boundaries)):
                excluded['unprojected'] += 1
                continue
            example = dict(key=key, goal=text, splits=boundaries)
            (dev if scene in dev_scenes else train).append(example)
    dev_words = {normalize(row['goal']) for row in dev}
    filtered = [r for r in train if normalize(r['goal']) not in dev_words]
    excluded['duplicate_dev_text'] = len(train)-len(filtered)
    filtered.sort(key=lambda r: hashlib.sha256('/'.join(r['key']).encode()).hexdigest())
    return filtered, dev, dict(excluded)


def metadata(rows):
    return dict(count=len(rows), scenes=len({r['key'][0] for r in rows}),
                routes=len({r['key'][:2] for r in rows}), over_six=sum(len(r['splits']) >= 6 for r in rows),
                keys=sample_hash('/'.join(r['key']) for r in rows))


def load_corpus(args):
    if digest(args.train) != ARCHIVE:
        raise ValueError('Use the registered FGR2R training split')
    starts = read_starts(args.starts)
    if sample_hash(row['uid'] for row in starts) != FROZEN['all']:
        raise ValueError('Expected the complete list of reserved R2R instructions')
    held = [load(p) for p in args.exclude]
    dev = load(args.dev)
    check_splits(dev, *held)
    test_scenes = {r['key'][0] for group in held for r in group}
    reserved = {normalize(r['goal']) for group in held for r in group}
    reserved.update(normalize(r['instruction']) for r in starts)
    test_scenes.update(r['scene'] for r in starts)
    training, validation, excluded = split_examples(json.loads(args.train.read_bytes()), test_scenes,
                                                   {r['key'][0] for r in dev}, reserved)
    check_splits(training, validation, *held)
    if len(training) < 510 or (metadata(training)['scenes'], metadata(validation)['scenes']) != (45, 4):
        raise ValueError('Unexpected membership of training/dev cohorts')
    return training, validation, excluded


def registered_corpus(args):
    """Reuse the original FGR2R text controls' membership and exclusions without refitting."""
    train, dev, excluded = load_corpus(args)
    frozen = json.loads(args.manifest.read_bytes())
    if (frozen['archive'] != ARCHIVE or frozen['excluded'] != excluded or
            frozen['development'] != metadata(dev) or
            frozen['settings']['large']['sample'] != metadata(train) or
            frozen['settings']['small']['sample'] != metadata(train[:510])):
        raise ValueError('Cohort differs from the lexical control')
    return train, dev


def train(args):
    training, validation, excluded = load_corpus(args)
    report = dict(archive=ARCHIVE, excluded=excluded, development=metadata(validation), settings={})
    print('COUNTS', len(training), len(validation), excluded, flush=True)
    for key, examples in [('small', training[:510]), ('large', training)]:
        path = args.output/(key+'.json')
        _, settings = fit(examples, validation, export=path)
        report['settings'][key] = dict(sample=metadata(examples), weights=digest(path), **settings)
        print('FITTED', key, settings['threshold'], settings['candidates'], digest(path), flush=True)
    write_record(args.output/'training.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('train', 'dev', 'starts', 'output'):
        parser.add_argument('--'+key, required=True, type=Path)
    parser.add_argument('--exclude', type=Path, required=True, nargs=2)
    train(parser.parse_args())
