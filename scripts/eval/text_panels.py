"""Freeze English FGR2R input manifests, excluding all reference clauses and spatial supervision."""
import argparse
import hashlib
import json
from pathlib import Path

from scripts.eval.predict_start_outlines import digest, read_starts
from scripts.eval.route_panel import write_once
from scripts.eval.score_clause_transfer import FROZEN, sample_hash

BLOBS = {'test': '4fe5c0ae9d3a7e895b2dd921dfe1e7a0fee540b0', 'val_seen': 'c0decae158dd081953702b51f4196c409e04908b'}
PANELS = (*BLOBS, 'held')


def corpus(directory, name):
    path = directory/f'FGR2R_{name}.json'
    raw = path.read_bytes()
    if hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest() != BLOBS[name]:
        raise ValueError('Wrong published file')
    return json.loads(raw), digest(path)


def public_inputs(routes):
    rows = []
    for route in routes:
        scene, path = route['scan'], str(route['path_id'])
        for i, text in enumerate(route['instructions']):
            if not text.strip() or not scene or not path:
                raise ValueError('Missing instruction or route identity')
            rows.append(dict(uid=f'{scene}/{path}/{i}', scene=scene, route=path, instruction=text))
    if not rows or len({r['uid'] for r in rows}) != len(rows):
        raise ValueError('Duplicate or missing published text identities')
    return rows


def inputs(directory, archive, name):
    if name == 'held':
        starts = archive/'ce_starts/held.jsonl'
        rows = [{k: r[k] for k in ('uid', 'scene', 'route', 'instruction')} for r in read_starts(starts)]
        if sample_hash(r['uid'] for r in rows) != FROZEN['held']:
            raise ValueError('Wrong held panel')
        signature = digest(starts)
    else:
        items, signature = corpus(directory, name)
        rows = public_inputs(items)
    return dict(name=name, source=signature, instructions=len(rows), scenes=len({r['scene'] for r in rows}),
                routes=len({(r['scene'], str(r['route'])) for r in rows}), rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('corpus', 'archive', 'output'):
        parser.add_argument('--'+flag, type=Path, required=True)
    parser.add_argument('--panels', choices=PANELS, nargs='+', default=list(PANELS))
    args = parser.parse_args()
    for label in args.panels:
        example = inputs(args.corpus, args.archive, label)
        write_once(args.output/(label+'.json'), example)
        print(label, {k: v for k, v in example.items() if k != 'rows'})
