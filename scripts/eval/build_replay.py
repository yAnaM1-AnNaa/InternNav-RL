"""Produce a portable, self-contained paired motion viewer without a web server."""
import argparse
import gzip
import json
import math
from pathlib import Path


def build(source, output):
    source, output = Path(source), Path(output)
    with (gzip.open if source.suffix == '.gz' else open)(source, 'rt', encoding='utf8') as stream:
        trace = json.load(stream)
    if not trace.get('routes'):
        raise ValueError('Empty trace')
    keys = set()
    for route in trace['routes']:
        key = (route['scene'], route['route'])
        if key in keys or not route['frames']:
            raise ValueError(f'Duplicate or empty route {key}')
        keys.add(key)
        for i, frame in enumerate(route['frames']):
            if frame['i'] != i or len(frame['pose']) != 3 or not all(map(math.isfinite, frame['pose'])):
                raise ValueError(f'Invalid pose or index at {key} frame {i}')
            for name in ('a', 'b', 'raw'):
                path = frame[name]
                if path is not None and (len(path) != 33 or any(len(xy) != 2 for xy in path)):
                    raise ValueError(f'Invalid path at {key} frame {i}')
            for name in ('aPrefix', 'aExpert', 'bPrefix', 'bExpert'):
                if frame[name] is not None and not 0 <= frame[name] < math.inf:
                    raise ValueError(f'Invalid error at {key} frame {i}')
    # Never interpolate a reply as HTML. Escape '<' even inside a JSON script element.
    data = json.dumps(trace, separators=(',', ':'), allow_nan=False, ensure_ascii=False).replace('<', r'\u003c')
    template = Path(__file__).with_name('replay_viewer.html').read_text(encoding='utf8')
    if template.count('__TRACE_DATA__') != 1:
        raise ValueError('Missing trace marker')
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(template.replace('__TRACE_DATA__', data), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    build(args.input, args.output)
