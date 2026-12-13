"""Audit one-at-a-time CPU predictions and the actual command parser against saved batched outputs."""

import argparse
import json
import platform
import re
import time
from pathlib import Path

import numpy as np
import torch

from internnav.model.utils.instruction_spans import WORD, project
from internnav.model.utils.route_outline import InvalidOutline
from internnav.model.utils.tagged_outline import ContextOutline
from scripts.eval.predict_start_outlines import digest, read_starts
from scripts.eval.run_interactive import write_record
from scripts.eval.score_clause_transfer import FROZEN, sample_hash


def compare_text(text, commands):
    """Command boundaries can introduce spaces, for example at a period with no following space."""
    joined = ' '.join(commands)
    if WORD.findall(text) != WORD.findall(joined) or re.sub(r'\s+', '', text) != re.sub(r'\s+', '', joined):
        raise ValueError('Source content changed in runtime')
    return joined != ' '.join(text.split())


def audit(folder, starts, threads=1):
    if threads < 1:
        raise ValueError('Expected positive CPU thread count')
    torch.set_num_threads(threads)
    model = folder/'context.pt'
    benchmark = json.loads((folder/'benchmark.json').read_bytes())
    order = read_starts(starts)
    items = json.loads((folder/'scores.json').read_bytes())
    if (sample_hash(r['uid'] for r in order) != FROZEN['held'] or
            digest(model) != benchmark['weights']['context']['sha256'] or
            [r['uid'] for r in order] != [r['uid'] for r in items]):
        raise ValueError('Wrong model or evaluation rows')
    planner = ContextOutline(model)
    for item in order[:10]:
        try:
            planner(item['instruction'])
        except InvalidOutline:
            pass
    rows = []
    for task, item in zip(order, items, strict=True):
        text = task['instruction']
        started = time.perf_counter()
        try:
            commands = planner(text)
        except InvalidOutline:
            commands = []
        elapsed = 1000*(time.perf_counter()-started)
        spacing = compare_text(text, commands) if commands else False
        frozen = item['cuts']['context']
        actual = project(text, commands) if commands else None
        rows.append(dict(uid=task['uid'], ms=elapsed, added_spaces=spacing, cuts=actual, valid=bool(commands),
                         same=actual == frozen, exact=actual == item['target'], offline=frozen == item['target']))
    n = len(rows)
    offline = sum(r['offline'] for r in rows)
    if offline != benchmark['held']['correct']['context']:
        raise ValueError('Previously scored control changed')
    times = [r['ms'] for r in rows]
    summary = dict(n=n, valid=sum(r['valid'] for r in rows), rejected=sum(not r['valid'] for r in rows),
                   added_spaces=sum(r['added_spaces'] for r in rows),
                   changed_valid=sum(r['valid'] and not r['same'] for r in rows), offline=offline,
                   exact=sum(r['exact'] for r in rows), file_bytes=model.stat().st_size, sha256=digest(model),
                   torch=str(torch.__version__), platform=platform.machine(), threads=torch.get_num_threads(),
                   warmup=10, elapsed_ms=dict(p50=float(np.median(times)), p95=float(np.quantile(times, .95)),
                                             mean=float(np.mean(times))))
    dest = folder/f'runtime_{threads}.json'
    write_record(dest, dict(summary=summary, rows=rows))
    print('RUNTIME', summary, flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, required=True)
    parser.add_argument('--starts', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=1)
    args = parser.parse_args()
    audit(args.folder, args.starts, args.threads)
