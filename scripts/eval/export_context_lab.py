"""Export the validated CPU models to an offline English instruction segmentation demo."""

import argparse
import base64
import json
from pathlib import Path
import subprocess

import torch

from internnav.model.utils.context_boundaries import ContextSegmenter, FORMAT, decode
from internnav.model.utils.instruction_spans import BEFORE_VERBS, JOINERS, partition
from internnav.model.utils.route_outline import InvalidOutline
from internnav.model.utils.tagged_outline import ContextOutline
from scripts.eval.predict_start_outlines import digest, read_starts
from scripts.eval.run_interactive import write_record
from scripts.eval.score_clause_transfer import FROZEN, sample_hash

ENGINE = Path(__file__).with_name('context_engine.js')
TEMPLATE = Path(__file__).with_name('context_lab.html')


def serialize(checkpoint):
    # The same strict state_dict shape checks as at deployment.
    model = ContextSegmenter.load(checkpoint)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if saved['kind'] != 'context' or saved['format'] != FORMAT:
        raise ValueError('Only the bidirectional GRU has a browser implementation')

    def pack(tensor):
        buffer = tensor.detach().numpy().astype('<f4', copy=False).tobytes()
        return base64.b64encode(buffer).decode('ascii')

    states = [{k: pack(v) for k, v in module.state_dict().items()} for module in model.models]
    return dict(format=FORMAT, kind='context', states=states, tables=model.tables,
                threshold=model.threshold, joiners=sorted(JOINERS), verbs=sorted(BEFORE_VERBS),
                sha256=digest(checkpoint))


def with_benchmark(bundle, folder):
    metadata = json.loads((folder/'benchmark.json').read_bytes())
    held = metadata['held']
    if (metadata['weights']['context']['sha256'] != bundle['sha256'] or
            held['uid_sha256'] != FROZEN['held'] or held['instructions'] != 1332 or held['routes'] != 444):
        raise ValueError('The benchmark and weights do not match')
    return dict(bundle, stats=dict(routes=held['routes'], total=held['instructions'],
                                   correct=held['correct']['context']))


def render(data, destination):
    text = TEMPLATE.read_text(encoding='utf8')
    engine = ENGINE.read_text(encoding='utf8')
    payload = json.dumps(data, ensure_ascii=True, separators=(',', ':'), allow_nan=False)
    payload = payload.replace('&', r'\u0026').replace('<', r'\u003c').replace('>', r'\u003e')
    if text.count('__WEIGHTS__') != 1 or text.count('__ENGINE__') != 1 or '</script' in engine.lower():
        raise ValueError('Invalid HTML template')
    out = text.replace('__ENGINE__', engine).replace('__WEIGHTS__', payload)
    destination.parent.mkdir(exist_ok=True, parents=True)
    destination.write_text(out, encoding='utf8')


def javascript(data, sentences):
    source = """
const {bundle, texts} = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const model = require(process.argv[1])(bundle);
const answers = texts.map(text=>{
    try {
        const x = model.score(text);
        const y = model.decode(x);
        return {probs:x.probs, cuts:y.cuts, spans:y.spans, commands:y.rejection?null:y.commands,
                confidence:bundle.calibration ? model.confidence(x,y,bundle.calibration.params) : null};
    } catch(err) {return {error:String(err)};}
});
process.stdout.write(JSON.stringify(answers));
"""
    payload = json.dumps(dict(bundle=data, texts=sentences), ensure_ascii=True, allow_nan=False)
    result = subprocess.run(['node', '-e', source, str(ENGINE.resolve())], input=payload, text=True,
                            capture_output=True, check=True, timeout=600)
    return json.loads(result.stdout)


def verify(folder, starts, data):
    rows = read_starts(starts)
    baseline = json.loads((folder/'predictions.json').read_bytes())
    metadata = json.loads((folder/'benchmark.json').read_bytes())
    expected = json.loads((folder/'runtime_1.json').read_bytes())
    scores = baseline['models']['context']['scores']
    texts = [row['instruction'] for row in rows]
    if (sample_hash(baseline['ids']) != FROZEN['held'] or [r['uid'] for r in rows] != baseline['ids']
            or digest(folder/'predictions.json') != metadata['prediction_sha256']
            or expected['summary']['sha256'] != data['sha256']
            or metadata['weights']['context']['sha256'] != data['sha256']
            or any(not x.isascii() for x in texts)):
        raise ValueError('Unverified English benchmark or different weights')
    results = javascript(data, texts)
    maximum = 0.
    total = valid = 0
    for task, values, measured, runtime in zip(rows, scores, results, expected['rows'], strict=True):
        text = task['instruction']
        cuts = decode(values, data['threshold'])
        spans = partition(text, cuts)
        try:
            commands = ContextOutline.commands(dict(spans=spans))
        except InvalidOutline:
            commands = None
        # Runtime cuts are deliberately absent for a rejected command list. Check raw cuts separately.
        executed = cuts if commands is not None else None
        if ('error' in measured or measured['cuts'] != cuts or runtime['cuts'] != executed or
                runtime['uid'] != task['uid'] or runtime['valid'] != bool(commands) or
                measured['spans'] != [s['text'] for s in spans] or ''.join(measured['spans']) != text or
                commands != measured['commands']):
            raise ValueError(f"Browser or runtime segmentation differed for {task['uid']}")
        for a, b in zip(values, measured['probs'], strict=True):
            maximum = max(maximum, abs(a-b))
            total += 1
        valid += int(bool(commands))
    if maximum > 2.e-5:
        raise ValueError('Browser probabilities differ from PyTorch by more than 2e-5')
    return dict(n=len(rows), valid=valid, rejected=len(rows)-valid, gaps=total, max_error=maximum,
                uid_sha256=sample_hash(baseline['ids']), model_sha256=data['sha256'],
                engine_sha256=digest(ENGINE), cuts_changed=0, span_changes=0, command_changes=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--verify', type=Path, help='Path to the frozen held.jsonl manifest for node parity')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    bundle = with_benchmark(serialize(args.folder/'context.pt'), args.folder)
    if not args.verify_only:
        render(bundle, args.output)
        print('HTML', args.output.name, args.output.stat().st_size, digest(args.output))
    if args.verify:
        summary = verify(args.folder, args.verify, bundle)
        if not args.verify_only:
            summary['html_sha256'] = digest(args.output)
        print('Browser parity', summary)
        write_record(args.output.with_suffix('.parity.json'), summary)
    elif args.verify_only:
        parser.error('--verify-only requires --verify')
