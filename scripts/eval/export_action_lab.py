"""Package the compact GRU update and compare its in-browser merge against saved Python predictions."""
import base64
import json

import torch

from internnav.model.utils.action_boundaries import BoundaryModes, LAYERS, RANK, SCALE, SCALARS
from internnav.model.utils.context_boundaries import decode
from internnav.model.utils.instruction_spans import partition
from internnav.model.utils.route_outline import InvalidOutline
from internnav.model.utils.tagged_outline import ContextOutline
from scripts.eval.export_context_lab import javascript
from scripts.eval.predict_start_outlines import digest
from scripts.eval.score_route_boundaries import HELD_INPUTS
from scripts.train.fit_step_progress import read


def pack(value):
    return base64.b64encode(value.numpy().astype('<f4', copy=False).tobytes()).decode('ascii')


def bundle_action(root, original):
    folder = root/'action_lora'
    source = root/'context/context.pt'
    path = folder/'action_delta.pt'
    weights = folder/'action.pt'
    ref = json.loads((folder/'summary.json').read_bytes())['models']['action']
    if (digest(path) != ref['adapter']['sha256'] or digest(weights) != ref['weight']['sha256'] or
            digest(source) != original['sha256']):
        raise ValueError('Wrong language model or action weights')
    restored = BoundaryModes.load(source, path)
    data = torch.load(path, map_location='cpu', weights_only=True)
    layers = []
    for update in data['updates']:
        state = {key: pack(update[key]) for key in SCALARS}
        for key in LAYERS:
            state[key] = {k: pack(update[key][k]) for k in ('A', 'B')}
        layers.append(state)
    return dict(sha256=digest(weights), delta_sha256=digest(path), base=data['base'], updates=layers,
                threshold=restored.action.threshold, rank=RANK, scale=SCALE, stats={})


def action_inputs(root, data, name):
    if name == 'held':
        path = root/'transfer/inputs/held.json'
        if digest(path) != HELD_INPUTS:
            raise ValueError('Changed language instructions')
        return [(r['uid'], r['instruction']) for r in json.loads(path.read_bytes())['rows']]
    rows, _ = read(data, name)
    return [(r.uid, r.instruction) for r in rows]


def verify_action(root, data, original, update, group):
    folder = root/'action_lora'/group
    ref = json.loads((folder/'summary.json').read_bytes())
    pred, values = folder/'predictions.json', folder/'values.json'
    if (digest(pred) != ref['prediction_sha256'] or digest(values) != ref['values_sha256'] or
            digest(folder.parent/'summary.json') != ref['training']):
        raise ValueError('Action predictions changed')
    entries = action_inputs(root, data, group)
    texts = [text for uid, text in entries]
    if not all(t.isascii() for t in texts):
        raise ValueError('Unexpected non-ASCII record')
    _, probabilities = json.loads(pred.read_bytes())['action']
    targets = json.loads(values.read_bytes())
    model = {k: v for k, v in original.items() if k not in ('calibration', 'robust')}
    outputs = javascript(dict(model, delta=update, threshold=update['threshold']), texts)
    gaps = rejected = 0
    maximum = 0.
    for (uid, text), p, target, output in zip(entries, probabilities, targets, outputs, strict=True):
        if 'error' in output:
            raise ValueError((uid, output['error']))
        cuts = decode(p, update['threshold'])
        spans = partition(text, cuts)
        try:
            commands = ContextOutline.commands(dict(spans=spans))
        except InvalidOutline:
            commands = None
        if (target['uid'] != uid or cuts != output['cuts'] or commands != output['commands'] or
                [s['text'] for s in spans] != output['spans'] or
                bool(commands) != bool(target['scores']['action']['valid'])):
            raise ValueError(f'Different output for {uid}')
        for x, y in zip(p, output['probs'], strict=True):
            maximum = max(maximum, abs(x-y))
        gaps += len(p)
        rejected += int(not commands)
    if maximum > 2.e-5 or gaps != ref['switching']['gaps']:
        raise ValueError('Action merge implementation exceeds tolerance')
    info = ref['methods']['action']
    update['stats'][group] = dict(routes=ref['routes'], total=len(entries), correct=info['correct'],
                                  rate=info['route_macro']['complete'])
    return dict(n=len(entries), gaps=gaps, rejected=rejected, probability_error=maximum,
                model=update['sha256'], delta=update['delta_sha256'])
