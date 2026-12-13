"""Adapt a fixed MiniLM encoder for FGR2R gap tagging. CPU only. Training reads no evaluation labels."""
import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from internnav.model.utils.wordpiece_boundaries import (
    BASE, FORMAT, METHODS, REVISION, EncoderSegmenter, WordPieceTagger, load_encoder, load_tokenizer, tokenize,
)
from scripts.eval.predict_start_outlines import digest
from scripts.eval.run_interactive import write_record
from scripts.train.fit_context_boundaries import calibration, fingerprint, metrics, targets, tune
from scripts.train.fit_fgr_boundaries import metadata, registered_corpus

RATES = {'head': .001, 'lora': .0005, 'full': .00003}
DATA_ID = '6c935d2667ce279ec31b9e0b8c745269e7571bcd3c83897e8369921a781029a8'


@dataclass(frozen=True)
class Schedule:
    epochs: int = 8
    batch_size: int = 64
    weight_decay: float = .01
    warmup: float = .05
    floor: float = .1

    def factor(self, step, total):
        warm = max(1, round(total*self.warmup))
        if not 1 <= step <= total or warm >= total:
            raise ValueError('Expected a valid warmup and training step')
        if step <= warm:
            return step/warm
        fraction = (step-warm)/(total-warm)
        return self.floor + .5*(1-self.floor)*(1+math.cos(math.pi*fraction))


def group(name):
    return 'head' if name.startswith('head.') else ('lora' if name.endswith(('.A', '.B')) else 'full')


def signature(model, *, frozen):
    h = hashlib.sha256()
    for k, param in model.named_parameters():
        if param.requires_grad != frozen:
            h.update(k.encode()+b'\0')
            h.update(param.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def data(tokenizer, rows):
    encoded = tokenize(tokenizer, [row['goal'] for row in rows])
    return [(q, targets(len(q.neighbors)+1, r['splits'])) for q, r in zip(encoded, rows, strict=True)]


def batches(examples, size, order=None):
    ids = list(range(len(examples))) if order is None else order
    for i in range(0, len(ids), size):
        yield [examples[k] for k in ids[i:i+size]]


@torch.no_grad()
def cache(model, examples, batch_size):
    """Each input is independent. Trim all padding and detach before fitting the linear layers."""
    if model.method != 'frozen':
        raise ValueError('Cannot cache adapted features')
    model.eval()
    output = []
    for batch in batches(examples, batch_size):
        x, y = zip(*batch, strict=True)
        output.extend(zip(model.vectors(x), y, strict=True))
    return output


def loss_for(model, batch):
    x, y = zip(*batch, strict=True)
    labels = torch.cat(y)
    if not labels.numel():
        raise ValueError('No internal gaps in batch')
    logits = model(x)
    loss = binary_cross_entropy_with_logits(logits, labels, reduction='sum')
    if not torch.isfinite(loss):
        raise ValueError('Non-finite cross entropy')
    return loss, len(labels), logits


@torch.no_grad()
def evaluate(model, examples, size):
    model.eval()
    nll = count = 0
    scores = []
    for batch in batches(examples, size):
        loss, n, logits = loss_for(model, batch)
        scores.extend(p.tolist() for p in logits.sigmoid().split([len(y) for _, y in batch]))
        nll += float(loss)
        count += n
    return nll/count, scores


def save(path, payload):
    tmp = path.with_suffix('.tmp')
    torch.save(payload, tmp)
    tmp.replace(path)


def trained(model):
    return {k: v.detach().clone() for k, v in model.trainable().items()}


def export(name, method, seeds, states, threshold, config):
    save(name, dict(format=FORMAT, revision=REVISION, base=BASE, method=method, seeds=seeds,
                    states=states, threshold=threshold, config=config))
    return dict(file=name.name, sha256=digest(name), bytes=name.stat().st_size)


def run_seed(out, base, method, seed, training, development, probe_indices, labels, schedule, cfg):
    name = f'{method}_{seed}'
    summary, checkpoint = out/(name+'.json'), out/(name+'.pt')
    if summary.exists():
        result = json.loads(summary.read_bytes())
        if (result['config'] != cfg or result['weights']['sha256'] != digest(checkpoint)
                or result['seed'] != seed or result['method'] != method):
            raise ValueError('Incompatible completed training')
        return result

    encoder = load_encoder(base)
    torch.manual_seed(seed)
    model = WordPieceTagger(encoder, method)
    started = time.monotonic()
    groups = defaultdict(list)
    for k, v in model.trainable().items():
        groups[group(k)].append(v)
    required = {'head'} if method == 'frozen' else {'head', method}
    if set(groups) != required:
        raise ValueError('Wrong trainable parameter groups')
    counts = {k: sum(v.numel() for v in vs) for k, vs in groups.items()}
    if method == 'lora' and counts['lora'] != 73728:
        raise ValueError('Expected six pairs of Q/V low-rank updates')
    before = signature(model, frozen=True)
    initial_trainable = signature(model, frozen=False)
    size = schedule.batch_size
    probe = [training[i] for i in probe_indices]
    dev0, pred0 = evaluate(model, development, size)
    train0, _ = evaluate(model, probe, size)
    initial = dict(dev_bce=dev0, train_probe=train0, dev_sha256=fingerprint(pred0))
    # A valid paired run must have identical head and encoder predictions at initialization.
    anchor = out/f'initial_{seed}.json'
    if anchor.exists() and json.loads(anchor.read_bytes()) != initial:
        raise ValueError('Initial predictions differ between treatments')
    write_record(anchor, initial)

    if method == 'frozen':
        training = cache(model, training, size)
        development_cached = cache(model, development, size)
        probe = [training[i] for i in probe_indices]
        if evaluate(model, development_cached, size)[1] != pred0:
            raise ValueError('Cached features changed initial validation outputs')
    else:
        development_cached = development
    print('READY', name, counts, initial, 'cache_s', round(time.monotonic()-started, 2), flush=True)
    optimizer = torch.optim.AdamW([dict(params=vs, lr=RATES[k], tag=k) for k, vs in groups.items()],
                                  weight_decay=schedule.weight_decay)
    nsteps = math.ceil(len(training)/size)
    best, epoch0, history = None, 0, []
    grad = {tag: 0. for tag in groups}
    restart = out/(name+'_resume.pt')
    if restart.exists():
        prior = torch.load(restart, map_location='cpu', weights_only=True)
        if prior['config'] != cfg or prior['name'] != name:
            raise ValueError('Wrong training snapshot')
        model.restore(prior['model'])
        optimizer.load_state_dict(prior['opt'])
        torch.set_rng_state(prior['rng'])
        history, best, grad = prior['history'], prior['best'], prior['grad']
        epoch0 = len(history)
        print('RESUME', name, epoch0, flush=True)
        del prior
    for epoch in range(epoch0+1, schedule.epochs+1):
        epoch_start = time.monotonic()
        order = list(range(len(training)))
        random.Random(seed*1000+epoch).shuffle(order)
        model.train()
        nll = count = peak = 0
        trace = []
        for batch_index, batch in enumerate(batches(training, size, order), 1):
            step = (epoch-1)*nsteps+batch_index
            factor = schedule.factor(step, schedule.epochs*nsteps)
            for item in optimizer.param_groups:
                item['lr'] = RATES[item['tag']]*factor
            optimizer.zero_grad(set_to_none=True)
            loss, n, _ = loss_for(model, batch)
            (loss/n).backward()
            norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True))
            for tag, params in groups.items():
                if grad[tag] == 0.:
                    grad[tag] = math.sqrt(sum(float(p.grad.square().sum()) for p in params if p.grad is not None))
            optimizer.step()
            value = loss.detach().item()
            nll += value
            count += n
            peak = max(peak, norm)
            trace.append(dict(step=step, n=n, loss=value/n, grad_norm=norm, rate_factor=factor))

        dev_loss, probabilities = evaluate(model, development_cached, size)
        train_loss, _ = evaluate(model, probe, size)
        probe_metrics = metrics(labels, probabilities, .5)
        report = dict(epoch=epoch, train_bce=nll/count, train_probe=train_loss, gaps=count,
                      dev_bce=dev_loss, dev_at_half=probe_metrics, peak_grad=peak,
                      seconds=time.monotonic()-epoch_start, order=fingerprint(order))
        history.append(report)
        if best is None or dev_loss < best['loss']:
            best = dict(epoch=epoch, loss=dev_loss, scores=probabilities, params=trained(model))
        print('EPOCH', name, epoch, *(round(value, 6) for value in (nll/count, train_loss, dev_loss)),
              probe_metrics['correct'], round(report['seconds'], 2), flush=True)
        write_record(out/name/f'train_{epoch}.json', trace)
        write_record(out/(name+'_epochs.json'), history)
        save(restart, dict(config=cfg, name=name, history=history, best=best, grad=grad, model=trained(model),
                           opt=optimizer.state_dict(), rng=torch.get_rng_state()))
    if min(grad.values()) <= 0 or before != signature(model, frozen=True):
        raise ValueError('Inactive trainable weights or unexpected base drift')
    if initial_trainable == signature(model, frozen=False):
        raise ValueError('No trainable parameters changed')
    development_scores = tune(labels, best['scores'])
    threshold = development_scores['chosen']['threshold']
    weights = export(checkpoint, method, [seed], [best['params']], threshold, cfg)
    check = EncoderSegmenter.load(base, checkpoint)
    reloaded = evaluate(check.models[0], development, size)
    if (reloaded[0], reloaded[1]) != (best['loss'], best['scores']) or check.threshold != threshold:
        raise ValueError('Reloaded checkpoint changed development scores')
    result = dict(config=cfg, method=method, seed=seed, weights=weights, parameters=counts,
                  first_nonzero_gradient=grad, frozen_before_after=before, initial=initial, history=history,
                  chosen=best['epoch'], dev_bce=best['loss'], development=development_scores,
                  calibration=calibration(labels, best['scores']), seconds=time.monotonic()-started)
    write_record(out/(name+'_dev.json'), dict(weight=weights, predictions=best['scores']))
    write_record(summary, result)
    # A verified, complete run resumes from the final checkpoint. Drop only this run's optimizer snapshot.
    restart.unlink(missing_ok=True)
    print('FINISHED', name, best['epoch'], development_scores['chosen'], flush=True)
    return result

def ensemble(out, base, method, labels, development, cfg):
    seeds = [42, 314, 2026]
    runs = [out/f'{method}_{s}' for s in seeds]
    if not all(p.with_suffix('.json').exists() for p in runs):
        return
    states, scores = [], []
    for p in runs:
        summary = json.loads(p.with_suffix('.json').read_bytes())
        obj = json.loads((p.parent/(p.name+'_dev.json')).read_bytes())
        if (summary['config'] != cfg or summary['weights'] != obj['weight']
                or summary['weights']['sha256'] != digest(p.with_suffix('.pt'))):
            raise ValueError('Incompatible ensemble member')
        state = torch.load(p.with_suffix('.pt'), map_location='cpu', weights_only=True)
        states.extend(state['states'])
        scores.append(obj['predictions'])
    combined = [torch.tensor(group).mean(0).tolist() for group in zip(*scores, strict=True)]
    tuning = tune(labels, combined)
    threshold = tuning['chosen']['threshold']
    weights = export(out/(method+'.pt'), method, seeds, states, threshold, cfg)
    wrapper = EncoderSegmenter.load(base, out/(method+'.pt'))
    tested = []
    for i in range(0, len(development), 64):
        tested.extend(wrapper.scores([r['goal'] for r in development[i:i+64]]))
    if tested != combined or threshold != wrapper.threshold:
        raise ValueError('Mean probability differs from reloaded runtime')
    write_record(out/(method+'_dev.json'), dict(weight=weights, predictions=combined))
    write_record(out/(method+'.json'), dict(method=method, seeds=seeds, config=cfg,
                                            weights=weights, development=tuning,
                                            calibration=calibration(labels, combined)))
    print('ENSEMBLE', method, tuning['chosen'], flush=True)


def main(args):
    from internnav.model.utils import wordpiece_boundaries as wordpiece
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    train, dev = registered_corpus(args)
    if fingerprint([train, dev]) != DATA_ID:
        raise ValueError('Different training or validation labels')
    tokenizer = load_tokenizer(args.base)
    training, development = data(tokenizer, train), data(tokenizer, dev)
    labels = [r['splits'] for r in dev]
    probe = sorted(range(len(train)), key=lambda i: fingerprint(['mini_train_probe', train[i]['key']]))[:256]
    schedule = Schedule()
    cfg = dict(format=FORMAT, revision=REVISION, train=metadata(train), dev=metadata(dev), corpus=DATA_ID,
               probe=fingerprint(probe), base=BASE, rates=RATES, schedule=asdict(schedule), threads=args.threads,
               torch=str(torch.__version__), code=digest(Path(__file__)), module=digest(Path(wordpiece.__file__)),
               max_length=max(len(x.ids) for x, y in training+development),
               train_gaps=sum(len(y) for x, y in training), dev_gaps=sum(len(y) for x, y in development))
    identity = out/'config.json'
    if identity.exists() and json.loads(identity.read_bytes()) != cfg:
        raise ValueError('Incompatible fit configuration')
    write_record(identity, cfg)
    print('DATA', cfg['train_gaps'], cfg['dev_gaps'], cfg['max_length'], flush=True)
    for seed in args.seeds:
        for method in args.methods:
            run_seed(out, args.base, method, seed, training, development, probe, labels, schedule, digest(identity))
            ensemble(out, args.base, method, labels, dev, digest(identity))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('train', 'dev', 'starts', 'manifest', 'base', 'output'):
        parser.add_argument('--'+key, required=True, type=Path)
    parser.add_argument('--exclude', type=Path, nargs=2, required=True)
    parser.add_argument('--seeds', nargs='+', type=int, choices=(42, 314, 2026), default=[42])
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    parser.add_argument('--threads', type=int, default=3)
    main(parser.parse_args())
