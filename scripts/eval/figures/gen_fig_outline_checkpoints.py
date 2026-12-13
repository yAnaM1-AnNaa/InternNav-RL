"""Plot all RGB checkpoints against development selection and held generation, with the same denominators."""
import argparse
from pathlib import Path

import numpy as np

from scripts.eval.check_outline_tables import aggregate, read, verify_metrics
from scripts.eval.check_panel_tables import digest
from .style import BLUE, INK, MUTED, ORANGE, data, heading, plt, write

SEEDS = (42, 314)


def collect(root):
    tables = root/'tables/outlines'
    metrics, cases = aggregate(read(tables/'instructions.csv'))
    verify_metrics(metrics, read(tables/'metrics.csv'))
    verify_metrics(cases, read(tables/'outcomes.csv'))
    m = {(x['model'], x['metric']): x for x in metrics}
    c = {x['model']: x for x in cases}
    identities = data(root/'outline_audit/summary.json')['weights']
    series = []
    for seed in SEEDS:
        folder = root/'train'/f'seed{seed}'
        log = data(folder/'metrics.json')
        epochs = log['epochs']
        if [r['epoch'] for r in epochs] != [1, 2, 3, 4] or log['primary'] != 2 or (
                min(epochs, key=lambda r: r['dev']['token_ce'])['epoch'] != log['selected']):
            raise ValueError('Incomplete training or incorrect epoch selection')
        for s in epochs:
            i = s['epoch']
            tag = f'seed{seed}_e{i}'
            if (s['sha256'] != digest(folder/s['file']) or s['sha256'] != identities[tag]
                    or s['dev']['samples'] != 49 or s['dev']['tokens'] != 1373
                    or m[tag, 'complete']['count'] != 1332 or m[tag, 'token_ce']['count'] != 44380):
                raise ValueError(f'Mismatched evaluation for {tag}')
            record = dict(tag=tag, seed=seed, epoch=i, selected=int(i == log['selected']),
                          train_probe=s['train_probe']['token_ce'], dev=s['dev']['token_ce'],
                          examples=1284, tokens=44380, instructions=1332)
            for k in ('token_ce', 'delimiter_ce', 'other_ce', 'eos_ce', 'complete', 'valid', 'word_sequence',
                      'boundary_f1'):
                record[k] = m[tag, k]['value']
            record.update(exact=c[tag]['exact'], invalid=c[tag]['invalid_command']+c[tag]['invalid_json']
                          +c[tag]['over_six'], old_token_ce=m['reference', 'token_ce']['value'],
                          old_complete=m['reference', 'complete']['value'])
            series.append(record)
    return series


def plot(root):
    values = collect(root)
    fig, axes = plt.subplots(1, 3, figsize=(7.72, 2.97))
    fig.subplots_adjust(left=.076, right=.987, top=.763, bottom=.202, wspace=.31)
    for ax, key, title, letter, factor in zip(
            axes, ('dev', 'token_ce', 'complete'), ('Development CE', 'Held CE', 'Exact outlines'),
            'abc', (1, 1, 100)):
        heading(ax, letter, title)
        for seed, marker, color in zip(SEEDS, ('o', 's'), (BLUE, ORANGE)):
            runs = [v for v in values if v['seed'] == seed]
            x = [r['epoch'] for r in runs]
            y = [r[key]*factor for r in runs]
            selected, = [j for j, r in enumerate(runs) if r['selected']]
            ax.plot(x, y, marker=marker, color=color, label=f'Seed {seed}', lw=1.65, ms=4.9, zorder=4)
            ax.plot(x[selected], y[selected], marker='o', color=INK, ms=11.6, markerfacecolor='none',
                    markeredgewidth=.95, label='Development choice' if seed == 42 else None, zorder=5)
        if key != 'dev':
            baseline = values[0]['old_'+key]*factor
            ax.axhline(baseline, linestyle='--', color=MUTED, lw=1.3, label='Prior adapter')
        ax.set(xticks=[1, 2, 3, 4], xlim=(.65, 4.35), xlabel='Epoch')
    all_ce = [r[k] for r in values for k in ('dev', 'token_ce', 'old_token_ce')]
    lower = np.floor(min(all_ce)*100)/100
    upper = np.ceil(max(all_ce)*100)/100
    for ax in axes[:2]:
        ax.set_ylim(lower-.0015, upper+.002)
        ax.set_yticks(np.arange(lower, upper+.001, .01))
    axes[0].set_ylabel('Nats per token')
    axes[2].yaxis.set_major_formatter(lambda x, _: f'{x:.0f}%')
    axes[2].margins(y=.16)
    h, labels = axes[1].get_legend_handles_labels()
    fig.legend(h, labels, loc='upper center', ncols=4, bbox_to_anchor=(.510, 1.00),
               columnspacing=2., handlelength=1.9)
    write(fig, root/'exhibits/figures', 'fig_n1_compare', values)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    plot(parser.parse_args().root)
