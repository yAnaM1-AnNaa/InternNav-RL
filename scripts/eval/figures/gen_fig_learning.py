"""Trace fixed probes, development losses and exact splitting under the same supervision."""
import argparse
from pathlib import Path

import numpy as np

from .style import BLUE, GOLD, GREEN, INK, MUTED, ORANGE, PINK, data, heading, plt, write

ENCODERS = {'frozen': ('Output head', GOLD, 'o'), 'lora': ('LoRA', ORANGE, 's'), 'full': ('Full update', GREEN, '^')}


def n1_training(root, out, seed=42):
    run = data(root/f'train/seed{seed}/metrics.json')
    ep = run['epochs']
    if [r['epoch'] for r in ep] != [1, 2, 3, 4] or run['selected'] != min(ep, key=lambda r: r['dev']['token_ce'])['epoch']:
        raise ValueError('Incomplete training or incorrect model selection')
    primary = run['primary']
    selected = run['selected']
    fig, axes = plt.subplots(1, 2, figsize=(7.75, 3.32))
    fig.subplots_adjust(left=.092, right=.978, wspace=.28, top=.73, bottom=.19)
    rows = []
    for ax, field, title, letter in zip(axes, ('token_ce', 'delimiter_ce'),
                                      ('All answer tokens', 'Boundary tokens'), 'ab', strict=True):
        heading(ax, letter, title)
        ax.axvspan(primary-.11, primary+.11, facecolor='#E6EDF1', zorder=-1)
        for group, label, color, marker in [('train_probe', 'Training probe', BLUE, 'o'),
                                           ('dev', 'Development', ORANGE, 's')]:
            values = [r[group][field] for r in ep]
            ax.plot(range(1, 5), values, marker=marker, color=color, label=label, zorder=4)
            if group == 'dev':
                ax.plot(selected, values[selected-1], marker='o', ms=11., mfc='none', mec=INK,
                        color=INK, mew=1.2, zorder=5, label='Selected epoch')
            for epoch, v in enumerate(values, 1):
                rows.append(dict(seed=seed, split=group, epoch=epoch, measure=field, nats=v,
                                 primary=int(epoch == primary), selected=int(epoch == selected)))
        ax.set(xlim=(.76, 4.24), xticks=range(1, 5), xlabel='Epoch', ylabel='Cross-entropy (nats)')
        ax.set_ylim(bottom=0, top=ax.get_ylim()[1]*1.08)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper left', bbox_to_anchor=(.079, .988), ncols=3, columnspacing=1.5)
    fig.text(.978, .933, f'Preselected epoch {primary} shaded', ha='right', va='center', color=MUTED, size=8.4)
    write(fig, out, f'fig_n1_seed{seed}', rows)


def encoders(root, out, seeds):
    folder = root/'encoder/training'
    fig, axes = plt.subplots(1, 2, figsize=(7.75, 3.38), sharey=True)
    fig.subplots_adjust(left=.096, right=.975, wspace=.15, top=.73, bottom=.19)
    rows = []
    maximum = 0.
    for method, (label, color, marker) in ENCODERS.items():
        series = []
        for seed in seeds:
            state = data(folder/f'{method}_{seed}.json')
            ep = state['history']
            chosen = state['chosen']
            if len(ep) != 8 or ep[chosen-1]['dev_bce'] != min(r['dev_bce'] for r in ep):
                raise ValueError('Expected all eight epochs and the minimum dev checkpoint')
            series.append([[x['train_probe'], x['dev_bce']] for x in ep])
            for r in ep:
                rows.append(dict(method=method, seed=seed, epoch=r['epoch'], training_online=r['train_bce'],
                                 training_probe=r['train_probe'], development=r['dev_bce'],
                                 selected=int(r['epoch'] == chosen)))
        x = np.arange(1, 9)
        values = np.array(series)
        maximum = max(maximum, values.max())
        for j, ax in enumerate(axes):
            arm = values[:, :, j]
            if len(seeds) > 1:
                ax.fill_between(x, arm.min(0), arm.max(0), color=color, alpha=.14, lw=0)
            ax.plot(x, arm.mean(0), color=color, marker=marker, ms=4, label=label)
    for ax, name, letter in zip(axes, ('Fixed training probe', 'Development scenes'), 'ab', strict=True):
        heading(ax, letter, name)
        ax.set(xticks=x, xlabel='Epoch', ylim=(0., maximum*1.10))
    axes[0].set_ylabel('Binary cross-entropy per gap (nats)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper left', bbox_to_anchor=(.08, .99), ncols=3, columnspacing=1.4)
    note = f'Mean and range over {len(seeds)} seeds' if len(seeds) > 1 else f'Seed {seeds[0]}'
    fig.text(.976, .933, note, ha='right', va='center', color=MUTED, size=8.4)
    write(fig, out, 'fig_minilm_loss', rows)


def transfer(root, out, tag, suffix):
    panels = [('val_seen', 'Seen environments'), ('held', 'Held-out routes'), ('test', 'Public test text')]
    models = [('large', 'Logistic', MUTED), ('local', 'Local CNN', PINK), ('frozen'+suffix, 'Output head', GOLD),
              ('full'+suffix, 'Full update', GREEN), ('lora'+suffix, 'LoRA', ORANGE), ('context', 'BiGRU', BLUE)]
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.8), sharex=True)
    fig.subplots_adjust(left=.136, right=.991, wspace=.08, top=.725, bottom=.24)
    rows = []
    for j, ((panel, title), ax) in enumerate(zip(panels, axes, strict=True)):
        x = data(root/f'transfer/scores/{tag}/{panel}/summary.json')['main']
        heading(ax, 'abc'[j], title)
        for i, (key, name, color) in enumerate(models):
            m = x['methods'][key]
            value = 100.*m['route_macro']['complete']
            ax.barh(i, value, color=color, height=.57)
            ax.text(value+1.6, i, f'{value:.1f}', va='center', size=8., color=INK)
            rows.append(dict(dataset=panel, model=key, n=x['n'], routes=x['routes'], scenes=x['scenes'],
                             correct=m['correct'], gap_bce=m['gap_bce'], exact_percent=value,
                             boundary_f1=m['route_macro']['boundary_f1'], rejected=m['rejected']))
        ax.set_yticks(range(len(models)), labels=[m[1] for m in models] if not j else [])
        ax.invert_yaxis()
        ax.grid(False)
        ax.grid(axis='x')
        ax.set(xlim=(0., 102.), xticks=(0, 25, 50, 75, 100))
        ax.tick_params(axis='x', labelsize=7.7)
        ax.text(.5, -.21, f"{x['n']:,} instructions", transform=ax.transAxes, ha='center', size=8., color=MUTED)
    fig.text(.136, .932, 'Exact instruction segmentation (%)', fontsize=11., weight='bold')
    fig.text(.987, .932, 'Route-weighted', fontsize=8.3, ha='right', color=MUTED)
    fig.text(.136, .035, 'Output head, LoRA and full update use MiniLM-L6.  '+
             ('MiniLM seed 42. CNN and BiGRU use three seeds.' if suffix else 'Neural models average three seeds.'),
             color=MUTED, size=8.)
    write(fig, out, 'fig_language_transfer', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--preliminary', action='store_true')
    args = parser.parse_args()
    folder = args.root/'exhibits'/('progress_figures' if args.preliminary else 'figures')
    n1_training(args.root, folder)
    if not args.preliminary:
        n1_training(args.root, folder, 314)
    encoders(args.root, folder, [42] if args.preliminary else [42, 314, 2026])
    transfer(args.root, folder, 'first' if args.preliminary else 'complete', '_42' if args.preliminary else '')
