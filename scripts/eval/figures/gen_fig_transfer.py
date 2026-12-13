"""Paired scene uncertainty for motion replay and subtask localization."""
import argparse
from pathlib import Path

import numpy as np

from .style import BLUE, GREEN, INK, MUTED, ORANGE, PINK, data, heading, plt, write


def interval(ax, y, estimate, lo, hi, color, marker, label):
    if not np.isfinite((y, estimate, lo, hi)).all() or lo > hi:
        raise ValueError('Bad interval')
    ax.plot([lo, hi], [y, y], lw=1.45, color=color, solid_capstyle='round')
    ax.plot(estimate, y, color=color, marker=marker, label=label, ls='none',
            ms=5.4, mec='white', mew=.5, zorder=4)


def zero_axis(ax, n):
    ax.grid(False)
    ax.grid(axis='x')
    ax.axvline(0., color=MUTED, lw=1., zorder=1)
    ax.set_ylim(n-.48, -.52)
    ax.spines['bottom'].set_visible(False)


def motion(root, out):
    labels = {'main': 'G2   ·   seed 42', 'replication': 'G3   ·   seed 314', 'repeat': 'G2   ·   seed 314'}
    methods = [('handoff', 'Handoff', MUTED, 'D'), ('shape', 'Shape', BLUE, 'o'),
               ('history', 'Shape + prior', GREEN, '^'), ('motion', 'Shape + prior + motion', ORANGE, 's')]
    fig, axes = plt.subplots(1, 2, figsize=(8., 3.73))
    fig.subplots_adjust(left=.149, right=.983, top=.755, bottom=.215, wspace=.16)
    rows = []
    for ax, key, title, letter in zip(axes, ('expert50', 'prefix50'), ('Distance from expert', 'Plan discontinuity'),
                                      'ab', strict=True):
        heading(ax, letter, title)
        zero_axis(ax, len(labels))
        for j, name in enumerate(labels):
            trial = data(root/'motion/lateral'/(name+'.json'))
            result = trial['summary'][key]
            for k, (method, label, color, mark) in enumerate(methods):
                contrast = result['comparisons'][method+'_minus_center']
                value, lo, hi = np.multiply([contrast['difference'], *contrast['ci95']], 1000)
                interval(ax, j+(k-1.5)*.19, value, lo, hi, color, mark, label if j == 0 else None)
                rows.append(dict(dataset=name, metric=key, method=method, frames=result['support'],
                                 scenes=result['scenes'], routes=result['routes'],
                                 center_mm=1000.*result['means']['center'], mean_mm=1000.*result['means'][method],
                                 difference_mm=value, ci_low=lo, ci_high=hi))
        ax.set_yticks(range(len(labels)), labels=labels.values() if letter == 'a' else [])
        ax.set_xlabel('Change from center (mm)')
        ax.margins(x=.06)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc='upper center', bbox_to_anchor=(.53, .99), ncols=4, columnspacing=1.3)
    fig.text(.149, .025, '0.5 m horizon.  Lower is better.  Bars show paired 95% scene intervals.  The two G2 runs share routes.',
             size=8.1, color=MUTED)
    write(fig, out, 'fig_recorded_motion', rows)


def localization(root, out):
    contrasts = [
        ('reference', 'history_minus_distance', 'Motion on reference steps'),
        ('automatic', 'history_minus_distance', 'Motion on predicted steps'),
        ('localization', 'adapt_minus_context', 'Adapt the segmenter'),
        ('localization', 'adapt_minus_adjust', 'Adapt vs. threshold only'),
        ('localization', 'adapt_minus_scratch', 'Adapt vs. random init.'),
    ]
    rows = []
    fig, ax = plt.subplots(figsize=(7.75, 3.77))
    fig.subplots_adjust(left=.303, right=.758, top=.79, bottom=.22)
    zero_axis(ax, len(contrasts))
    ax.axhspan(-.5, .5, color='#EFF4F7', zorder=-1)
    ax.axhline(1.5, color='#D4DEE4', lw=.8, zorder=-1)
    ax.set_xlabel('Change in current-step accuracy (pp)')
    ax.set_yticks(range(len(contrasts)), labels=[row[2] for row in contrasts])
    for i, (group, key, name) in enumerate(contrasts):
        for j, (dataset, color, mark) in enumerate([('g2', BLUE, 'o'), ('g3', ORANGE, 's')]):
            align = data(root/'alignment'/dataset/'summary.json')
            progress = data(root/'progress/online'/dataset/'summary.json')
            if group == 'localization':
                x = align[group]['paired'][key]
                values = [x['delta']['correct'], *x['ci95']['correct']]
                means = align[group]['means']
            else:
                entry = progress['scores'][group]['all']
                x = entry['paired'][key]['correct']
                values = [x['delta'], *x['ci95']]
                means = entry['means']
            value, lo, hi = np.multiply(values, 100)
            new, baseline = key.split('_minus_')
            new_acc, old_acc = 100.*means[new]['correct'], 100.*means[baseline]['correct']
            y = i+(j-.5)*.35
            interval(ax, y, value, lo, hi, color, mark, dataset.upper() if i == 0 else None)
            ax.text(1.06, y, f'{old_acc:.2f}   →   {new_acc:.2f}', transform=ax.get_yaxis_transform(),
                    ha='left', va='center', size=8.3, color=INK)
            rows.append(dict(dataset=dataset, condition=group, contrast=key, baseline=old_acc, accuracy=new_acc,
                             difference_pp=value, ci_low=lo, ci_high=hi))
    ax.margins(x=.05)
    fig.text(.039, .925, 'Which subtask is current?', weight='bold', size=11)
    fig.text(.786, .851, 'Accuracy (%)', size=8.7, color=MUTED)
    fig.legend(loc='upper center', bbox_to_anchor=(.581, .986), ncols=2)
    fig.text(.039, .033, 'Only the shaded row uses reference boundaries.  All others use predicted cuts.  Paired 95% scene intervals.',
             size=8.1, color=MUTED)
    write(fig, out, 'fig_localization', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    folder = args.root/'exhibits/figures'
    motion(args.root, folder)
    localization(args.root, folder)
