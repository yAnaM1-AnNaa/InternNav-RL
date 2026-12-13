"""Disentangle accuracy over all inputs from accuracy after confidence filtering."""
import argparse
from pathlib import Path

import numpy as np

from .style import BLUE, GREEN, INK, MUTED, ORANGE, PINK, data, heading, plt, write

LABELS = ('Original', 'Lowercase', 'No punctuation', 'Both changes')
STYLES = ('clean', 'lower', 'unmarked', 'plain')


def formats(root, out):
    rows = []
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.3, 3.65))
    fig.subplots_adjust(left=.154, right=.966, top=.766, bottom=.287, wspace=.32)
    summary = [data(root/f'format/test/{s}/summary.json') for s in STYLES]
    if any((r['n'], r['routes']) != (4173, 1391) for r in summary):
        raise ValueError('Unexpected corpus')
    for key, label, marker, color, offset in [
            ('context', 'Original training', 'o', BLUE, -.14),
            ('control', 'Mixed dev only', '^', PINK, .0),
            ('augment', 'Mixed train + dev', 's', ORANGE, .14)]:
        items = [r['methods'][key] for r in summary]
        y = np.arange(len(items))+offset
        for s, item in zip(STYLES, items):
            rows.append(dict(format=s, method=key, n=4173, exact=item['correct'],
                             percent=100*item['accuracy'], gap_bce=item['gap_bce'], invalid=item['rejected']))
        for ax, name, multiplier in ((a, 'accuracy', 100), (b, 'gap_bce', 1)):
            values = np.array([q[name] for q in items])*multiplier
            ax.scatter(values, y, c=color, marker=marker, s=33, label=label, lw=.6, edgecolor='white', zorder=4)
            if key != 'control':
                for j in (2, 3):
                    fmt = '.1f' if name == 'accuracy' else '.3f'
                    off = (-6, 'right') if values[j] > (.15 if ax is b else 65) else (6, 'left')
                    ax.annotate(format(values[j], fmt), (values[j], y[j]), xytext=(off[0], 2 if off[1] == 'right' and ax is b else 0),
                                textcoords='offset points', va='center', ha=off[1], size=8., color=color)
    for ax in (a, b):
        ax.set_ylim(3.49, -.48)
        ax.set_yticks(range(4), LABELS if ax is a else ['']*4)
        ax.grid(False)
        ax.grid(axis='x', lw=.72)
        for j in (1, 3):
            ax.axhspan(j-.43, j+.43, fc='#F4F7F9', zorder=-1, lw=0)
    a.set(xlim=(0, 86), xticks=[0, 20, 40, 60, 80], xlabel='All cuts correct (%)')
    b.set(xlim=(0, .215), xticks=np.arange(5)*.05, xlabel='Binary cross-entropy per gap (nats)')
    heading(a, 'A', 'Complete instructions')
    heading(b, 'B', 'Boundary loss')
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc='upper center', bbox_to_anchor=(.525, .996), handletextpad=.32,
               columnspacing=1.8)
    fig.text(.029, .087, 'Each condition uses the same 4,173 FGR2R test instructions. Labels stay fixed after editing.',
             color=INK, size=8.4)
    fig.text(.029, .032, 'Mixed dev selects checkpoints and a threshold on original and doubly edited inputs. Training budgets match.',
             color=MUTED, size=8.1)
    write(fig, out, 'fig_format', rows)


def selection(root, out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.3, 3.98))
    fig.subplots_adjust(left=.084, right=.977, bottom=.268, top=.788, wspace=.31)
    rows = []
    b.plot([0, 100], [0, 100], ls='--', lw=1., color=MUTED, zorder=1, label='Perfect agreement')
    for style, name, marker, color in [('clean', 'Original', 'o', BLUE), ('plain', 'Both changes', 's', ORANGE)]:
        source = root/'selective/test'/style
        values = data(source/'values.json')
        summary = data(source/'summary.json')
        report = summary['confidence']['calibrated']
        cutoffs = np.arange(101)/100.
        usable = np.array([v['usable'] for v in values], dtype=float)
        confidence = np.array([v['calibrated'] for v in values], dtype=float)
        valid = np.array([v['valid'] for v in values], dtype=bool)
        samples = []
        for level in cutoffs:
            keep = (confidence >= level) & valid
            n = int(keep.sum())
            success = int(usable[keep].sum())
            x, y = n/len(values), success/n if n else None
            rows.append(dict(style=style, plot='retention', value=level, n=n, numerator=success,
                             fraction=x, accuracy=y, total=len(values)))
            if n:
                samples.append((100*x, 100*y))
            if level in (.9, .95):
                q = report['retained'][str(level)]
                if n != q['count'] or success != q['usable']:
                    raise ValueError('Threshold mismatch')
            if level == .9:
                a.scatter(100*x, 100*y, color=color, marker=marker, s=48, edgecolor='white', lw=.6, zorder=4)
                a.annotate(f'{100*x:.1f}% kept', (100*x, 100*y), textcoords='offset points',
                           xytext=(0, 9 if style == 'clean' else -15), ha='center', fontsize=8, color=color)
        a.plot(*zip(*samples), c=color, label=name, lw=1.8)
        dots = []
        for item in report['bins']:
            n, predicted, truth = item['count'], item['mean'], item['frequency']
            rows.append(dict(style=style, plot='reliability', value=item['bin']/10., n=n,
                             numerator=round(truth*n) if n else 0, fraction=predicted, accuracy=truth, total=len(values)))
            if n:
                dots.append((100*predicted, 100*truth))
        b.plot(*zip(*dots), color=color, lw=1.4, marker=marker, ms=4.7, mec='white', mew=.5, label=name)
    a.set(xlim=(0, 102), ylim=(69, 103), yticks=[70, 80, 90, 100], xlabel='Fraction of all instructions kept (%)',
          ylabel='Usable among those kept (%)')
    b.set(xlim=(-2, 102), ylim=(-2, 104), xlabel='Mean text confidence (%)', ylabel='Usable in each bin (%)')
    heading(a, 'A', 'Accuracy vs. coverage')
    heading(b, 'B', 'Reliability by confidence')
    handles, names = b.get_legend_handles_labels()
    fig.legend(handles[1:]+handles[:1], names[1:]+names[:1], loc='upper center', ncol=3,
               bbox_to_anchor=(.51, .997), handletextpad=.6, columnspacing=1.65)
    fig.text(.028, .081, 'Usable means all algorithmic cuts match and the command list passes validation. Markers in A indicate a 0.90 threshold.',
             color=INK, size=8.)
    fig.text(.028, .032, 'Format selection uses the original model with punctuation and the augmented model otherwise. Each series has 4,173 inputs.',
             color=MUTED, size=7.9)
    write(fig, out, 'fig_selection', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    folder = args.root/'exhibits/figures'
    formats(args.root, folder)
    selection(args.root, folder)
