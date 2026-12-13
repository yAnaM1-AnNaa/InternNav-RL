"""Paired recall changes at a fixed camera budget, with scene-bootstrap intervals."""
import argparse
from pathlib import Path

from .style import BLUE, GREEN, MUTED, ORANGE, data, heading, plt, write

GROUPS = {'g2': 'G2 test', 'g3': 'G3 test', 'train': 'G2 training', 'dev': 'G2 dev'}
ARMS = {'coverage_refine': ('Local swaps', MUTED, 's'), 'coverage_age': ('Age weighting', ORANGE, 'o'),
        'coverage_guard': ('Constrained', BLUE, 'D')}
BASE = 'coverage_start'


def records(root):
    rows = []
    for group in GROUPS:
        for perturbation in (['clean', 'missing', 'drift5'] if group in ('g2', 'g3') else ['clean']):
            summary = data(root/'memory_guard'/group/perturbation/'summary.json')
            for key, values in summary['metrics'].items():
                for name in ARMS:
                    p = values['paired'][name+'_minus_'+BASE]
                    times = summary['runtime'][name]
                    rows.append(dict(group=group, condition=perturbation, measure=key, model=name,
                                     scenes=values['scenes'], routes=values['routes'], requests=values['probes'],
                                     control=values['means'][BASE], value=values['means'][name], delta=p['delta'],
                                     lower=p['ci95'][0], upper=p['ci95'][1], query_ms_p50=times['query_ms']['p50'],
                                     query_ms_p95=times['query_ms']['p95'], capture_ms_p50=times['capture_ms']['p50']))
    return rows


def plot(root):
    rows = records(root)
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 4.35))
    fig.subplots_adjust(top=.784, bottom=.231, wspace=.19, left=.183, right=.969)
    for ax, (letter, metric, title) in zip(axes, [('a', 'age64/matched_nominal', 'Both images ≥64 frames old'),
                                                ('b', 'age1/any_nominal', 'All past images')]):
        heading(ax, letter, title)
        ax.grid(False)
        ax.grid(axis='x')
        ax.axvline(0., color=GREEN, lw=.95, zorder=2)
        ticks = []
        for y, (group, label) in enumerate(GROUPS.items()):
            block = [r for r in rows if r['group'] == group and r['condition'] == 'clean' and r['measure'] == metric]
            if len(block) != 3:
                raise ValueError('Missing method')
            if letter == 'a':
                ticks.append(f"{label}\n{block[0]['routes']} old / {data_size(rows, group)} total")
            if y == 2:
                ax.axhline(1.5, color='#CAD4D9', lw=.85)
            for span, r in zip((-.21, 0., .21), block):
                name, c, mark = ARMS[r['model']]
                d, low, high = [100.*r[k] for k in ('delta', 'lower', 'upper')]
                ax.errorbar(d, y+span, xerr=[[d-low], [high-d]], color=c, label=name if y == 0 else None,
                            marker=mark, capsize=2.4, ms=4.4, lw=1.5, elinewidth=1.2)
        ax.set_yticks(range(4), ticks if ticks else ['']*4)
        ax.set_ylim(3.5, -.5)
        ax.set_xlabel('Change in coverage (percentage points)')
        ax.margins(x=.09)
        ax.tick_params(axis='y', labelsize=8.)
    fig.legend(*axes[0].get_legend_handles_labels(), bbox_to_anchor=(.54, .99), ncols=3, loc='upper center')
    fig.text(.045, .075, 'Relative to the 24-frame start-pinned bank. Five retrieved images per query. Whiskers give paired 95% scene intervals.',
             size=8., color=MUTED)
    fig.text(.045, .03, 'The two lower groups previously provided progress supervision. Counts show routes eligible for old and all-image recall.',
             size=8., color=MUTED)
    write(fig, root/'exhibits'/'figures', 'fig_age_recall', rows)


def data_size(rows, group):
    return next(r['routes'] for r in rows if r['group'] == group and r['measure'] == 'age1/any_nominal')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    plot(parser.parse_args().root)
