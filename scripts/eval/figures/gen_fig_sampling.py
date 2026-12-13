"""Effect of observation frequency on causal progress estimates."""
import argparse
from pathlib import Path

from .style import BLUE, GREEN, MUTED, ORANGE, data, heading, plt, write

STRIDES = ('full', 'every2', 'every3')
METHODS = {
    'history': ('History', BLUE, 'o', '--'),
    'chain': ('Monotone filter', ORANGE, '^', '-'),
    'chain_motion': ('Filter at fixed motion intervals', GREEN, 's', '-'),
}


def render(root):
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(7.25, 5.25), sharex=True, sharey=True)
    fig.subplots_adjust(top=.843, left=.097, right=.968, bottom=.15, wspace=.14, hspace=.39)
    for col, group in enumerate(('g2', 'g3')):
        results = data(root/'sampling'/'stream'/group/'summary.json')['results']
        for row, (source, label) in enumerate((('reference', 'Reference steps'), ('automatic', 'Predicted steps'))):
            cells = results[source]
            ax = axes[row, col]
            heading(ax, 'ABCD'[2*row+col], f'{group.upper()}    {label}')
            for stride, key in enumerate(STRIDES, start=1):
                for method, raw in cells['means'][key].items():
                    other = cells['effect'][key].get(method.removesuffix('_motion'), {}) if method.endswith('_motion') else {}
                    item = dict(group=group, source=source, routes=cells['routes'], scenes=cells['scenes'],
                                instructions=cells['instructions'], stride=stride, method=method)
                    for stat in ('correct', 'ce', 'behind', 'skips', 'suffix_iou', 'backward', 'jump'):
                        item[stat] = raw.get(stat)
                        metric = other.get(stat, {})
                        item[stat+'_vs_frame'] = metric.get('delta')
                        item[stat+'_lo'], item[stat+'_hi'] = metric.get('ci95', (None, None))
                    rows.append(item)
            for m, (name, color, marker, ls) in METHODS.items():
                y = [100*cells['means'][k][m]['correct'] for k in STRIDES]
                ax.plot([1, 2, 3], y, marker=marker, color=color, label=name, ls=ls,
                        markerfacecolor='white' if m == 'history' else color,
                        markersize=7.0 if m == 'history' else 3.9, markeredgewidth=1.25)
            delta = cells['effect']['every3']['chain']['correct']
            lo, hi = [100*q for q in delta['ci95']]
            ax.text(.022, .045, f"Stride 3     {100*delta['delta']:+.1f} pp   [{lo:+.1f}, {hi:+.1f}]",
                    transform=ax.transAxes, color=MUTED, fontsize=8.)
            ax.set_xticks([1, 2, 3], ['All frames', 'Every 2nd', 'Every 3rd'])
            ax.set_xlim(.91, 3.17)
            ax.set_ylim(48, 80)
            ax.set_yticks([55, 60, 65, 70, 75, 80])
            if col == 0:
                ax.set_ylabel('Correct step (%)' if row == 0 else 'Correct start word (%)')
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper center', ncol=3, bbox_to_anchor=(.51, .989))
    fig.text(.097, .032, 'Differences compare the two filter schedules at identical frames. Brackets show paired 95% scene intervals.',
             fontsize=8., color=MUTED)
    write(fig, root/'exhibits'/'figures', 'fig_sampling', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    render(parser.parse_args().root)
