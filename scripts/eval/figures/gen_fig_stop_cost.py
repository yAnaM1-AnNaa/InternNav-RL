"""Calibration over all available decisions and net changes under four error costs."""
import argparse
from pathlib import Path

from .style import BLUE, INK, MUTED, ORANGE, data, heading, plt, write

MODELS = (('distance', 'Distance', ORANGE, '^'), ('history', 'Motion history', BLUE, 'o'))
ARMS = (('bounded', 'Bounded', BLUE, 'o'), ('coverage_start', 'Coverage + start', ORANGE, '^'))
COSTS = (0., .25, .5, 1.)


def rows_for(root, through):
    stop = data(root/'scores'/f'early_stop_held_{through}'/'summary.json')['reports']
    new = data(root/'scores'/f'calibration_held_{through}'/'summary.json')['reports']
    rows = []
    for name in new:
        for key, entry in new[name]['main']['calibration'].items():
            model, head = key.split('_')
            r = stop[name]['main']['losses'][model][head]
            for b in entry['bins']:
                rows.append(dict(kind='calibration', arm=name, model=model, target=head, subset='main',
                                 **b, bce=r['bce'], brier=r['brier'], ece=entry['ece']))
        for subset, result in new[name].items():
            if subset not in ('main', 'exclusive'):
                continue
            for method in ('history_gain', 'history_fixed'):
                for c in COSTS:
                    effect = result['changes'][f'{method}_cost_{c:g}']
                    rows.append(dict(kind='utility', arm=name, model=method, subset=subset, cost=c,
                                     episodes=result['n'], net=effect['delta'], low=effect['ci95'][0],
                                     high=effect['ci95'][1]))
    fields = dict.fromkeys(k for row in rows for k in row)
    return [fields | r for r in rows]


def render(root, through):
    rows = rows_for(root, through)
    fig, axes = plt.subplots(1, 3, figsize=(7.35, 3.5))
    fig.subplots_adjust(top=.735, bottom=.355, left=.09, right=.982, wspace=.48)
    for i, (head, label) in enumerate([('near', 'Stop now'), ('finish', 'Continue')]):
        ax = axes[i]
        heading(ax, 'AB'[i], label)
        ax.plot([0, 1], [0, 1], '--', lw=1., color=MUTED)
        for model, caption, color, marker in MODELS:
            bins = [r for r in rows if r['arm'] == 'bounded' and r['target'] == head and
                    r['model'] == model and r['observations']]
            ax.plot([r['predicted'] for r in bins], [r['observed'] if r['mass'] >= .01 else None for r in bins],
                    color=color, label=caption, linewidth=1.3, marker=marker, ms=4.6, mec='white', mew=.45)
            rare = [r for r in bins if r['mass'] < .01]
            ax.plot([r['predicted'] for r in rare], [r['observed'] for r in rare], linestyle='none',
                    marker=marker, ms=3.8, mfc='white', mec=color, mew=.75)
        ax.set(xlim=(-.03, 1.03), ylim=(-.03, 1.03), xticks=[0, .5, 1], yticks=[0., .25, .50, .75, 1.],
               xlabel='Predicted probability')
        if not i:
            ax.set_ylabel('Observed frequency')
    ax = axes[2]
    heading(ax, 'C', 'Early STOP')
    ax.axhline(0, color=INK, ls='--', lw=1.)
    for j, (mode, label, color, marker) in enumerate(ARMS):
        effects = [r for r in rows if r['kind'] == 'utility' and r['model'] == 'history_gain'
                   and r['arm'] == mode and r['subset'] == 'main']
        assert [r['cost'] for r in effects] == list(COSTS)
        errors = [[100*(r['net']-r['low']) for r in effects], [100*(r['high']-r['net']) for r in effects]]
        ax.errorbar([i+.09*(2*j-1) for i, _ in enumerate(effects)], [r['net']*100 for r in effects],
                    yerr=errors, label=label, color=color, fmt=marker, mec='white', mew=.7, ms=5., lw=1.5,
                    capsize=2., zorder=3)
    ax.set(xlabel='Cost per false STOP', ylabel='Net change per 100', xlim=(-.45, 3.45))
    ax.set_xticks(range(len(COSTS)), ['0', '0.25', '0.5', '1'])
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper left', ncol=2, bbox_to_anchor=(.084, .985),
               handlelength=1.8, columnspacing=1.2)
    fig.legend(*ax.get_legend_handles_labels(), loc='upper right', ncol=2, bbox_to_anchor=(.998, .985),
               handlelength=1.8, columnspacing=1.2)
    fig.text(.035, .14, 'A–B    Bounded history. Open symbols mark bins with <1% of the total episode-weighted mass.', color=MUTED, fontsize=8.2)
    fig.text(.035, .082, 'C        Success gain minus the cost of additional false stops. Intervals use paired scene resampling.',
             color=MUTED, fontsize=8.2)
    fig.text(.035, .024, f'          {444*through:,} episodes per policy across 444 routes. The early-stop threshold stays fixed at 0.15.',
             color=MUTED, fontsize=8.2)
    write(fig, root/'exhibits'/'figures', 'fig_stop' if through == 3 else 'fig_stop_preview', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--through', type=int, choices=(1, 3), default=3)
    args = parser.parse_args()
    render(args.root, args.through)
