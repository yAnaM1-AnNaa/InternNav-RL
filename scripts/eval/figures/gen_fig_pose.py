"""Paired scene effects of perturbed odometry on a half-metre path."""
import argparse
from pathlib import Path

from .style import BLUE, INK, MUTED, ORANGE, data, heading, plt, write

PANELS = {'main': 'G2   seed 42', 'replication': 'G3   seed 314', 'repeat': 'G2   seed 314'}
METHODS = {'motion': ('Motion', ORANGE, '^', .12), 'balanced': ('Balanced', BLUE, 'o', -.12)}
CASES = {
    'clean': 'Recorded',
    'drift': '5°/m drift',
    'jitter': '1 cm, 1°',
    'heavy': '5 cm, 5°',
    'late': '1 tick late',
}


def observations(root):
    rows = []
    for panel in PANELS:
        raw = data(root/'motion'/'balanced'/(panel+'.json'))['stress']
        for metric in ('expert50', 'prefix50', 'expert100', 'prefix100', 'lateral_mse', 'lateral_mae'):
            d = raw['summary'][metric]
            scale = 1.e6 if metric.endswith('mse') else 1000.
            for case in CASES:
                for method in ('motion', 'balanced', 'shape'):
                    key = case+'_'+method
                    effect = d['comparisons'][key+'_minus_center']
                    rows.append(dict(panel=panel, metric=metric, observation=case, model=method,
                                     unit='mm2' if metric.endswith('mse') else 'mm',
                                     scenes=d['scenes'], routes=d['routes'], n=d['support'], possible=d['possible'],
                                     raw=d['means']['center']*scale, corrected=d['means'][key]*scale,
                                     delta=effect['difference']*scale, lo=effect['ci95'][0]*scale,
                                     hi=effect['ci95'][1]*scale))
    return rows


def draw(root):
    rows = observations(root)
    fig, axes = plt.subplots(2, 3, figsize=(7.3, 5.3), sharex='row', sharey=True)
    fig.subplots_adjust(left=.143, right=.978, top=.821, bottom=.168, hspace=.83, wspace=.14)
    for j, (panel, text) in enumerate(PANELS.items()):
        for i, metric in enumerate(('expert50', 'prefix50')):
            ax = axes[i, j]
            ax.grid(False)
            ax.grid(True, axis='x')
            ax.set_yticks(list(range(5)), list(CASES.values()))
            ax.set_ylim(4.45, -.5)
            ax.set_xlim(*((-.99, .36) if i == 0 else (-3.36, .53)))
            ax.set_xticks([-.9, -.6, -.3, 0., .3] if i == 0 else [-3., -2., -1., 0.])
            ax.axvline(0., color=INK, linewidth=.9, ls='--')
            heading(ax, 'ABCDEF'[3*i+j], text)
            for method, (label, color, marker, dy) in METHODS.items():
                sample = [r for r in rows if (r['panel'], r['metric'], r['model']) == (panel, metric, method)]
                assert [r['observation'] for r in sample] == list(CASES)
                x = [r['delta'] for r in sample]
                err = [[r['delta']-r['lo'] for r in sample], [r['hi']-r['delta'] for r in sample]]
                ax.errorbar(x, [k+dy for k in range(5)], xerr=err, fmt=marker, lw=1.25, ms=4.2, capsize=2.,
                            mfc=color, mec='white', mew=.65, color=color, label=label, zorder=3)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.76, .996), ncol=2)
    fig.text(.02, .94, 'Expert path error    Δ mm', color=INK, weight='bold', fontsize=10.4)
    fig.text(.02, .489, 'Handoff error    Δ mm', color=INK, weight='bold', fontsize=10.4)
    fig.text(.022, .061, 'Change from the raw path over 0.5 m. Lower is better. Bars show paired 95% scene intervals.', color=MUTED, fontsize=8.3)
    fig.text(.022, .022, 'G2 repeats the same routes with two generation seeds. Only the correction model sees perturbed poses.', color=MUTED, fontsize=8.3)
    write(fig, root/'exhibits/figures', 'fig_pose', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    draw(parser.parse_args().root)
