"""Paired navigation and early termination effects at the original scene-level estimand."""
import argparse
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

from .gen_fig_transfer import interval, zero_axis
from .style import BLUE, GREEN, INK, MUTED, ORANGE, data, heading, plt, write

NAMES = ('bounded', 'coverage_start')
LABELS = ('Bounded', 'Coverage + start')
COLORS = (BLUE, ORANGE)
MARKS = ('o', 'D')
SCORES = (
    ('success', 'Success'), ('spl', 'SPL'), ('ndtw', 'nDTW'), ('sdtw', 'sDTW'), ('strict_1m', 'Stop < 1 m'),
    ('oracle_success', 'Visited goal'), ('missed_stop', 'Missed stop'), ('false_stop', 'False stop'),
    ('blocked', 'Blocked'), ('timeout', 'Timeout'),
)
GATES = (
    ('spin', '24 turns'), ('distance_near', 'Distance, near'), ('distance_gain', 'Distance, gain'),
    ('history_near', 'History, near'), ('history_fixed', 'History, fixed gain'), ('history_gain', 'History, gain'),
)


def policy_key(fig, x=.5):
    handles = [Line2D([0], [0], marker=m, color=c, label=n, ms=5.1, lw=0)
               for m, c, n in zip(MARKS, COLORS, LABELS)]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(x, 1.), ncol=2,
               handletextpad=.28, columnspacing=1.2)


def axis_ticks(ax, labels, desc):
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(axis='y', labelsize=8.1)
    ax.set_xlabel(desc, labelpad=6)
    zero_axis(ax, len(labels))


def sample_text(report):
    count = report['episodes']
    return f"{report['routes']:,} routes, {count:,} instructions and {report['scenes']} scenes"


def navigation(root, out, n):
    file = root/'scores'/f'held_{n}'/'summary.json'
    result = data(file)['reports']['main']
    a, b = (result['arms'][k] for k in NAMES)
    contrast = result['paired'][NAMES[1]]
    scenes = sorted(result['scene_sizes'], key=lambda k: -result['scene_sizes'][k])
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.3, 4.6))
    fig.subplots_adjust(left=.179, right=.967, top=.815, bottom=.253, wspace=.57)
    policy_key(fig, .33)
    categories, rows = [], []
    for i, scene in enumerate(scenes):
        count = result['scene_sizes'][scene]//n
        categories.append(f'{scene}  ({count})')
        x, y = [q['by_scene'][scene]['success']*100 for q in (a, b)]
        rows.append(dict(panel='scene', field=scene, routes=count, bounded=x, coverage_start=y, delta=y-x,
                         lower=None, upper=None, leave_out=100*result['leave_one_scene_out'][scene]['success']))
        left.plot([x, y], [i-.085, i+.085], color='#91A6AF', lw=1.6, zorder=1)
        for j, value in enumerate((x, y)):
            left.plot(value, i+(2*j-1)*.085, marker=MARKS[j], c=COLORS[j], ms=4.4, mec='white', mew=.45, ls='none')
    axis_ticks(left, categories, 'Success rate (%)')
    upper = max(v[k] for v in rows for k in NAMES)
    left.set_xlim(-2, 20*np.ceil((upper+1)/20)+1)
    left.set_xticks(np.arange(0, min(101, left.get_xlim()[1]), 20))
    if upper > 98:
        left.set_xlim(-2, 103)
    heading(left, 'A', 'Scene and route count')
    axis_ticks(right, [s for k, s in SCORES], 'Coverage + start minus bounded (pp)')
    limits = []
    for i, (k, label) in enumerate(SCORES):
        low, high = np.array(contrast['ci95'][k])*100
        value = contrast['difference'][k]*100
        interval(right, i, value, low, high, GREEN if not i else INK, 's' if not i else 'o', None)
        limits += [abs(low), abs(high)]
        rows.append(dict(panel='aggregate', field=k, routes=result['routes'], bounded=a['macro'][k]*100,
                         coverage_start=b['macro'][k]*100, delta=value, lower=low, upper=high, leave_out=None))
    bound = 1.09*max(limits)
    right.set_xlim(-bound, bound)
    right.axhspan(-.45, .45, color=GREEN, alpha=.09, lw=0)
    heading(right, 'B', 'Paired changes')
    fig.text(.628, .932, f"{contrast['gained']} gains  /  {contrast['lost']} losses",
             color=INK, weight='bold', size=8.4)
    fig.text(.024, .085, f"{sample_text(result)}. Each scene has equal weight after averaging phrasings by route.",
             color=INK, size=8.1)
    fig.text(.024, .033, 'Intervals use 10,000 paired scene resamples. Lower is better for the last four outcomes. The green row is primary.',
             color=MUTED, size=8.)
    write(fig, out, 'fig_navigation', rows)


def stopping(root, out, n):
    folder = root/'scores'
    early = data(folder/f'early_stop_held_{n}'/'summary.json')
    nav = data(folder/f'held_{n}'/'summary.json')
    if nav['component_sha256']['held'] != early['sha256']:
        raise ValueError('Different underlying navigation records')
    main = nav['reports']['main']
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.93), sharey=True)
    fig.subplots_adjust(left=.199, right=.97, top=.771, bottom=.275, wspace=.186)
    policy_key(fig)
    for j, (ax, field, label) in enumerate(zip(axes, ('success', 'false_stop'), ('Success', 'False stop'))):
        axis_ticks(ax, [q for _, q in GATES], 'Change from original policy (pp)')
        heading(ax, 'AB'[j], label)
        for i, (item, name) in enumerate(GATES):
            for m, tag in enumerate(NAMES):
                result = early['reports'][tag]['main']
                if result['original']['successes'] != main['arms'][tag]['successes']:
                    raise ValueError('Inconsistent denominator')
                gate = result['methods'][item]
                diff = gate['paired']
                low, high = 100*np.array(diff['ci95'][field])
                value = 100*diff['difference'][field]
                interval(ax, i+.118*(2*m-1), value, low, high, COLORS[m], MARKS[m], None)
                rows.append(dict(field=field, intervention=item, policy=tag, episodes=result['episodes'],
                                 calls=gate['calls'], changed=gate['changed'], wins=gate['wins'], losses=gate['losses'],
                                 base=100*result['original']['macro'][field], trial=100*gate['macro'][field],
                                 change=value, lower=low, upper=high))
        ax.axhspan(len(GATES)-1.42, len(GATES)-.58, fc=GREEN, lw=0, alpha=.09)
        ax.margins(x=.09)
    fig.text(.036, .102, f"Reused motion up to each stop. Paired 95% scene intervals. {sample_text(main)}.",
             size=8.1, color=INK)
    fig.text(.036, .046, 'Gain estimates the advantage of stopping over continuing. The last row uses a threshold from the 169 prior routes.',
             size=8., color=MUTED)
    write(fig, out, 'fig_stopping', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--through', type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    dest = args.root/'exhibits'/('figures' if args.through == 3 else 'progress_figures')
    navigation(args.root, dest, args.through)
    stopping(args.root, dest, args.through)
