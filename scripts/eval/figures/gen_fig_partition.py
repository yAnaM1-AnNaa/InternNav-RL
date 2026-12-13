"""Explain the disjoint components of the primary adapter's loss difference by held scene."""
import argparse
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from scripts.eval.check_outline_tables import aggregate, contribution, read, verify_metrics
from .style import BLUE, GREEN, INK, MUTED, ORANGE, heading, plt, write


def summarize(root):
    folder = root/'tables/outlines'
    rows = read(folder/'instructions.csv')
    metrics, cases = aggregate(rows)
    verify_metrics(metrics, read(folder/'metrics.csv'))
    verify_metrics(cases, read(folder/'outcomes.csv'))
    selected = {m: {r['uid']: r for r in rows if r['model'] == m} for m in ('reference', 'seed42_e2')}
    ref, new = selected.values()
    values = []
    for s in ['All scenes', *sorted({x['scene'] for x in ref.values()})]:
        uids = [k for k, v in ref.items() if s == 'All scenes' or v['scene'] == s]
        old, fit = [np.sum([contribution(t[k]) for k in uids], axis=0) for t in (ref, new)]
        d = (fit[:, 0]-old[:, 0])/old[0, 1]
        if not np.isclose(d[1:4].sum(), d[0], rtol=0, atol=1e-12):
            raise ValueError('Total change not conserved')
        values.append(dict(scene=s, scored=int(old[2, 1]), tokens=int(old[0, 1]), n=len(uids),
                           delimiter=d[1], eos=d[2], other=d[3], total=d[0],
                           old_exact=int(old[6, 0]), new_exact=int(fit[6, 0]),
                           pp=(fit[6, 0]-old[6, 0])*100/len(uids)))
    return values


def plot(root):
    records = summarize(root)
    values = records[:1]+sorted(records[1:], key=lambda x: -x['n'])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.55, 3.72), gridspec_kw={'width_ratios': [1.58, 1.]})
    fig.subplots_adjust(left=.204, right=.939, top=.795, bottom=.16, wspace=.19)
    y = np.arange(len(values))
    for a in (ax, bx):
        a.grid(False)
        a.grid(axis='x')
        a.axhspan(-.57, .57, facecolor='#E9F2F6', zorder=0)
        a.set_ylim(len(y)-.45, -.6)
        a.set_yticks(y)
    for i, r in enumerate(values):
        ax.barh(i, r['delimiter'], color=BLUE, height=.56, lw=0)
        ax.barh(i, r['other']+r['eos'], color=ORANGE, height=.56, lw=0)
        ax.plot(r['total'], i, 'D', color=INK, mec='white', mew=.72, ms=5.9)
        bx.barh(i, r['pp'], height=.56, color=GREEN, lw=0)
        bx.text(r['pp']+1.0, i, f"{r['pp']:+.1f}", ha='left', va='center', size=8.3,
                weight='bold' if not i else 'normal')
    ax.axvline(0, color=INK, lw=.75)
    ax.set_xticks([-.06, -.04, -.02, 0, .02], ['−.06', '−.04', '−.02', '0', '+.02'])
    ax.set_xlim(-.065, .023)
    ax.set_xlabel('Change in nats per answer token')
    ax.set_yticks(y, labels=[f"{r['scene'][:6] if i else 'All'}   ({r['n']:,})" for i, r in enumerate(values)])
    ax.get_yticklabels()[0].set_weight('bold')
    bx.set(xticks=[0, 10, 20, 30], xlim=(0, 43), xlabel='Percentage point change')
    bx.set_yticklabels([])
    heading(ax, 'a', 'Where loss changed')
    heading(bx, 'b', 'Exact outlines')
    fig.legend(handles=[Patch(color=BLUE, label='Segment delimiters'), Patch(color=ORANGE, label='Other tokens incl. EOS'),
                        Line2D([], [], lw=0, marker='D', ms=4.8, color=INK, label='Net loss change'),
                        Patch(color=GREEN, label='Exact accuracy')],
               loc='upper center', ncols=4, bbox_to_anchor=(.503, .997), columnspacing=1.9, handlelength=1.4)
    fig.text(.026, .808, 'Scene (n)', weight='bold', size=9., color=MUTED)
    write(fig, root/'exhibits/figures', 'fig_partition', values)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    plot(parser.parse_args().root)
