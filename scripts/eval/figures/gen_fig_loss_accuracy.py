"""Matched changes in marginal log loss and exact partition accuracy on public FGR2R."""
import argparse
from pathlib import Path

from .style import BLUE, GREEN, INK, MUTED, ORANGE, PINK, data, heading, plt, write

ORDER = {'lora': ('MiniLM LoRA', BLUE), 'full': ('MiniLM full', BLUE), 'stack': ('Logit combination', GREEN),
         'duration': ('Duration', ORANGE), 'pair': ('Paired cuts', PINK)}


def records(root):
    rows = []
    for name in ('test', 'val_seen', 'held'):
        m = data(root/'checks'/'gap_loss'/f'{name}.json')
        p = data(root/'previous'/name/'summary.json')['main']
        control = p['methods']['context']
        if p['n'] != m['n'] or control['correct'] != m['methods']['context']['correct']:
            raise ValueError('Mismatched baseline')
        for k in ORDER:
            pair = k+'_minus_context'
            if k in ('duration', 'pair'):
                scores = p['methods'][k]
                comp = p['differences'][pair]
                logloss = comp['gap_bce']
                exact = comp
            else:
                scores = m['methods'][k]
                comp = m['contrasts'][pair]
                logloss, exact = comp['bce'], comp['complete']
            if scores['correct']-control['correct'] != comp['gained']-comp['lost']:
                raise ValueError('Inconsistent paired outcomes')
            rows.append(dict(panel=name, method=k, scenes=p['scenes'], routes=p['routes'], n=p['n'],
                             control_correct=control['correct'], control_bce=control['gap_bce'],
                             correct=scores['correct'], gained=comp['gained'], lost=comp['lost'],
                             delta=exact['delta'], delta_low=exact['ci95'][0], delta_high=exact['ci95'][1],
                             marginal_bce=scores['gap_bce'], joint_nll_per_gap=scores.get('joint_per_gap', scores['gap_bce']),
                             bce_delta=logloss['delta'], bce_low=logloss['ci95'][0], bce_high=logloss['ci95'][1]))
    return rows


def plot(root):
    rows = records(root)
    main = [r for r in rows if r['panel'] == 'test']
    fig, axes = plt.subplots(1, 2, figsize=(7.55, 3.67))
    fig.subplots_adjust(left=.17, right=.98, bottom=.263, top=.76, wspace=.18)
    for ax, letter, title, xlabel, mult, fields in [
            (axes[0], 'a', 'Lower loss to the left', 'Gap BCE change (10⁻³ nats)', 1000., ('bce_delta', 'bce_low', 'bce_high')),
            (axes[1], 'b', 'More correct to the right', 'Exact accuracy change (pp)', 100., ('delta', 'delta_low', 'delta_high'))]:
        heading(ax, letter, title)
        ax.grid(False)
        ax.grid(axis='x')
        ax.axvline(0., color=INK, lw=.92)
        labels = []
        for i, row in enumerate(main):
            name, c = ORDER[row['method']]
            d, lo, hi = [mult*row[k] for k in fields]
            ax.errorbar(d, i, xerr=[[d-lo], [hi-d]], marker='o', color=c, capsize=2.6, lw=1.5, ms=4.7)
            labels.append(name if letter == 'a' else '')
        ax.set_ylim(len(labels)-.45, -.55)
        ax.set_yticks(range(len(labels)), labels=labels)
        ax.margins(x=.10)
        ax.set_xlabel(xlabel)
    first = main[0]
    fig.text(.041, .922, 'Public FGR2R text test', size=11., weight='bold')
    fig.text(.975, .922, f"{first['n']:,} instructions   ·   {first['scenes']} scenes", ha='right', color=MUTED, size=8.4)
    fig.text(.041, .087, f"Paired differences from BiGRU ({first['control_correct']:,} correct, gap BCE {first['control_bce']:.5f}). "
             "Whiskers show 95% scene bootstrap intervals.", color=MUTED, size=8.)
    fig.text(.041, .036, 'Six segments maximum. All losses use marginal probabilities, including those from the two conditional models.',
             color=MUTED, size=8.)
    write(fig, root/'exhibits'/'figures', 'fig_gap_differences', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    plot(parser.parse_args().root)
