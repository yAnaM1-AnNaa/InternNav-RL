"""Shared publication settings and small source-table helpers."""
import csv
import json
from pathlib import Path

import matplotlib as mpl

mpl.use('Agg')
import matplotlib.pyplot as plt

INK = '#192F40'
MUTED = '#496373'
BLUE = '#0072B2'
ORANGE = '#D55E00'
GREEN = '#009E73'
PINK = '#CC79A7'
GOLD = '#E69F00'
SKY = '#56B4E9'
PALETTE = (BLUE, ORANGE, GREEN, PINK, GOLD, SKY)
mpl.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9.4, 'axes.titlesize': 10.6, 'axes.titleweight': 'bold',
    'axes.labelsize': 9., 'xtick.labelsize': 8.4, 'ytick.labelsize': 8.4, 'legend.fontsize': 8.,
    'legend.frameon': False, 'figure.dpi': 120, 'savefig.dpi': 300, 'savefig.facecolor': 'white',
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False,
    'axes.grid': True, 'axes.axisbelow': True, 'axes.grid.axis': 'y', 'grid.color': '#DCE4E9',
    'grid.linewidth': .65, 'axes.edgecolor': '#9DABB4', 'axes.labelcolor': INK, 'text.color': INK,
    'xtick.color': MUTED, 'ytick.color': MUTED, 'xtick.major.size': 2.5, 'ytick.major.size': 0.,
    'lines.linewidth': 1.9, 'lines.markersize': 4.2, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'pdf.compression': 7, 'svg.hashsalt': 'dualvln-r4',
})


def data(file):
    return json.loads(Path(file).read_bytes())


def table(file, rows):
    if not rows:
        raise ValueError('Empty chart dataset')
    with Path(file).open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def heading(ax, letter, label):
    ax.set_title(f'{letter}   {label}', loc='left', pad=10)


def write(fig, out, stem, rows):
    out.mkdir(exist_ok=True, parents=True)
    table(out/(stem+'.csv'), rows)
    fig.savefig(out/(stem+'.pdf'), metadata={'Creator': 'InternNav experiment archive',
                                             'CreationDate': None, 'ModDate': None})
    fig.savefig(out/(stem+'.png'), dpi=300)
    fig.savefig(out/(stem+'.svg'), metadata={'Date': None})
    if (out.parent.parent/'previews').is_dir():
        fig.savefig(out.parent.parent/'previews'/(stem+'.png'), dpi=145)
    plt.close(fig)
    print('FIGURE', stem, len(rows))
