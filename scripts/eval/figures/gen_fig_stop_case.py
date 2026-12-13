"""Show how equal progress can lead to different STOP labels. Private dataset images only."""
import argparse
from hashlib import sha256
from pathlib import Path

from PIL import Image

from .style import BLUE, GREEN, INK, MUTED, ORANGE, data, plt, write
from scripts.eval.export_navigation_viewer import checked, replay_checks, stop_marker


def plot(root):
    scores = root/'scores'
    source = root/'nav/held'
    review = data(scores/'stopping_held_3/summary.json')['review']
    uid = review['10']['examples'][0]
    if uid != 'TbHJrupSAjP/93':
        raise ValueError('The case is the first fixed review example where only the baseline succeeded')
    meta = data(scores/'joint_held_3/summary.json')
    if meta['sha256'] != data(scores/'held_3/summary.json')['component_sha256']['held']:
        raise ValueError('Unmatched panels')
    replay = replay_checks(scores, 'held_3', meta['sha256'], meta['policy'], 'joint_')
    modes = ('bounded', 'coverage_start')
    logs, stops, rows = [], [], []
    for mode in modes:
        record = data(source/mode/(uid+'.json'))
        table = checked(scores/'joint_held_3', 'values', file=mode+'.json', header=meta['reports'][mode])
        mark = stop_marker(table[uid], replay[mode][uid], 'joint', record)
        logs.append(record)
        stops.append(mark)
        for i, distance in enumerate(record['distances']):
            event = record['events'][i] if i < len(record['events']) else None
            photo = event.get('rgb') if event else None
            code = sha256((source/mode/uid/photo).read_bytes()).hexdigest() if photo else ''
            rows.append(dict(uid=uid, mode=mode, index=i, distance_m=distance, reached=int(distance < 3.),
                             action=event['action'] if event else 'timeout', joint_stop=int(i == mark['cut']),
                             jpeg_sha256=code))
    if (logs[0]['task'] != logs[1]['task'] or logs[0]['stats']['status'] != 'done'
            or logs[1]['stats']['status'] != 'timeout' or stops[1]['stopReason'] != 'spin'
            or not stops[1]['gated'] or stops[0]['cut'] is not None):
        raise ValueError('Example changed')
    fig = plt.figure(figsize=(7.6, 4.07))
    for i, (j, t, label) in enumerate(((0, 0, 'Start'), (0, 47, 'Baseline stops'), (1, 48, 'Coverage turns'))):
        image = source/modes[j]/uid/logs[j]['events'][t]['rgb']
        ax = fig.add_axes([.025+.321*i, .529, .307, .424])
        with Image.open(image) as frame:
            ax.imshow(frame)
        ax.axis('off')
        ax.text(.5, -.047, f'{label}  ·  {t}', color=(INK, BLUE, ORANGE)[i], fontsize=9.7, weight='bold',
                va='top', ha='center', transform=ax.transAxes)
    ax = fig.add_axes([.094, .128, .864, .287])
    ax.set_xlim(-1., 122.)
    ax.set_ylim(0., 6.3)
    ax.set_xticks([0, 20, 40, 60, 80, 100, 120])
    ax.set_yticks([0, 1.5, 3, 4.5, 6])
    ax.axhspan(0., 3., color=GREEN, alpha=.085, zorder=0)
    ax.axhline(3., ls=':', lw=1.05, color=GREEN, zorder=1)
    for log, color, style, label in zip(logs, (BLUE, ORANGE), ('-', '--'), ('Baseline', 'Coverage'), strict=True):
        ax.plot(log['distances'], color=color, ls=style, lw=1.8, label=label)
    x = stops[1]['cut']
    end = len(logs[0]['distances'])-1
    ax.scatter([end], [logs[0]['distances'][-1]], s=33, color=BLUE, edgecolors='white', linewidth=.7, zorder=4)
    ax.scatter([x], [logs[1]['distances'][x]], s=44, marker='D', color=ORANGE, edgecolors='white', zorder=4)
    ax.scatter([120], [logs[1]['distances'][-1]], s=32, marker='s', color=ORANGE, edgecolors='white', zorder=4)
    ax.annotate(f'Joint rule would stop at {x}', xy=(x, logs[1]['distances'][x]+.19), xytext=(65., 3.65),
                va='center', color=INK, fontsize=8.6, arrowprops=dict(arrowstyle='-', color=MUTED, lw=.9))
    ax.text(118., 1.42, 'Timeout', ha='right', fontsize=8.6, color=INK)
    ax.text(4., .41, 'Within 3 m', color='#006548', fontsize=8.5)
    ax.set_xlabel('Decision index', labelpad=3)
    ax.set_ylabel('Distance (m)', labelpad=3)
    ax.legend(loc='upper right', ncol=2, frameon=False, handlelength=2, columnspacing=1.4, borderaxespad=.1)
    write(fig, root/'exhibits/figures', 'fig_stop_case', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    plot(parser.parse_args().root)
