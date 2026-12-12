"""Generate a local, offline research overview from recorded metrics and rescored logs."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from scripts.eval.collect_vln_reports import interactive
from scripts.eval.rescore_rollouts import layout

DOCS = Path(__file__).resolve().parents[2] / 'docs/dualvln'
METRICS = ('success', 'spl', 'ne_m', 'oracle_success', 'ndtw', 'sdtw', 'strict_1m', 's2')
PAGES = {'landmarks': 'landmark_main', 'ce_limited': 'ce_motion'}
TITLES = {
    'ce_order': '查询顺序 · 首批直达', 'ce_extra_order': '查询顺序 · 复核直达',
    'ce_main': '预填充 · 逐步拆分', 'ce_extra': '预填充 · 复核拆分',
    'ce_answer': '回答后查询 · 逐步拆分', 'ce_extra_answer': '回答后查询 · 复核拆分',
    'ce_memory': '覆盖记忆 · 直达', 'ce_memory_lora': '覆盖记忆 · 逐步拆分',
    'ce_distant': '独立长路线 · 保留起点', 'ce_limited': '1° 方向约束',
    'ce_track': '像素路点 · 双块跟踪', 'ce_outline': '起点清单 · 逐步或重写',
    'ce_ground': '分段执行 · 原文监督清单', 'ce_context': '分段执行 · 保留语境', 'ce_contact': '受阻脱困 · 首批',
    'ce_extra_contact': '受阻脱困 · 复核', 'ce_contact_cmp': '脱困时改用清单 · 首批',
    'ce_extra_contact_cmp': '脱困时改用清单 · 复核',
    'ce_order_lora': '查询顺序 · 逐步拆分', 'ce_extra_order_lora': '查询顺序 · 复核拆分',
    'ce_order_sentence': '查询顺序 · 按句拆分', 'ce_blind': '原地与直走控制',
    'gs_main': 'Habitat-GS · 度量指令', 'landmarks': '短路线 · 成对目标',
}


def compact(report, source=None):
    """Only export the matched aggregate. No model or image locations."""
    ref = report['reference']
    metrics = [k for k in METRICS if k in report['scores'][ref]['macro']]
    if report['scores'][ref]['config']['dataset'] == 'landmarks' and 'strict_1m' in metrics:
        metrics.remove('strict_1m')
    paired = report['paired']
    groups = {}
    if source is not None and interactive(source) != report:
        raise ValueError('Disagreement between logged results and published aggregate')
    for arm in (ref, *paired):
        score = report['scores'][arm]
        macro = {m: score['macro'][m] for m in metrics}
        entry = dict(macro=macro, correct=score['successes'],
                     order=score['config'].get('switches', {}).get('QUERY_ORDER'))
        if arm != ref:
            row = paired[arm]
            entry.update(gained=row['gained'], lost=row['lost'])
            entry['ci'] = {m: row[m]['ci95'] for m in metrics}
            for m in metrics:
                delta = macro[m] - report['scores'][ref]['macro'][m]
                if not math.isclose(delta, row[m]['delta'], abs_tol=1e-9):
                    raise ValueError('Incorrect paired comparison')
        if source is not None:
            scenes = source['arms'][arm]['by_scene']
            if set(scenes) != set(report['scene_sizes']):
                raise ValueError('Missing scene-level measurements')
            entry['scenes'] = {k: {m: scenes[k][m] for m in metrics} for k in scenes}
            for m in metrics:
                mean = sum(row[m] for row in scenes.values())/len(scenes)
                if not math.isclose(mean, macro[m], abs_tol=1e-9):
                    raise ValueError('Scene values do not reproduce the macro average')
        groups[arm] = entry
    return dict(ref=ref, arms=groups, sizes=report['scene_sizes'], metrics=metrics,
                episodes=report['episodes'], dataset=report['scores'][ref]['config']['dataset'],
                bootstrap=report['bootstrap'], sample=report.get('uid_sha256'))


def comparisons(plan, records, root, summary_only=False):
    result = {}
    groups = plan['rollouts']
    targets, _ = layout(groups)
    names = [k for k in TITLES if k in groups] + [k for k in groups if k not in TITLES]
    for name in names:
        spec = groups[name]
        for suffix, desc in (('', ''), ('_long', ' / ≥10 m'), ('_stops', ' / 提前停')):
            key = name + suffix
            if key not in targets:
                continue
            report = records['interactive'][key]
            if not suffix and (report['reference'] != spec['reference'] or
                               set(report['scores']) != set(spec['arms']) or
                               (report['episodes'], report['scenes']) != (spec['episodes'], spec['scenes']) or
                               (spec.get('uid_sha256') and spec['uid_sha256'] != report.get('uid_sha256'))):
                raise ValueError(f'Invalid cohort for {key}')
            if suffix == '_long' and report.get('min_start_m') != 10:
                raise ValueError('Expected 10 m subgroup')
            source = None
            if not summary_only:
                rel = targets[key] + '.json'
                body = (root/rel).read_bytes()
                if hashlib.sha256(body).hexdigest() != records['source_sha256']['round3/' + rel]:
                    raise ValueError(f'Checksum mismatch for {rel}')
                source = json.loads(body)
            row = compact(report, source)
            row.update(title=TITLES.get(name, name) + desc, trial=name, subset=suffix)
            page = PAGES.get(name, name) + '.html'
            if not summary_only and suffix != '_stops' and (root/page).is_file():
                row['replay'] = page
            result[key] = row
    if not result or set(result) != set(targets):
        raise ValueError('Incomplete navigation summary')
    return result


def offline_checks(records):
    tasks, memory, motion = [], [], []
    for tag in ('g2', 'g3'):
        f = records['full_route'][tag]['fidelity']
        tasks.append(dict(tag=tag.upper(), n=f['episodes'], routes=f['routes'],
                          base=f['route_macro']['sentence']['exact_route'],
                          score=f['route_macro']['lora']['exact_route'],
                          ci=f['lora_minus_sentence']['exact_route']['ci95']))
        r = records['old_observations']['start_views'][tag]['coverage_start']['age64/nominal']
        memory.append(dict(tag=tag.upper(), n=r['probes'], routes=r['routes'], base=r['bounded'],
                           score=r['coverage_start'], ci=r['ci95']))
    # Keep the 793 development frames out of the held-out action totals.
    for name in ('main', 'held', 'r314'):
        item = records['exported_commands'][name]
        c = item['counts']
        p = item['summary']['prefix_m']
        expert = item['summary']['expert_m']['comparisons']['block_minus_center']
        motion.append(dict(tag=name, frames=c['frames'], edits=c['block_edited'],
                           changed=c['block_block_change'], n=p['n'], base=p['means']['center'],
                           score=p['means']['block'], ci=p['comparisons']['block_minus_center']['ci95'],
                           expert=expert['difference']))
    return dict(tasks=tasks, memory=memory, motion=motion)


def build(root, manifest, report_path, *, summary_only=False):
    plan = json.loads(manifest.read_bytes())
    records = json.loads(report_path.read_bytes())
    groups = comparisons(plan, records, root, summary_only)
    data = dict(groups=groups, replay=offline_checks(records), summary=summary_only)
    if not summary_only:
        data['subtasks'] = (root/'subtasks.html').is_file()
        data['weights'] = {}
        for name in ('full.pt', 'outline.pt', 'source_outline.pt', 'boundary.json'):
            if (root/name).is_file():
                digest = hashlib.sha256((root/name).read_bytes()).hexdigest()
                if digest != records['weight_sha256'].get('round3/' + name):
                    raise ValueError(f'Incorrect model weights for {name}')
                data['weights'][name] = digest
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    payload = payload.replace('&', r'\u0026').replace('<', r'\u003c').replace('>', r'\u003e')
    page = Path(__file__).with_name('review_index.html').read_text(encoding='utf8')
    if page.count('__REVIEW_DATA__') != 1:
        raise ValueError('Expected one embedded dataset')
    root.mkdir(exist_ok=True, parents=True)
    (root/'index.html').write_text(page.replace('__REVIEW_DATA__', payload), encoding='utf8')
    print(len(groups), 'comparisons,', len({v.get('replay') for v in groups.values()}-{None}), 'review files')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results/dualvln/round3'))
    parser.add_argument('--manifest', type=Path, default=DOCS/'report_sources.json')
    parser.add_argument('--report', type=Path, default=DOCS/'recorded_results.json')
    parser.add_argument('--summary-only', action='store_true', help='Use only the two committed aggregate files')
    args = parser.parse_args()
    build(args.root, args.manifest, args.report, summary_only=args.summary_only)
