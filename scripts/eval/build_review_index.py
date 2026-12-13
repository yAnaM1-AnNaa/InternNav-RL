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


def audit_tables(records):
    """Small, explicitly labelled contrasts. Keep each unit and cohort visible."""
    extra = records['additional']
    output = []

    def table(title, note, cols, rows):
        if not rows or any(len(r) != len(cols) for r in rows):
            raise ValueError('Empty or incomplete comparison')
        output.append(dict(title=title, note=note, columns=cols, rows=rows))

    def pct(v):
        return f'{100*v:.2f}%'

    def diff(item, scale=100, key='delta'):
        low, high = item['ci95']
        return f"{scale*item[key]:+.2f} [{scale*low:+.2f}, {scale*high:+.2f}]"

    rows = []
    for i, group in enumerate(extra['source_retention']['test'], 2):
        pair = group['paired']['trained_attach_minus_lexical_attach']['source_exact']
        counts = group['counts']
        rows.append([f'G{i}', group['instructions'], pct(group['route_macro']['lexical_attach']['source_exact']),
                     pct(group['route_macro']['trained_attach']['source_exact']), diff(pair),
                     f"{counts['outline']['end_lost']} → {counts['trained']['end_lost']} / {counts['trained']['end_present']}"])
    table('原文拆分', '保持原文的派生参考。比较文本分类器和原文监督 LoRA 辅助切分，均保留终点动词。最后一列单独检查原始生成清单，未做原文回填。',
          ['组别', '指令', '文本完全匹配', '辅助完全匹配', '百分点差 [95% 区间]', '终点词遗漏，旧 → 新'], rows)
    if 'fgr_compare' in extra and 'transfer' in extra:
        rows = []
        for label, source, base, guided in (
                ('冻结迁移', 'transfer', 'lexical_attach', 'source_attach'),
                ('同口径训练后', 'fgr_compare', 'large_attach', 'large_guided')):
            group = extra[source]['held']
            score = group['route_macro']
            delta = group['paired'][guided + '_minus_' + base]['complete']
            rows.append([label, group['routes'], group['instructions'], pct(score[base]['complete']),
                         pct(score[guided]['complete']), diff(delta), pct(score[guided]['boundary_f1'])])
        table('FGR2R 原始子句', '同一批预留路线，每条三种说法。两组都对终点动词做相同修正。第二组在看到迁移结果后用训练分区重新拟合文本分类器。两组使用相同的原文清单 LoRA。评价只涉及拆分。',
              ['对照', '路线', '指令', '文本完全匹配', '辅助完全匹配', '差值与 95% 区间，百分点', '辅助边界 F1'], rows)
    if 'drift' in extra:
        rows = []
        for label, metric in [('远期覆盖', 'age64/nominal'), ('全历史覆盖', 'age1/nominal'), ('远期灰度误差', 'age64/l1')]:
            for i, group in enumerate(extra['drift']['groups'], 2):
                row = group[metric]
                display = '{:.4f}'.format if metric.endswith('l1') else pct
                rows.append([f'G{i} · {label}', row['probes'], *[display(row['means'][key]) for key in
                              ('bounded', 'exact', 'drift2', 'drift5', 'appearance')]])
        table('记忆与里程误差', '远期指至少 64 帧以前。位置覆盖率越高越好，灰度误差越小越好。每米累积角度误差，取正负方向的平均。无位姿时仅用外观选择。评分使用原始位姿。',
              ['组别', '查询', '原记忆', '保留起点', '±2° / m', '±5° / m', '无位姿'], rows)
    rows = []
    for label, group in zip(('7 / 42', '5 / 314', '7 / 314'), extra['handoff_windows']['groups'], strict=True):
        stats = group['summary']
        row = [label, group['counts']['matched']]
        for metric in ('seam_t', 'seam_next', 'seam_last'):
            row.append(f"{1000*stats[metric]['paired']['now_minus_center']['difference']:+.2f}")
        for metric in ('seam_mean', 'expert_mean'):
            row.append(diff(stats[metric]['paired']['now_minus_late'], 1000, 'difference'))
        rows.append(row)
    table('路点交接', '单位为 mm，越低越好。前三项为换计划时立刻修正相对未平滑中心的交接距离差。最后两项与推迟一帧修正比较。两种干预都只修改一帧。',
          ['场景 / 种子', '窗口', '当帧', '随后第 1 帧', '第 2 帧', '三次平均差 [95% 区间]', '专家差 [95% 区间]'], rows)
    item = extra['gs_instruction_controls']['all']
    rows = []
    for key, name in [('correct', '正确文本'), ('other', '同场景其他文本'), ('mirror', '左右转对换'), ('side', '起始朝向 ±90°')]:
        v = item['macro'][key]
        rows.append([name, pct(v['success']), pct(v['strict_1m']), f"{v['spl']:.3f}", pct(v['oracle_success']),
                     f"{v['ne_m']:.2f}"])
    table('无图像控制', f"Habitat-GS 的 {item['starts']} 个起点。穷举同场景的 {item['pairs']:,} 种指令错配。"
          "只使用米数和转向规则。转动起始朝向后，文字原先假定的起步方向已改变。",
          ['条件', '3 m 成功', '1 m 成功', 'SPL', '曾到达', '终点距离，m'], rows)
    return output


def build(root, manifest, report_path, *, summary_only=False):
    plan = json.loads(manifest.read_bytes())
    records = json.loads(report_path.read_bytes())
    groups = comparisons(plan, records, root, summary_only)
    data = dict(groups=groups, replay=offline_checks(records), diagnostics=audit_tables(records), summary=summary_only)
    if not summary_only:
        data['subtasks'] = (root/'subtasks.html').is_file()
        data['split_lab'] = (root/'split_lab.html').is_file()
        data['weights'] = {}
        for name in ('full.pt', 'outline.pt', 'source_outline.pt', 'boundary.json',
                     'fgr_split/small.json', 'fgr_split/large.json'):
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
