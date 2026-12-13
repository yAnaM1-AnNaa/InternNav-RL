"""Additional routes and intervention tests kept outside the primary comparison."""
import csv
import io

from .book import callout, ci, pct, strip, table
from .paths import A, B
from .recorded import one


def interval(row):
    return ci([float(row[k]) for k in ('lower', 'upper')])


def combined(book):
    main, panels = [], {}
    for tag, title in [('held', '预留'), ('extension', '旧路线'), ('all', '全部')]:
        path = f'tables/{tag}_3/metrics.csv'
        data = list(csv.DictReader(io.StringIO(book.read(path).decode())))
        if book.get(f'tables/{tag}_3/audit.json')['csv']['metrics'] != book.sources[path]:
            raise ValueError('Navigation tables changed since independent review')
        r = one(data, sample='main', metric='success')
        panels[tag] = q = book.get(f'scores/{tag}_3/summary.json')['reports']['main']
        if int(r['episodes']) != q['episodes'] or q['routes']*3 != q['episodes']:
            raise ValueError('Missing paired instructions')
        main.append([title, f"{r['routes']} / {q['episodes']:,}",
                     *[q['arms'][arm]['successes'] for arm in (A, B)], f"{r['gained']} / {r['lost']}",
                     f"{float(r['difference'])*100:+.2f} {interval(r)}"])
    if any(panels['all']['arms'][m]['successes'] != sum(panels[t]['arms'][m]['successes']
           for t in ('held', 'extension')) for m in (A, B)):
        raise ValueError('Expected the disjoint union of both panels')
    body = table(['分组', '路线 / 指令', '原成功', '覆盖成功', '新增 / 丢失', '场景差与 95% 区间'],
                 main, high=(0,), cut=(2,))
    body += '''<p>每条指令在两种策略下各执行一遍。先前参与过开发的 169 条路线也重新运行三种说法。
它们引入了第 11 个场景，改变了各场景内部的路线构成。合并的场景差可以落在两个分组场景差之间的区间外。</p>'''
    body += '<h3>完整验证集的回合平均</h3>'
    cells = []
    for key, label in [('success', '成功率'), ('oracle_success', '曾到达'), ('strict_1m', '1 m 内成功'),
                       ('timeout', '超时'), ('spl', 'SPL'), ('ndtw', 'nDTW'), ('sdtw', 'sDTW'), ('ne_m', '终点距离，m')]:
        r = one(data, sample='main', metric=key)
        use_pct = key in ('success', 'oracle_success', 'strict_1m', 'timeout')
        x, y = [float(r[m+'_micro']) for m in (A, B)]
        show = pct if use_pct else lambda v: f'{v:.4f}'
        diff = f'{100*(y-x):+.2f} pp' if use_pct else f'{y-x:+.4f}'
        cells.append([label, show(x), show(y), diff, ci([float(r['lower']), float(r['upper'])],
                                                        100 if use_pct else 1, 2 if use_pct else 4)])
    body += table(['指标', '原记忆', '覆盖', '回合差', '场景差的 95% 区间'], cells, compact=True, high=(0,))
    body += callout('长路线的方向不稳', '起点距目标至少 10 m 的 182 条路线中，覆盖的回合平均低 0.73 个百分点。'
                    '按场景等权，方向翻转为 +2.03 个百分点，区间 [−3.20, +8.39]。')
    body += '''<p class="note">任意剔除一个场景，全部指令的场景等权成功率差在 −2.19 至 −0.79 个百分点之间。
这检验了点估计对单场景的敏感性。场景重抽区间仍跨零。</p>'''
    book.add('complete', '导航　/　补充样本', '全部 613 条路线', '3,678 次交互覆盖全部验证指令',
             '1,839 条指令中，覆盖检索新增 162 次成功，丢失 192 次。完整验证集与预留组有重叠，'
             '主要结论仍用 444 条预留路线。', body,
             'R2R val_unseen　·　两种记忆各 1,839 次　·　表格从轨迹原件和导出数值分别复核')


def recovery(book):
    reports = list(book.get('contact/summary.json').values())
    if ([(s['episodes'], s['triggered']) for s in reports] != [(66, 20), (60, 14)]
            or any(s['tracker_check']['different_actions'] for s in reports)):
        raise ValueError('Unexpected recovery panel')
    body = strip([('发生干预', '34 / 126', '其余 92 条保持原策略'), ('救回失败', '0', '五种方案结果相同'),
                  ('原本能成功', '2 条', '在停车时刻被强制转向')])
    cells = []
    for k, label in [('direct', '保持原策略'), ('restart', '重置后读原文'), ('resume', '旧清单与里程'),
                     ('matched', '新 LoRA 与里程'), ('tagger', '双向 GRU 与里程'), ('tracker', '双向 GRU 与进度')]:
        def total(metric, diagnostics=False):
            if diagnostics:
                return sum(r['after_contact'][k][metric] for r in reports)
            return sum(r['arms'][k].get('recovery', {}).get(metric, 0) for r in reports)

        cells.append([label, *[r['arms'][k]['successes'] for r in reports], total('changed'),
                      total('free', True), total('new_visit', True), f"{total('s2_change'):+d}"])
    body += table(['方法', '成功 / 66', '成功 / 60', '改指令', '前进未撞', '新到达', '额外 S2'],
                  cells, compact=True, high=(0,), cut=(2,))
    body += '''<p>两次前进受阻后，重置局部历史，沿最近转向再转 45°。保持原有 120 步和累计受阻次数。
各分支在相同的 34 个决策点重新观察和执行。后四列汇总两批，前进未撞只看触发后的首次平移尝试。
S2 次数不计额外清单生成。</p>
<h3>为什么脱困没有变成成功</h3>
<ul><li><b>覆盖了正确决定。</b>原策略在两次触发时正要停车。两次都已在 3 m 范围内，
重置后全部超时。其中一次距目标 1.18 m，最后一个决策被用来旋转。</li>
<li><b>进了目标区也没停下。</b>保留原文并重置后，14 条首次平移没有再碰撞，13 条再次碰撞，
7 条未再尝试平移。新到达的两次最终分别受阻在 2.89 m、超时在 0.49 m。</li>
<li><b>进度比较缺少实际差异。</b>两种进度估计在全部 34 份相同的 GRU 切分上选择了相同的指令后缀，
后续动作也全部一致。无法用这些样本区分进度方法。</li></ul>'''
    body += callout('执行建议', '继续使用原控制器。恢复时应保留已经提出的停车决定。该改法来自失败案例，仍需独立验证。')
    book.add('recovery', '子任务拆分　/　受阻恢复', '受阻后重新拆分', '重置让部分路线能再前进，却没救回成功',
             '用两批旧路线检查受阻后应该读整句还是只读未完成的步骤。两种做法都可能打断一次正确停车。',
             body, '探索性比较　·　第一批 20 次、第二批 14 次触发　·　同一触发点的五个分支共享前缀')
