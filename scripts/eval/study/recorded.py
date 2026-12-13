"""Chapters on automatic English segmentation, task-specific adapters and recorded paths."""
from .book import callout, ci, links, pct, strip, table


def one(rows, **wanted):
    found = [row for row in rows if all(row[k] == v for k, v in wanted.items())]
    if len(found) != 1:
        raise ValueError(f'Ambiguous or missing results for {wanted}')
    return found[0]


def text(book):
    transfer = book.rows('language_transfer')
    extra = book.rows('gap_differences')
    metrics = []
    for method, label in [('large', '逻辑回归'), ('local', '局部卷积'), ('frozen', 'MiniLM 输出头'),
                          ('lora', 'MiniLM LoRA'), ('full', 'MiniLM 全量'), ('context', '双向 GRU'),
                          ('stack', '模型组合'), ('duration', '段长条件模型'), ('pair', '切点配对模型')]:
        row = [label]
        for data, n in [('test', 4173), ('held', 1332)]:
            if method in ('stack', 'duration', 'pair'):
                item = one(extra, panel=data, method=method)
                bce = item['marginal_bce']
            else:
                item = one(transfer, dataset=data, model=method)
                bce = item['gap_bce']
            if int(item['n']) != n:
                raise ValueError('Different evaluation sample')
            row.extend([f'{float(bce):.5f}', pct(int(item['correct'])/n)])
            if data == 'test':
                row.insert(1, f"{int(item['correct']):,}")
        metrics.append(row)
    if metrics[3][1] != '3,284' or metrics[5][1] != '3,338' or metrics[7][1] != '3,341':
        raise ValueError('Text benchmark has changed')
    body = table(['切分方法', '公开命中', '公开 BCE ↓', '公开整句 ↑', '预留 BCE ↓', '预留整句 ↑'],
                 metrics, high=(3, 5), cut=(2, 5, 6), compact=True)
    body += book.fig('minilm_loss', '三个随机种子的学习曲线',
                     '同一个 MiniLM 编码器，均训练八轮。全量微调在第 3 轮后继续降低训练损失，开发损失却上升。')
    body += '''<h3>损失最低的模型，也会多切错几条</h3>
<p>相对双向 GRU，模型组合把公开测试的 BCE 降到 0.03073，却少切对 9 条。段长条件模型多切对 3 条，差值区间包含零。通用原文切分建议保留双向 GRU。</p>
<p class="note">训练 10,490 条，开发 402 条。BCE 按词间隔平均。整句要求切点全部相同，超出六段也计入分母。公开测试 4,173 条，预留 1,332 条。'''
    body += '参考边界来自 <a href="https://github.com/YicongHong/Fine-Grained-R2R#data">FGR2R 自动标注</a>。</p>'
    body += links('benchmark', 'learning')
    book.add('transfer', '文本切分　/　公开测试', '切分模型与损失',
             'MiniLM 加入 LoRA 后多切对 368 条',
             'MiniLM LoRA 每次更新 17.45 万个参数。相对只训练输出头，公开测试多命中 480 条、丢失 112 条，'
             '净增 8.82 个百分点，场景配对的 95% 区间为 [7.63, 10.06]。与全量微调的差距仍不确定。',
             body, 'FGR2R　·　1,391 条公开路线，18 个场景　·　完整结果见 benchmark.html')

    formats, selection = book.rows('format'), book.rows('selection')
    body = book.fig('format', '对同一句英文做格式干预',
                    '固定指令的实词和切点。模型可在训练中见到格式变化，测试保留相同的 4,173 条指令。')
    comparison = []
    for fmt, label in [('clean', '保留原文'), ('lower', '全小写'), ('unmarked', '移除标点'), ('plain', '去标点并小写')]:
        base, aug = [one(formats, format=fmt, method=m) for m in ('context', 'augment')]
        comparison.append([label, f"{float(base['gap_bce']):.5f}", pct(float(base['percent'])/100),
                           f"{float(aug['gap_bce']):.5f}", pct(float(aug['percent'])/100),
                           f"{int(aug['exact'])-int(base['exact']):+,}"])
    body += table(['英文输入', '原模型 BCE', '原模型整句', '增强 BCE', '增强整句', '多命中'],
                  comparison, high=(3,))
    body += '<h3>提高接收门槛会留下多少可用指令？</h3>'
    body += '''<p>在开发集上校准默认增强模型。门槛为 0.90 时，只保留通过命令检查且整句置信度达到门槛的输出。
最后一列是保留结果中与算法参考切点完全相同的比例。</p>'''
    rows = []
    for fmt, name in [('clean', '原文'), ('plain', '去标点并小写')]:
        r = one(selection, style=fmt, plot='retention', value='0.9')
        rows.append([name, f"{int(r['n']):,} / {int(r['total']):,}", pct(float(r['fraction'])),
                     f"{int(r['numerator']):,}", pct(float(r['accuracy']))])
    body += table(['输入', '保留 / 总数', '保留率', '保留且正确', '保留内正确率'], rows)
    body += callout('选择方式', '日常输入使用格式增强模型。若来源稳定、标点齐全，可切回原文模型。'
                    '拒绝的指令应交给人工或原指令策略，保留内正确率无法代表全部指令。')
    body += links('segmenter', 'benchmark')
    book.add('format', '文本切分　/　输入扰动', '标点缺失与置信度',
             '去掉标点和大小写，原模型只剩 12.22%',
             '格式增强把这一组的整句匹配率提高到 72.32%，代价是在有完整格式的原文上少命中 29 条。'
             '离线演示默认使用增强模型。', body,
             '只评估英语　·　阈值 0.40 决定每个切点，置信度 0.90 决定是否采纳整条指令')


def action(book):
    rows, delta = [], []
    for group in ('g2', 'g3'):
        data = book.get(f'action_lora/{group}/summary.json')
        for key, label in [('context', '通用'), ('readout', '仅输出层'), ('adapt', '全量适配'), ('action', '行动 LoRA')]:
            entry = data['methods'][key]
            step = data['localization']['means'][key]['correct']
            rows.append([group.upper()+' · '+label, f"{entry['gap_bce']:.5f}", entry['correct'],
                         pct(entry['route_macro']['complete']), f"{entry['route_macro']['boundary_f1']:.4f}",
                         pct(step)])
        paired = data['localization']['paired']['action_minus_adapt']
        delta.append(f"{group.upper()} 提升 {100*paired['delta']['correct']:.2f} 个百分点，"
                     f"95% 区间 {ci(paired['ci95']['correct'])}")
    transfer = book.get('action_lora/held/summary.json')['methods']
    if transfer['action']['correct'] != 515 or transfer['context']['correct'] != 1089:
        raise ValueError('Task trade-off changed')
    body = strip([('每份可训练参数', '5,193', '全量模型为 170,005'),
                  ('三份增量合计', '73,225 B', '另需通用模型权重'),
                  ('核对词间概率', '45,394', '关闭后与通用模式完全相同')])
    body += '''<h3>同一个定位器，替换切分方法</h3>
<p>输入是完整路线文本，定位器只读取截至当前的观测。整句要求所有行动切点一致。
步骤定位要求当前步骤的第一个实词位置正确。除命中条数与 BCE 外，表内每条路线等权。</p>'''
    body += table(['录像 · 方法', '间隙 BCE ↓', '整句命中', '整句率 ↑', '边界 F1', '步骤定位 ↑'],
                  rows, high=(3, 7), cut=(4,), compact=True)
    body += '<p>相对全量适配的步骤定位，'+'。'.join(delta)+'。学习率也有变化，收益无法全部归因于低秩结构。</p>'
    body += '''<h3>两种切分目标分开保留</h3>
<p>训练用 510 条专家演示，开发用 51 条。冻结双向 GRU 的通用参数，对输入、循环和第一个输出矩阵加入
秩 4 的低秩增量，另更新最后一层。三份权重各用独立种子和开发集选轮，概率取平均。</p>'''
    body += callout('切换代价', '在相同的 1,332 条通用原文上，行动模式只有 515 条符合文本参考。'
                    '切回通用模式能恢复到 1,089 条。用行动模式解释录像时，不能沿用通用文本的分数。', warn=True)
    body += links('segmenter', 'learning')
    book.add('action', '步骤定位　/　专家录像', '行动 LoRA 与步骤定位',
             '让分段对应机器人实际执行的步骤',
             '行动 LoRA 学习专家何时切换步骤。相对通用切分，在 G2 和 G3 的录像上，定位当前步骤的准确率'
             '分别增加 4.43 和 2.85 个百分点。这项测试沿用专家路径，不包含自主导航。', body,
             'G2 有 254 条指令、125 条路线　·　G3 有 386 条指令、175 条路线')

    sampling = book.rows('sampling')
    table_rows = []
    for source, name in [('reference', '参考'), ('automatic', '自动')]:
        for group in ('g2', 'g3'):
            a, b, c = [one(sampling, source=source, group=group, stride='3', method=m)
                       for m in ('chain', 'chain_motion', 'history')]
            table_rows.append([name+' · '+group.upper(), *[pct(float(r['correct'])) for r in (a, b, c)]])
    body = book.fig('sampling', '跳帧时定位当前任务', '横轴为观测间隔的帧数。上排使用参考分段，下排使用全量适配模型的自动分段。')
    body += table(['每三帧观察一次', '按帧单向推进', '按运动单向推进', '可回退的历史模型'], table_rows, cut=(2,))
    body += callout('部署取舍', '如果需要步骤只能向前推进，按运动量推进更能应对跳帧。若允许纠正步骤，'
                    '保留可回退的历史模型。它在相同输入上的结果相近，且没有强制单向的限制。')
    book.add('sampling', '步骤定位　/　时间采样', '跳帧与进度跟踪',
             '观测变稀，按走过的距离更新进度更稳',
             '给定参考分段，每三帧观察一次。G2 单向跟踪器的交叉熵从 0.82570 降到 0.51747，'
             'G3 从 0.95056 降到 0.60334。原始频率下的准确率差很小，两个区间都包含零。', body,
             '417,740 次在线与离线更新对照　·　步骤选择一致，最大概率偏差小于 2.4 × 10⁻⁷')


def expert_memory(book):
    data = book.rows('age_recall')
    cells = []
    for mode, name in [('coverage_start', '起点优先'), ('coverage_refine', '局部替换'),
                       ('coverage_age', '旧图加权'), ('coverage_guard', '约束加权')]:
        row = [name]
        for measure in ('age64/matched_nominal', 'age1/matched_nominal'):
            for group in ('g2', 'g3'):
                x = one(data, group=group, condition='clean', measure=measure,
                        model='coverage_guard' if mode == 'coverage_start' else mode)
                row.append(pct(float(x['control' if mode == 'coverage_start' else 'value'])))
        cells.append(row)
    body = book.fig('age_recall', '从相同历史里取最多五张图',
                    '先按路线平均，再给各场景相同的权重。训练和开发数据只用于复核，测试组与复核组分开报告。')
    body += table(['24 张代表图', 'G2 旧图', 'G3 旧图', 'G2 全历史', 'G3 全历史'], cells, high=(2,))
    body += '''<h3>何时才算找回旧画面？</h3>
<p>要匹配的历史位姿和取回的图都至少在 64 帧以前，相距不超过 1 m，朝向差不超过 45°。
G2 有 92 条路线的 650 次查询符合年龄要求，G3 有 137 条路线的 996 次查询符合要求。这项几何指标不能证明看到了同一件物体。</p>'''
    body += callout('兼顾近期观测', '约束加权禁止库内全历史得分低于原先的贪心结果。它在两批录像上的旧图覆盖'
                    '分别提高 2.66、2.54 个百分点，全历史也提高约 0.8 个百分点。每次取图的中位时间约 0.34 毫秒。')
    book.add('recall', '长程记忆　/　专家录像', '旧帧与全历史覆盖',
             '强调旧画面会挤占近期观测的位置',
             '给长程观测增加权重，G2 和 G3 的旧图覆盖率都超过 93%。同时，全历史覆盖分别下降 1.51 和 1.45 个百分点。'
             '机器人自己行走时还会改变视角，需要另外检查。', body,
             '仅在相同观测流上比较检索　·　计时不含视觉编码与导航推理')


def correction(book):
    cells = []
    for panel, label in [('main', 'G2 · 42'), ('replication', 'G3 · 314'), ('repeat', 'G2 · 314')]:
        data = book.get(f'motion/balanced/{panel}.json')
        raw, new = [1000*data['losses'][m]['mse_m2']**.5 for m in ('center', 'balanced')]
        row = [label, f'{raw:.2f}', f'{new:.2f}']
        for metric in ('expert50', 'prefix50'):
            result = data['summary'][metric]['comparisons']['balanced_minus_center']
            row.append(f"{result['difference']*1000:+.2f} {ci(result['ci95'], 1000)}".replace('-', '−'))
        cells.append(row)
    body = table(['录像 · 种子', '原误差', '修正后', '距专家变化', '衔接变化'], cells, compact=True)
    body += '''<p class="note">单位均为毫米。前两项是全部有效站点在约束前的横向 RMSE。后两项是施加约束后半米内的几何差，
先按路线再按场景等权。方括号内为配对 95% 区间，负值代表改善。G2 重复使用同一批路线。</p>'''
    body += book.fig('pose', '给修正器的位姿加入误差',
                     '上排为相对专家路径的偏差，下排为相邻规划之间的偏差。只有修正器看到受扰动的位姿。')
    body += callout('作用范围', '保留端点，单点最多移动 4 cm，半米内朝向改变量上限 1°。'
                    '在 234,168 个模型、帧和扰动组合中，前四个离散动作始终不变。连续控制的收益仍需实测。', warn=True)
    book.add('motion', '轨迹一致性　/　专家录像', '横向误差与衔接',
             '曲线衔接更近，离散动作保持原样',
             '把当前轨迹形状与过去运动结合，三组的横向预测 RMSE 降低约 8 毫米。'
             '在 0.5 m 范围内，相邻计划之间的偏差下降约 2 毫米，偏离专家路径的距离也有小幅下降。', body,
             '9,757 帧　·　G2 两次各 42 条路线，G3 为 30 条路线　·　不含实机评测')
