"""Primary and supplementary N1 likelihood and decoding experiments."""
from .book import callout, ci, links, pct, strip, table


def primary(book):
    runs = book.get('train/seed42/metrics.json')
    held = book.get('held_loss/summary.json')
    report = book.get('outline_audit/summary.json')['cohorts']['held']
    delta = held['minus_reference']['seed42_e2']['token_ce']
    shift = report['paired']['seed42_e2_minus_reference']['paired']['complete']
    if (runs['primary'] != 2 or runs['selected'] != 3 or runs['trainable'] != 2523136 or
            delta['lower_scenes'] != 10 or delta['tokens'] != 44380):
        raise ValueError('Check N1 protocol, loss or identities')
    data = []
    for key, tag, label in [('base', 'base', '冻结基座'), ('reference', 'reference', '此前 LoRA'),
                            (2, 'seed42_e2', '第 2 轮'), (3, 'seed42_e3', '第 3 轮')]:
        model = runs[key] if isinstance(key, str) else runs['epochs'][key-1]
        score = held['scores'][tag]
        if (score['samples'], score['tokens'], score['delimiters']) != (1284, 44380, 3219):
            raise ValueError('Non-matching targets')
        values = [model['train_probe']['token_ce'], model['dev']['token_ce'], score['token_ce'],
                  score['delimiter_ce']]
        data.append([label, *[f'{x:.5f}' for x in values], pct(score['token_accuracy'])])
    body = book.fig('n1_seed42', 'N1 语言解码器的验证曲线',
                    '蓝色为固定的 64 条训练探针，橙色为 4 个独立场景的 49 条开发指令。灰带标注预定的主轮次，圆圈为开发损失最低点。')
    body += table(['模型', '训练探针', '开发集', '预留 token', '预留分界', 'token 正确率'],
                  data, high=(2,), cut=(2,))
    body += (f'<p>相对此前 LoRA，预留集的 token 损失变化为 {delta["delta"]:+.5f}，'
             f'场景配对 95% 区间为 {ci(delta["ci95"], 1, 5)}，10 个场景均下降。'
             '第 3 轮的分界损失继续降低，总体 token 损失却稍高。第 4 轮开发损失回升至 0.04663。</p>')
    body += '''<h3>分母为什么不同</h3>
<p>用 503 条真实起点图像与指令训练，在语言解码器的查询和值矩阵加入秩 8 的 LoRA，训练 2,523,136 个参数。
只对答案 JSON 与结束符计算交叉熵，单位为 nats。分界列只看 3,219 个内部分段位置。</p>'''
    body += callout('保留难例', '预留组 1,332 条中，45 条超过六段，3 条不符合命令约束。教师强制评分有 1,284 条、'
                    '44,380 个有效 token。完整生成按全部 1,332 条计分。')
    body += links('learning')
    book.add('n1', '子任务拆分　/　N1 LoRA', 'N1 训练与预留损失',
             '预留集的 token 损失下降约 28%',
             '主比较预先固定为第 2 轮。给模型正确的上文时，重训 LoRA 把答案的平均交叉熵从 0.07684 降至 0.05523。'
             '完整切分还需检查模型从头生成的清单。', body, 'N1 DualVLN　·　种子 42　·　AdamW，学习率 5 × 10⁻⁵，梯度范数上限 1')

    pair = report['paired']['seed42_e2_minus_reference']
    if (pair['gained'], pair['lost'], pair['eligible_only']['lower_lost']) != (342, 89, 26):
        raise ValueError('Updated exact decoding counts')
    body = strip([('此前 LoRA', '509 / 1,332', '全部切点正确 38.21%'),
                  ('第 2 轮', '762 / 1,332', '全部切点正确 57.21%'),
                  ('由对转错', '89', '其中 26 条损失反而降低')])
    rows = []
    for m, label in [('reference', '此前 LoRA'), ('seed42_e2', '第 2 轮')]:
        c = report['methods'][m]['counts']
        rows.append([label, *[c[k] for k in ('exact', 'wrong_boundary', 'changed_words', 'over_six',
                                              'invalid_command', 'invalid_json')]])
    body += '<h3>有多少次失败是切点错误？</h3>'
    body += table(['清单', '完全一致', '只错切点', '改词', '超过六段', '命令拒绝', 'JSON 错'], rows)
    body += '''<p>错误切点减少了 290 条，但超段、命令与 JSON 错误合计从 18 条增至 59 条。
离线放宽段数限制，命中量可以从 762 增到 780。这 18 条未算进主结果，执行器仍按六段验收。</p>'''
    pred = book.get('predict/seed42_e2/fgr_predict/summary.json')
    if pred['instructions'] != 1332:
        raise ValueError('Incomplete generated outputs')
    rows = []
    for key, label in [('source', '新 LoRA 原始清单'), ('gray', '同一模型换成灰图'),
                       ('original_attach', '文本投票 + 此前 LoRA'), ('source_attach', '文本投票 + 新 LoRA')]:
        rec = pred['route_macro'][key]
        rows.append([label, round(rec['complete']*1332), pct(rec['complete']), f"{rec['boundary_f1']:.4f}"])
    body += '<h3>换掉起点照片，完整率变化很小</h3>'
    body += table(['同一批预留路线', '完整命中', '整句正确率', '边界 F1'], rows, cut=(2,))
    body += '''<p>用灰图替代真实起点图后，整句率差约 0.30 个百分点，区间包含零。
把两版清单分别交给同一文本投票器，新版反而少命中 20 条。当前数据不足以认定视觉信息贡献了原始清单的提升。</p>'''
    body += callout('证据范围', '机器人主比较的导航器直接读完整指令。这里的数字只评估清单，'
                    '不能把切分多命中的 253 条指令解释为导航多成功 253 次。', warn=True)
    body += links('navigation', 'learning')
    book.add('decode', '子任务拆分　/　完整生成', '生成错误与图像对照',
             '清单多切对 253 条，仍有 89 条从对变错',
             f'在 444 条路线的三种说法上，新版新增 342 条正确、丢失 89 条。完整率提高 '
             f'{100*shift["delta"]:.2f} 个百分点，95% 区间为 {ci(shift["ci95"])}。', body,
             'R2R val_unseen　·　原始清单　·　顺序和所有词间边界须同时正确')



def partition(book):
    import csv
    import io

    items = list(csv.DictReader(io.StringIO(book.read('tables/outlines/metrics.csv').decode())))
    data = {(r['model'], r['metric']): r for r in items}
    rows = []
    for k, title in [('delimiter_ce', '分界位置'), ('eos_ce', '结束符'), ('other_ce', '其余位置'), ('token_ce', '全部')]:
        x, y = (data[m, k] for m in ('reference', 'seed42_e2'))
        share = float(y['contribution_to_total_ce'] or y['delta'])
        rows.append([title, f"{int(y['count']):,}", f"{float(x['value']):.5f}", f"{float(y['value']):.5f}",
                     f"{float(y['delta']):+.5f} {ci([float(y[q]) for q in ['lower', 'upper']], 1, 5)}",
                     f'{share:+.6f}'])
    series = book.rows('partition')
    if (len(series) != 11 or int(series[0]['tokens']) != 44380 or
            not all(float(r['delimiter']) < 0 < float(r['other']) and float(r['pp']) > 0 for r in series)):
        raise ValueError('Different token partition across scenes')
    body = book.fig('partition', '不同场景的损失分解与整句命中变化',
                    '蓝色是分界位置，橙色合并其余位置与结束符。菱形是两者之和。右图为整句正确率的百分点变化。'
                    '括号中为全部生成指令数，最小场景只有 1 条路线的 3 种说法。')
    body += table(['位置', 'token 数', '此前', '第 2 轮', '组内 CE 变化及 95% 区间', '贡献'],
                  rows, high=(3,), cut=(3,), compact=True)
    body += '''<p>各组 CE 按本组 token 数平均。最后一列把该组负对数似然的变化除以全部 44,380 个 token。
分界位置贡献 −0.03489，其余两项合计 +0.01328，净变化为 −0.02161。</p>'''
    body += callout('解读边界', '分界位置取非末段结束引号所在的 token，有时还包含标点。其余位置也可能在生成时被模型切开，'
                    '因此这些位置的损失增加，不能直接解释为抄词变差。结束符区间跨零。')
    book.add('partition', '子任务拆分　/　损失分解', '分界与其余 token',
             '总损失下降，改善集中在分界位置',
             '与此前 LoRA 比较，第 2 轮在 10 个场景都更容易预测参考切点，也在每个场景切对了更多整句。'
             '扣掉分界和结束符后，其余 token 的平均损失在 10 个场景都上升。', body,
             '预留路线　·　CE 单位为 nats　·　逐场景配对重抽 5,000 次　·　表格可在无模型的机器上复算')
