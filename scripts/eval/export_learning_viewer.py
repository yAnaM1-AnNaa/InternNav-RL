"""Bundle validated loss series and their benchmark results as a self-contained offline dashboard."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

SEEDS = (42, 314, 2026)
TASKS = {
    'rgb': ('N1 · 起点图像', '答案 token CE',
            '503 条训练指令，64 条固定训练样本，49 条开发指令。只对清单 JSON 和结束符算损失。'
            '主结果预先固定种子 42 的第 2 轮，另列开发损失最低轮。'),
    'gray': ('N1 · 大规模文字', '答案 token CE',
             '10,118 条训练指令，256 条固定训练样本，389 条开发指令。所有图像使用相同灰色占位。'
             '与起点图像实验的训练量和开发集均不同。'),
    'text': ('英文原文切分', '实词间隙 BCE',
             '10,490 条训练，402 条开发。开发集的 8,763 个相邻实词间隙按位置等权。'
             '准确率按整条指令的切点全部正确计，固定阈值 0.5。'),
    'previous': ('考虑上一切点', '每间隙条件 NLL',
                 '10,490 条训练，402 条开发。用已知先前切点估计下一个边界，按间隙归一。'
                 '外部表中另列边际 BCE，不能和条件 NLL 等同。'),
    'format': ('标点与大小写', '两种输入的平均 BCE',
               '10,490 条训练。开发集 402 条同时保留原文和去掉句读、转为小写的版本。'
               '选轮按两种开发 BCE 的均值。扰动是合成的。'),
    'alignment': ('行动步骤切分', '实词间隙 BCE',
                  '510 条训练，51 条开发。使用与机器人动作对齐的步骤标签。'
                  '标记为第 0 轮的记录来自更新前，开发整句准确率用固定阈值 0.5。'),
    'progress': ('定位当前步骤', '当前步骤 CE',
                 '510 条训练，51 条开发。使用给定的参考步骤。对每条指令的帧取均值，再按路线平均。'
                 '外部结果来自专家录像。'),
}
LABELS = {
    'rgb': 'N1 · RGB LoRA', 'gray': 'N1 · 灰图 LoRA', 'frozen': 'MiniLM · 输出头',
    'lora': 'MiniLM · LoRA', 'full': 'MiniLM · 全量', 'context': '双向 GRU', 'local': '局部模型',
    'duration': '上段长度', 'pair': '前一切点', 'control': '仅原文', 'augment': '混合格式',
    'scratch': '从头训练', 'adapt': '继续训练', 'action': '行动 LoRA', 'readout': '仅输出层', 'distance': '累计里程', 'history': '运动历史',
    'chain': '单向转移', 'recurrent': '循环网络',
}
FAMILIES = {
    'text': ('lora', 'frozen', 'full', 'context', 'local'), 'previous': ('duration', 'pair'),
    'format': ('augment', 'control'), 'alignment': ('action', 'readout', 'adapt', 'scratch'),
    'progress': ('history', 'distance', 'chain', 'recurrent'),
}


def compact(row):
    return {k: v for k, v in row.items() if v is not None}


def read(path):
    return json.loads(path.read_bytes())


def record(epoch, dev, *, probe=None, online=None, grad=None, accuracy=None, **other):
    row = compact(dict(epoch=epoch, dev=dev, probe=probe, online=online, grad=grad, accuracy=accuracy, **other))
    if any(not math.isfinite(v) or v < 0 for v in row.values()) or row.get('accuracy', 0) > 1:
        raise ValueError('Invalid loss, epoch or accuracy')
    return row


def validate(rows, selected, *, allow_zero=False):
    if not rows or [r['epoch'] for r in rows] != list(range(rows[0]['epoch'], rows[-1]['epoch']+1)):
        raise ValueError('Non-contiguous training records')
    usable = [r for r in rows if allow_zero or r['epoch'] > 0]
    if not usable or min(usable, key=lambda r: (r['dev'], r['epoch']))['epoch'] != selected:
        raise ValueError('Selected checkpoint is inconsistent with development loss')


def updates(steps, token_ce):
    """Validate token weighting and avoid putting raw user examples in the viewer."""
    tokens = sum(r['tokens'] for r in steps)
    if not tokens or not math.isclose(sum(r['nll'] for r in steps)/tokens, token_ce,
                                     abs_tol=1.e-7, rel_tol=1.e-7):
        raise ValueError('Inconsistent online loss')
    result = []
    for r in steps:
        values = [r[k] for k in ('tokens', 'nll', 'grad_norm', 'lr')]
        if (not r['tokens'] or any(not math.isfinite(x) or x < 0 for x in values)
                or not math.isclose(r['nll']/r['tokens'], r['ce'], rel_tol=1.e-6, abs_tol=1.e-7)):
            raise ValueError('Bad optimizer trace')
        result.append(values)
    return result


def n1(root, name, seed):
    directory = f'seed{seed}' if name == 'rgb' else f'gray{seed}'
    path = root/'train'/directory
    log = read(path/'metrics.json')
    if len(log['epochs']) != (4 if name == 'rgb' else 3):
        raise ValueError('Incomplete N1 training')
    held = read(root/'held_loss/summary.json')['scores']
    rows, traces, results = [], [], []
    for item in [dict(epoch=0, **log['base']), *log['epochs']]:
        ep = item['epoch']
        tag = directory+f'_e{ep}' if ep else 'base'
        online = item.get('online', {}).get('token_ce')
        trace = []
        if ep:
            trace = updates(read(path/f'epoch{ep}_updates.json')['updates'], online)
            traces.append(trace)
        dev = item['dev']
        rows.append(record(ep, dev['token_ce'], probe=item['train_probe']['token_ce'], online=online,
                           grad=max((r[2] for r in trace), default=None), accuracy=dev['token_accuracy'],
                           boundary=dev['delimiter_ce'], perSentence=dev['example_ce']))
        scores = held.get(tag, {})
        target = root/'predict'/tag/'fgr_predict/summary.json'
        exact = read(target) if target.is_file() else {}
        if scores or exact:
            results.append(compact(dict(set=f'第 {ep} 轮' if ep else '基座', epoch=ep,
                                        loss=scores.get('token_ce'), boundary=scores.get('delimiter_ce'),
                                        correct=exact.get('counts', {}).get('source', {}).get('complete'),
                                        n=exact.get('instructions'))))
    if name == 'rgb':
        ref = held.get('reference', {})
        oldfile = root/'predict/seed42_e2/fgr_predict/summary.json'
        if oldfile.is_file():
            old = read(oldfile)
            results.insert(1, compact(dict(set='上轮 LoRA', loss=ref.get('token_ce'),
                                           boundary=ref.get('delimiter_ce'),
                                           correct=old['counts']['original']['complete'], n=old['instructions'])))
    validate(rows, log['selected'])
    return compact(dict(model=name, task=name, seed=seed, rows=rows, steps=traces, selected=log['selected'],
                        primary=2 if seed == 42 and name == 'rgb' else None, parameters=log['trainable'],
                        accuracy='开发 token 准确率', results=results, source=str(path.relative_to(root)/'metrics.json'),
                        devSize=log['base']['dev']['samples']))


def ordinary_row(a, task):
    if task == 'progress':
        return record(a['epoch'], a['dev']['ce'], probe=a['train']['ce'], online=a['online'],
                      grad=a.get('peak_gradient'), accuracy=a['dev']['accuracy'])
    if task == 'previous':
        return record(a['epoch'], a['dev_nll'], probe=a['probe_nll'], online=a['online_nll'], grad=a['grad'])
    side = a.get('dev_at_half', a.get('at_half', {}))
    return record(a['epoch'], a['dev_bce'], probe=a.get('train_probe'),
                  online=a.get('online_bce', a.get('train_bce')),
                  grad=a.get('grad_peak', a.get('peak_grad')), accuracy=side.get('complete'),
                  plain=a.get('plain_bce'), clean=a.get('clean_bce'))


def external(root, task, model):
    if task in ('progress', 'alignment'):
        for panel in ('g2', 'g3'):
            if task == 'alignment':
                m = read(root/'action_lora'/panel/'summary.json')
                label = m['methods'][model]
                yield dict(set=panel.upper(), loss=label['gap_bce'], correct=label['correct'], n=m['n'],
                           located=m['localization']['means'][model]['correct'])
            else:
                if model in ('history', 'distance'):
                    m = read(root/'progress/online'/panel/'summary.json')
                    result = m['scores']['reference']['all']['means'][model]
                else:
                    m = read(root/'temporal/stream'/panel/'summary.json')
                    result = m['results']['reference']['means']['full'][model]
                yield dict(set=panel.upper(), loss=result['ce'], located=result['correct'])
        return
    for label, dirname in [('FGR2R test', 'test'), ('预留路线', 'held'), ('val_seen', 'val_seen')]:
        if task == 'format' and dirname == 'val_seen':
            continue
        for style, suffix in ([('clean', ' · 原文'), ('plain', ' · 简化')] if task == 'format' else [('', '')]):
            if task == 'format':
                block = read(root/'format'/dirname/style/'summary.json')
            else:
                source = 'transfer/scores/complete' if task == 'text' else 'previous'
                block = read(root/source/dirname/'summary.json')['main']
            record = block['methods'][model]
            yield compact(dict(set=label+suffix, loss=record['gap_bce'], conditional=record.get('joint_per_gap'),
                               correct=record['correct'], n=block['n']))


def ordinary(root, task, model, seed):
    file = f'{model}_{seed}.json'
    folder = {'text': 'context' if model in ('context', 'local') else 'encoder/training',
              'progress': 'temporal'}.get(task, task)
    if model in ('action', 'readout'):
        folder = 'action_lora'
    if model in ('history', 'distance'):
        source = root/'progress'/f'{model}_epochs.json'
        d, = [r for r in read(source)['runs'] if r['seed'] == seed]
    else:
        source = root/folder/file
        d = read(source)
    if d['seed'] != seed:
        raise ValueError(f'Wrong seed in {source}')
    selected = d.get('selected', d.get('chosen', d.get('epoch')))
    rows = [ordinary_row(a, task) for a in d['history']]
    validate(rows, selected, allow_zero=model in ('adapt', 'action', 'readout'))
    parameters = d.get('parameters')
    if isinstance(parameters, dict):
        parameters = sum(parameters.values())
    accuracy = '开发定位准确率' if task == 'progress' else '开发整句准确率'
    return compact(dict(model=model, task=task, seed=seed, rows=rows, selected=selected, parameters=parameters,
                        accuracy=accuracy, results=list(external(root, task, model)), source=str(source.relative_to(root))))


def assemble(root):
    runs = [n1(root, 'rgb', 42)]
    for name, seed, directory in [('rgb', 314, 'seed314'), ('gray', 42, 'gray42')]:
        if (root/'train'/directory/'metrics.json').exists():
            runs.append(n1(root, name, seed))
    for task, family in FAMILIES.items():
        for model in family:
            for seed in SEEDS:
                runs.append(ordinary(root, task, model, seed))
    tasks = {key: values for key, values in TASKS.items() if any(r['task'] == key for r in runs)}
    files = {r['source']: hashlib.sha256((root/r['source']).read_bytes()).hexdigest() for r in runs}
    return dict(runs=runs, labels=LABELS, tasks=tasks, hashes=files)


def html_dump(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')


def export(root, stem):
    result = assemble(root)
    dst = root/'exhibits'
    dst.mkdir(exist_ok=True, parents=True)
    text = html_dump(result)
    template = Path(__file__).with_name('learning_viewer.html').read_text()
    if template.count('%%TRAINING%%') != 1:
        raise ValueError('Missing data marker')
    (dst/(stem+'.html')).write_text(template.replace('%%TRAINING%%', text), encoding='utf8')
    (dst/(stem+'.json')).write_text(text+'\n', encoding='utf8')
    records = []
    for run in result['runs']:
        base = {key: run[key] for key in ('task', 'model', 'seed', 'source')}
        for row in run['rows']:
            records.append(dict(**base, **row, selected=int(row['epoch'] == run['selected']),
                                primary=int(run.get('primary') == row['epoch'])))
    with (dst/(stem+'.csv')).open('w', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in records for k in row)), lineterminator='\n')
        w.writeheader()
        w.writerows(records)
    steps = sum(len(t) for r in result['runs'] for t in r.get('steps', []))
    print('LEARNING', len(result['runs']), len(records), steps, len(text))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--stem', default='learning')
    args = parser.parse_args()
    export(args.root, args.stem)
