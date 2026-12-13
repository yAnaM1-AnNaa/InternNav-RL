"""Show paired closed-loop results separately from fixed-path diagnostics and STOP replays."""
import csv
import io

from .book import callout, ci, links, local, pct, strip, table
from .recorded import one

A, B = 'bounded', 'coverage_start'


def overview(book):
    body = strip([('N1 预留损失', '−28.1%', '每个答案 token 的交叉熵'),
                  ('N1 整句切分', '+18.99 pp', '新增 342 条，丢失 89 条'),
                  ('覆盖检索的导航成功率', '−1.15 pp', '95% 区间 [−4.37, +1.68]')])
    body += '''<h3>先看三个决定</h3>
<ul>
<li><b>文本切分。</b>英文标点齐全时，双向 GRU 在 4,173 条公开测试指令上整句命中 79.99%。
日常输入建议用格式增强版。若要找出录像当前对应的步骤，开启行动 LoRA。</li>
<li><b>导航记忆。</b>保留原有界记忆。覆盖检索能代表更多历史位姿，但没有提高整体成功率。
保留同一轨迹再比，至少 64 步前的正视画面更难取回。</li>
<li><b>停车与运动。</b>提前停车能挽回部分失败，同时增加误停。连续曲线的衔接改善只有毫米量级，
不足以改变本次执行的离散动作。</li></ul>'''
    body += '<h3>阅读目录</h3><!--contents-->'
    body += links('learning', 'benchmark', 'segmenter', 'navigation')
    body += '''<p class="note">pp 表示百分点。拆分按算法参考边界判分，导航成功要求在目标 3 m 内明确停车。
上方两项损失与整句成绩来自 N1 清单模型。导航主比较向控制器提供完整原文，分别试用两种视觉记忆。</p>'''
    book.add('overview', '实验报告　/　第四轮', '结论与目录', 'DualVLN 的指令拆分与导航',
             '重训 LoRA 降低了损失，也让模型多切对 253 条指令。机器人能否走到目标，还取决于它保留了哪些画面、怎样执行动作、何时决定停车。'
             '本轮用固定录像和 444 条预留路线分别检查这些问题。', body,
             '2026 年 12 月　·　单卡 RTX 5090 D　·　研究用途，含受许可约束的模拟环境图像')


def primary(book):
    root = 'tables/held_3/'
    audit = book.get(root+'audit.json')
    path = root+'metrics.csv'
    data = list(csv.DictReader(io.StringIO(book.read(path).decode())))
    nav = book.get('scores/held_3/summary.json')['reports']['main']
    if (audit['csv']['metrics'] != book.sources[path] or nav['arms'][A]['successes'] != 549 or
            nav['arms'][B]['successes'] != 524 or nav['episodes'] != 1332):
        raise ValueError('Paired data changed')
    body = book.fig('navigation', '10 个场景中的导航结果',
                    '左图括号内是路线数。右图为覆盖检索减原有界记忆，横线为场景配对 95% 区间。下方四项越低越好。')
    cells = []
    for key, label in [('success', '成功率'), ('spl', 'SPL'), ('ndtw', 'nDTW'), ('sdtw', 'sDTW'),
                       ('ne_m', '终点距离，m'), ('oracle_success', '曾到达')]:
        r = one(data, sample='main', metric=key)
        share = key in ('success', 'oracle_success')
        values = [float(r[k]) for k in ('bounded_micro', 'coverage_start_micro', 'bounded_macro',
                                        'coverage_start_macro')]
        suffix = ci([float(r['lower']), float(r['upper'])], 100 if share else 1, 2 if share else 3)
        cells.append([label, *[pct(v) if share else f'{v:.3f}' for v in values], suffix])
    body += table(['指标', '原 · 回合', '覆盖 · 回合', '原 · 场景', '覆盖 · 场景', '场景差的 95% 区间'],
                  cells, high=(0,), compact=True)
    body += '''<p class="note">前两列按回合平均。后两列先平均同路的三种说法，再在场景内平均路线，最后各场景等权。
比例的区间用百分点，SPL、nDTW 和 sDTW 用 0 到 1 的原单位。终点测地距离越短越好。</p>'''
    body += callout('长路线也需谨慎', '起点距离至少 10 m 的 104 条路线上，原记忆成功 93 / 312，覆盖检索为 82 / 312。'
                    '场景等权差为 −0.85 个百分点，区间为 [−7.60, +4.76]。')
    body += links('navigation')
    book.add('navigation', '自主导航　/　主要比较', '导航成功率与路径质量', '覆盖检索没有提高预留路线成功率',
             '两种策略各跑 1,332 个回合。原记忆成功 549 次，覆盖检索成功 524 次，新增 120 次、失去 145 次。'
             '10 个场景中有 4 个改善、2 个持平、4 个下降。主指标的区间包含零。', body,
             'R2R val_unseen　·　自建 Habitat-Sim，120 次决策　·　导航结论限于本配置')


def case(book):
    body = book.fig('stop_case', '同一起点和目标，两种结局',
                    '上排是模拟器的三张原始截图，编号从 0 开始。下排纵轴是测地距离。橙色菱形标记组合规则在第 57 步会发出的停车指令。')
    body += '''<div class="samples" lang="en">Enter the first bedroom on the right and wait in the en suite bathroom.</div>
<h3>第 26 步，两组都进过目标范围</h3>
<p>原记忆在第 47 步主动停车，离目标 2.01 m。覆盖检索继续转动，后来走到 1.07 m 处。
虽然它最后离得更近，却一直没有停车，耗尽了 120 次决策。</p>
<h3>如果连续转向后就停</h3>
<p>在同一动作前缀上应用组合停车，覆盖检索会在第 57 步因连续转向而停车，此时距目标 1.54 m。
原始轨迹没有被改写。这个例子展示了判分机制，其他回合也可能因提前停车而由对变错。</p>'''
    body += '<p class="note">案例为“仅原记忆成功”组按固定哈希选择的第一条。编号 '
    body += local('navigation', 'TbHJrupSAjP/93', '#view=motion&uid=TbHJrupSAjP%2F93')
    body += '，第 3 种说法。目标半径对应任务给定坐标，不能仅凭 3 m 阈值判断物体是否可见。</p>'
    book.add('case', '自主导航　/　失败回放', '一条到达却未成功的路线',
             '最后离目标更近，为什么还算失败？',
             '原记忆有 698 次进入过目标 3 m 内，覆盖检索有 696 次。两组分别有 149 和 172 次到过却没有停对。'
             '只看曾到达率，会把下面这个超时回合也算进去。', body,
             '查看 navigation.html　·　搜索 TbHJrupSAjP/93，选择组合策略并跳到首次触发')


def stopping(book):
    choices = book.get('scores/joint_held_3/summary.json')
    checks = book.get('scores/joint_replay_held_3/summary.json')
    if choices['sha256'] != checks['sha256'] or choices['policy'] != checks['policy']:
        raise ValueError('Stop replay does not match')
    rows = []
    for group, name in [('third', '第三种说法'), ('all', '全组')]:
        for m, label in [(A, '原'), (B, '覆盖')]:
            record = choices['reports'][m][group]
            totals = record['totals']
            if group == 'all' and totals['joint']['success'] != checks['arms'][m]['successes']:
                raise ValueError('Different stop outcomes')
            cells = [f"{totals[k]['success']} / {totals[k]['false_stop']}" for k in
                     ('original', 'spin', 'history_gain', 'joint')]
            rows.append([name+' · '+label, *cells])
    body = table(['成功数 / 误停数', '无干预', '连续转向', '历史预测', '满足其一'], rows, cut=(2,))
    body += '''<p class="note">第三种说法每组 444 条。全组每组 1,332 条，包含提出规则用的前两种说法。
两种规则都要求累计移动至少 2 m。组合规则在连续转向至少 24 次，或提前停车的预测收益达到 0.15 时停车。</p>'''
    body += book.fig('stop', '先评估历史预测器本身',
                     '用 169 条旧路线训练，估计现在是否已到达和继续执行能否成功。两者之差用作停车信号。右侧只测历史预测，未加入连续转向。')
    body += '''<h3>第三种说法中，多少收益会被误停抵消？</h3>
<p>原记忆加组合规则，成功率变化为 +3.48 [1.05, 6.39] 个百分点，但误停多了 39 次。
覆盖检索加组合规则，成功率变化为 +5.73 [3.74, 7.71] 个百分点，误停多了 43 次。区间均按场景配对。</p>'''
    body += callout('把误停也计入', '若误停比其他失败额外扣半分，成功记一分，两组的净变化分别为 −0.22 和 +1.90 个百分点，'
                    '区间都包含零。建议保留原有停车逻辑作默认。', warn=True)
    book.add('stopping', '停车判断　/　动作重放', '提前停车与误停代价', '提前停车挽回成功，也制造误停',
             '先用前两种说法提出组合规则，再用同路第三种说法检查。在原记忆上，新挽回 21 次，损失 7 次。'
             '本页重放停车前的原动作，模型没有重新决定运动方向。', body,
             '两种策略分别核对 1,332 个动作前缀　·　与模拟器重放的位置和测地距离完全一致')


def same_route(book):
    scores = book.get('scores/paraphrases/summary.json')['reports']['main']['comparisons']
    rows = []
    for key, label in [('gap_bce', 'GRU 词间 BCE'), ('answer_ce', 'N1 答案损失')]:
        r = scores[key]['estimates'][A]['success']
        rows.append([label, scores[key]['n'], pct(r['low']), pct(r['high']), ci(r['ci95']),
                     f"{r['permutation_p']:.3f}"])
    body = '''<h3>同一条路线，比较最易和最难切分的说法</h3>
<p>每条路线的三个说法对应三个独立回合。用双向 GRU 的词间损失或 N1 第 2 轮的答案损失排序。
表中为原记忆的场景等权成功率。并列时取平均。置换检验在每条路线内重新分配说法标签，重复 20,000 次。</p>'''
    body += table(['排序依据', '路线', '低损失', '高损失', '差值区间，百分点', '双侧 p'], rows)
    body += '<p class="note">N1 有 6 条路线不足两个有效答案损失，无法在同路上比较。导航模型始终读整条原文。'
    body += '说法并非随机分配，p 值依赖同一路线的标签可以交换这一假设。</p>'
    body += '<h3>如果真的把切分进度接入停车判断呢？</h3>'
    body += '''<p>保留行走轨迹，让停车模型额外读取当前在哪个子任务、还剩多少步等信号。
在旧路线重新训练，统一使用 0.15 的增益门槛。每个回合先平均决策位置，再平均 1,332 个回合。</p>'''
    results = book.get('scores/action_steps_online_3/summary.json')['reports']
    cells = []
    for key, label in [('history', '仅运动历史'), ('context', '加通用切分'), ('adapt', '加行动全量适配'),
                       ('action', '加行动 LoRA')]:
        left, right = [results[arm]['main']['arms'][key] for arm in (A, B)]
        cells.append([label, f"{left['micro']['near_bce']:.5f}", f"{left['micro']['finish_bce']:.5f}",
                      left['successes'], right['successes']])
    body += table(['停车输入', '原 · 到达 BCE', '原 · 最终 BCE', '原 · 成功', '覆盖 · 成功'],
                  cells, high=(0,))
    body += '''<p class="note">到达标签表示当前位置距目标小于 3 m，最终标签表示沿原策略执行到结束能成功。
这两个标签用于训练和核算。在线停车只读指令和已经发生的运动反馈。</p>'''
    body += callout('结论', '原记忆下，行动 LoRA 比全量适配少了 0.00472 的场景等权到达损失，'
                    '但挽回 5 条、丢失 4 条，只多成功 1 次。比仅用运动历史少成功 3 次。'
                    '目前更适合用它标注步骤，停车是否启用需另行验证。')
    body += links('navigation', 'learning')
    book.add('route-loss', '迁移检验　/　同路不同说法', '从切分 loss 到导航表现',
             '损失较低的说法，导航也更容易吗？',
             '在同一条路线内比较，较低词间损失对应的导航成功率高 3.87 个百分点，95% 区间为 [−1.89, +12.10]。'
             '这批数据还不足以证明二者有稳定关联。', body,
             '原记忆有 195 / 444 条路线在三种说法下成败不一　·　覆盖检索为 199 / 444')


def retrieval(book):
    report = book.get('scores/fixed_history_held_3/summary.json')
    fixed = report['all']['fixed']
    if report['all']['counts']['verified'] != 23057:
        raise ValueError('Incomplete replay')
    body = strip([('原采样逐次复核', '23,057', '选图编号完全相同'),
                  ('覆盖策略发起请求', '23,370', '固定原有的路径与时刻'),
                  ('换了历史图的请求', '20,560', '每次最多保留五张')])
    body += '''<h3>让不同采样器看到同一条路径</h3>
<p>固定覆盖策略真实走过的轨迹和询问时刻。分别使用原有界记忆、实际覆盖检索以及全历史等距采样。
三组都保留导航器首次预测像素路点时的画面。等距采样可以读取全部历史，所需存储更多。</p>'''
    rows = []
    for group, key, name in [('all', 'coverage', '全部历史'), ('all', 'age64_matched', '旧图含俯视'),
                             ('all', 'age64_upright', '旧图只计正视'), ('full', 'age64_upright', '均取满五张'),
                             ('tilted', 'age64_upright', '固定图为俯视'),
                             ('other', 'age64_upright', '其余情况')]:
        item = fixed[group]['replay'][key]
        ref = fixed[group]['span'][key]
        rows.append([name, f"{item['requests']['replay']:,}", pct(item['macro']['replay']),
                     pct(item['macro'][B]), pct(ref['macro']['span']), ci(item['ci95'])])
    body += table(['匹配范围', '请求数', '原采样', '覆盖', '等距', '覆盖减原的区间'],
                  rows, high=(2,), cut=(3,), compact=True)
    body += '''<p class="note">区间单位是百分点。后三行是“旧图只计正视”的条件分析。旧图要求两个位姿都至少在 64 个动作以前。
符合条件的 481 条指令来自 285 条路线、9 个场景。多个请求来自同一回合时先平均。</p>
<h3>为什么区分俯视与正视</h3>
<p>机器人原地低头时，地面位置和水平朝向没有变化。俯视图与正视图可以落在同一个位置，
实际拍到的内容却不一样。只取第三种说法，旧正视覆盖也低了 12.53 个百分点，区间为 [−14.90, −10.37]。</p>'''
    body += callout('解读边界', '原采样有时因固定路点而取不到五张图。只看均取满五张的 4,542 次请求，差异仍在。'
                    '这个检查隔离了选图变化，不能推断看到不同画面后会怎样行动。')
    body += links('navigation')
    book.add('fixed-history', '长程记忆　/　导航轨迹', '相同路径上的选图',
             '只看旧正视图，检索结论会反转',
             '允许把俯视图作为匹配对象，覆盖检索的旧图覆盖增加 4.80 个百分点。要求找回旧的正视画面时，'
             '覆盖反而降低 14.40 个百分点。这个差异在有俯视锚帧的请求上最明显。', body,
             '同一请求的配对结果　·　按指令、物理路线和场景逐层平均　·　精度半径 1 m，方向容差 45°')
