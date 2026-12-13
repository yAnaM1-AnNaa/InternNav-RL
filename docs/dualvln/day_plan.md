# DualVLN 第四轮 24 小时实验手册

本页记录启动前的方案，保留当时的命令与预算示例。第四轮于北京时间 12 月 13 日 11:56 启动。执行后的指标与复核以[第四轮研究协议](round4_protocol.md)、[闭环和停车](round4_navigation_results.md)、[切分基准](round4_text_results.md)、[损失分解](round4_loss_partition.md)、[录像和轨迹](round4_recorded_results.md)与[复现命令](round4_reproduce.md)为准。

第三轮记录见[已完成的闭环工作](closed_loop_results.md) · [子任务和 LoRA](subtask_results.md) · [记忆与轨迹](memory_and_motion.md) · [复现步骤](round3_reproduce.md)

## 在服务器上工作

服务器项目根目录为 `/root/autodl-tmp/vln/InternNav-RL`，Git 分支为 `research/closed-loop-vln`。所有编辑、依赖、测试、实验、重算和 Git 提交都在服务器执行。Windows 只作 SSH 终端。旧的 `../cli_lab_3` 是留档快照。不要在两个目录交替改代码。原始数据与模型在 `../data`、`../models`，上轮原始作业在 `../outputs/round3`，可复核结果在仓库内的 `results/dualvln/round3`，全部不入版本库。

### 运行位置和授权

1. 在 Windows 终端连接现有主机。示例为 `ssh -p <端口> <用户名>@<主机名>`。核对当次实例的地址与主机密钥。不要把口令或令牌放进命令行、提示、Git 或日志。
2. 最稳妥的做法是让负责调度的 Codex 运行在可信且常开的 Linux 环境，所有项目命令在该 GPU 服务器执行。若直接在租用的 GPU 主机使用 Codex，需要信任该主机保存登录凭据。也可以让现有 Codex 只通过 SSH 发送命令，远端用 Screen 承载作业。后一种情况下，本地断线期间只能保证仍然存活的远端进程继续运行，后续研究决策要等控制端恢复。
3. 此次核对时服务器有 GNU Screen、Git 和 Python 3.12，当前 SSH 环境没有发现 `codex` 命令。以下直接运行 CLI 的示例仅适用于已完成安装和认证的可信 Linux 主机。参考[官方安装说明](https://learn.chatgpt.com/docs/codex/cli)与[无浏览器登录](https://learn.chatgpt.com/docs/auth)。使用设备登录时亲自核对授权页面，不把验证码发给代理。若 CLI 只在控制端，下面的项目预检、Git、测试及运行命令仍须经 SSH 在服务器执行。

### 在服务器预检

```bash
cd /root/autodl-tmp/vln/InternNav-RL
export PATH=/root/miniconda3/bin:$PATH
date -Is
git status --short --branch
git rev-parse HEAD
git log -3 --oneline
df -h .
nvidia-smi
screen -ls
command -v codex
```

`screen -ls` 在没有会话时可能返回非零。先确认 GPU、磁盘、模型、数据、工作目录和旧进程，再决定是否开作业。注意供电、实例生命周期、用量、费用上限和最终收尾时间。不要假设结束进程就能停止租用计费。

### 交互式目标模式

如果在可信服务器直接运行 CLI，首次创建一个命名会话，进入后再执行启动命令。已经存在同名会话时先检查并恢复。

```bash
screen -S vln-control
```

```bash
cd /root/autodl-tmp/vln/InternNav-RL
codex --version
codex features list | grep -w goals
codex --sandbox workspace-write --ask-for-approval on-request
```

CLI 的工作区写权限未必包括 GPU 设备、网络或相邻目录。先在实际沙箱内执行一次预检。建议把新输出写在仓库的 `results/dualvln/round4`，减少额外权限。若目标模式不可用，先检查当前版本支持情况与 `codex features enable goals`。可选的 `codex --approve-for-me` 将请求交给自动审查，单独使用，审查仍可能拒绝。不要把无限制权限作为默认启动方法。[命令参考](https://learn.chatgpt.com/docs/developer-commands?surface=cli) · [权限说明](https://learn.chatgpt.com/docs/permissions)

先发送预检消息。若控制端只通过 SSH 操作，请给出远端主机别名与登录方式，明确禁止在控制端运行项目代码。无需把登录凭据放进消息。

> 只读检查服务器的项目分支、当前提交、未提交变动、设备、原始数据、模型、磁盘、现有进程及剩余预算。核对这个环境能否执行评测并写入结果。暂不开实验，不输出凭据。列出启动前仍需人工处理的项目。

确认可运行后，替换下方预算与绝对截止时间，作为一条消息粘贴。恢复时必须沿用原来的截止时间。用 `/goal` 查看目标，用 `/goal pause` 和 `/goal resume` 控制进度。[官方目标模式指南](https://learn.chatgpt.com/docs/use-cases/follow-goals)

```text
/goal 仅在已授权的 GPU 服务器 /root/autodl-tmp/vln/InternNav-RL 执行 docs/dualvln/day_plan.md，使用 research/closed-loop-vln 分支。所有修改、测试、评测、重算和 Git 提交均在服务器完成。Windows 只用于 SSH。只用现有单卡，上限〈GPU 小时或费用〉，截止北京时间〈年-月-日 时:分〉，最迟提前两小时停止发起长作业。冻结配对清单和主指标，先用旧路线演练中断恢复。优先完成 444 条路线、三种指令的双策略对照，余量用于扩展及消融。每批记录证据、资源、失败和下一条命令。中断后检查已有进程和输出，禁止重复启动。按可回退的里程碑做 Git 提交，保留未提交的用户改动。交付可从原件独立重算的主表、区间、失败分析、复现命令和未完成项，接受负结果。不得加卡、续租、推送、公开数据、使用重置卡或接入 STEPP。截止时间或预算先到就停止本轮计算并交付。
```

## 研究问题与计算预算

在相同的视觉输入预算、查询顺序、模型、动作上限和 STOP 标准下，保留起点并做覆盖检索能否提高闭环导航成功率？上轮 43 条长路线的成功数从 11 到 15，场景等权 SR 差 +10.37 个百分点，95% 区间为 [0.00, 21.48]。优先扩大验证。数据取自 R2R val_unseen，自建 Habitat-Sim 交互流程，不能当成官方榜单结果。

上轮 `ce_answer/direct`、`ce_extra_answer/direct`、`ce_distant/direct`、`ce_distant_mem/direct` 四组的 `elapsed_s` 总和为 1,989.95 秒，66 + 60 + 43 + 43 = 212 个回合，平均每回合 9.39 秒。后两组共用物理路线。计时未覆盖全部环境初始化、传输和写盘。首批完成后按实际墙钟耗时重新估计。以下时间表按同一张 RTX 5090 D 独占且资源充足估算。

| 启动后 | 工作与验收 |
|---|---|
| 0–2 小时 | 固定提交、参数、模型哈希和样本清单。先在旧路线测试三种说法能分别执行、保存和计分，用中断续跑排除重复结果。 |
| 2–14 小时 | 先跑 444 条路线 × 3 条指令 × 2 策略，共 2,664 回合，预计纯回合 6.95 小时。资源允许时补到 613 条路线，共 3,678 回合，累计约 9.59 小时。同步在服务器 CPU 检查缺失、配对和失败类型。 |
| 14–20 小时 | 主实验完整后，按[受阻恢复计划](contact_recovery_plan.md)在旧的 66、60 条路线对比相同转向后使用原文或 LoRA 清单。审核超时后误报 DONE、额外 S2 调用。若测试新的停止策略，单独标明探索性质。 |
| 20–22 小时 | 余量允许时单卡独占做[流式计时](../../scripts/eval/measure_dual_stream.sh)，检查交接误差、专家误差、离散动作、相机到控制的延迟与旧计划使用。若动作未改变，只报告几何效果。 |
| 22–24 小时 | 不开新长作业。从逐回合原件重算，核对哈希，交付主表、逐场景结果、失败回放、复现命令、提交号和未完成清单。 |

### 先修正采样口径

[执行器](../../scripts/eval/run_interactive.py)在 R2R 固定开启 `unique_routes`，[选择器](../../scripts/eval/interactive_vln.py)按路线保留最小整数 ID。只提高 `--limit` 无法覆盖 1,839 条指令。应增加显式清单模式并保留旧默认。先按场景与路线分组，再展开每条路线的三个文本 ID，保证[重算器](../../scripts/eval/rescore_rollouts.py)和汇总按同一清单验收。与[预留清单](../../scripts/eval/score_clause_adapter.py)逐一核对。在预算不确定时优先完成每条路线预先指定的一条指令配对，再补另外两条。若时间不足，列出完成的配对前缀与缺口，单列不同口径。

### 预先写明如何判断

- 主验证集为 10 个场景的 444 条路线。按物理路线排除已有 66、60、43 条。它们的起点画面与文字已用于离线拆分，场景也有重合。表述为未参与前述视觉闭环对照的路线。全 613 条是补充汇总。
- 固定 `answer_first`、原文直达、种子、最多 5 张历史图和 120 步上限，仅比较 `bounded` 与 `coverage_start`。按 UID 配对，不能把同一路三句话当独立路线。该比较同时改变存储与检索策略，若要单独归因于起点帧，需要增加 `coverage` 组。
- 唯一主指标为 3 m 内显式 STOP 成功率。先按路线平均三条指令，再求场景均值与场景等权差。按场景配对重抽样 10,000 次，种子 42，报告 95% 区间、逐场景去一敏感性、原始成功数及新增、丢失数。区间包含零时报告证据不足。
- 次指标为 SPL、nDTW、sDTW、NE、曾到达、误停、超时、受阻、S2 调用及耗时。单列起始距离至少 10 m 的子组。策略失败进分母，文件损坏和进程崩溃另列并恢复。主验证集不调参。拆分准确率、几何一致性和实际成功率分别陈述。

## 防止中断造成重复执行

- **计算进程**。用独立的 `screen -S vln-eval` 承载本次有时限的单次评测。按 Ctrl+A 再按 D 分离。重新 SSH 后用 `screen -ls`、`screen -r vln-eval` 和日志核对。不要把第二个评测启动在同一张卡上。Screen 只能让进程在终端断开后继续，实例重启或释放仍会终止。通过作业本身的时限约束计算，预留落盘时间。
- **实验状态**。每回合独立写盘。每批或约 30 分钟更新 `results/dualvln/round4/STATE.md`。写明原始截止时间、剩余预算、Git 提交、配置和样本哈希、GPU 进程 ID、日志路径、完整配对数量、未解决问题和下一条精确命令。相同任务、序号和配置才用执行器的 `--resume`。变更参数时另建目录。
- **Git**。按采样接口与测试、冻结协议、实验结果和报告分开提交。先 `git status --short`，仅添加本轮指定文件，执行 `git diff --cached --check`。不提交数据、画面、权重、访问令牌或原始会话日志。未经授权不要向外推送。服务器被释放前另行保留经核验的 Git bundle 和授权范围内的成果。
- **对话**。优先 `screen -r vln-control`。若 CLI 已退出，在原目录用 `codex resume` 选择确切会话，或 `codex resume <会话ID>`。检查 `/goal` 状态，必要时 `/goal resume`。先核对作业是否已经完成，再决定是否续跑。对话、进程和检查点需要分别恢复。到期卡、计费等有硬截止的账户操作应提前单独处理并核对回执。

### 用非交互命令做单独审计

适用于服务器安装了 CLI 且已认证的情形。下面仅进行只读复核。每次保存到新目录，原始日志可能包含本机路径和命令输出，避免公开分享。日志中的 `thread.started` 含会话 ID，便于指定 ID 继续。不要同时启动两个写同一实验目录的代理。[官方非交互指南](https://learn.chatgpt.com/docs/non-interactive-mode)

```bash
cd /root/autodl-tmp/vln/InternNav-RL
umask 077
mkdir -p results/dualvln
audit=$(mktemp -d results/dualvln/audit.XXXXXXXX)
codex exec --sandbox read-only --json -o "$audit/final.md" \
  '只读核对 docs/dualvln/closed_loop_results.md 和 docs/dualvln/recorded_results.json 内 ce_distant 的成功数、SR 和配对区间，列出差异。' \
  > "$audit/events.jsonl" 2> "$audit/stderr.log"
echo "Exit code $?"
grep -m1 '"thread.started"' "$audit/events.jsonl"
```

如需继续这一条非交互会话，保持原来的 `audit` 路径，并将 ID 替换成日志中的实际值。

```bash
codex exec --sandbox read-only --json -o "$audit/followup.md" resume '<会话ID>' \
  '继续核对 SPL 和 nDTW，解释场景等权与原始计数的区别。' \
  > "$audit/followup.jsonl" 2> "$audit/followup.stderr.log"
```
