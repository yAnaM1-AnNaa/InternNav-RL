# InternNav-RL 早期实验交接存档

2026 年 12 月 13 日 00:25 的历史快照。以下截止时间、队列和操作示例已经过期。接手前先读仓库根目录的 AGENTS.md 和新的研究交接。

## 当时的研究范围

早期工作覆盖自动子任务拆分、录像评测与可交互场景验证。下文保留技术背景和当时的故障记录。

## 1　前五分钟

### 最新断点，先看这里

- **第一组已跑完。** 00:23:43 `final2.sh` 退出，`geval/summary.json` 和 `metrics/subtask_transfer.json` 已从服务器取回，并逐一核对 SHA-256。逐帧 `geval/predictions.jsonl` 仍在服务器。54 条路线、145 个应继续前进的决策，短目标直接送入 N1 有 136 个轨迹输出，配对 LoRA 生成子任务后只有 98 个，42 个被提前宣告 DONE。四种方法共同可比的 96 个决策，0.5 m 专家误差为直达 19.38 cm、自动拆分 19.20 cm，配对差的 95% 区间跨零。优先解决过早终止和拒绝后的重新观察。
- **第二组正在跑。** 00:23:53 复核清单已冻结全部 5 个新场景，`confirmation.sh` 已进入 motion，00:24:58 首臂 t10 已完成 11 条。不要重跑 prepare 或 motion。第三组 `extra3.sh` 等待中。
- 早期运行时已建立的 SSH 会话可用，部分新连接在握手阶段超时。远端作业状态需依据实时进程、退出码和产物确认。

### 本地工作树

Windows PowerShell 直接在这个目录启动 CLI。若在 WSL 内启动，对应路径通常是 `/mnt/e/vs_projects/InternNav-RL-research`，Windows 的虚拟环境不能当作 Linux Python 使用。先在 Windows 工作树完成 Git 操作最稳妥。

```powershell
Set-Location -LiteralPath 'E:\vs_projects\InternNav-RL-research'
git status --short --branch
git worktree list
git log -8 --oneline
git diff --stat c335a4d..HEAD
```

- 当时使用本地分支研究，代码版本为原始提交 `66226c0`。
- 其它开发工作树独立于本次实验。旧路径仅用于定位历史资料。
- `E:\vs_projects\vln-run-ARCHIVE` 是本轮临时归档、测试和传输目录。`results/dualvln` 是研究树下被 Git 忽略的本地结果和权重。换机器只克隆代码拿不到它们。
- 先读 [研究综述](dualvln_research.md)、[复现协议](dualvln/protocol.md)、[场景审计](dualvln/data_audit.json)。`docs/closed_loop_pilot.md` 是此前极小 ALFRED 先导，不能混进本轮 MP3D 数字。

### SSH 和环境

```powershell
ssh -p "$VLN_SSH_PORT" "$VLN_SSH_TARGET"
```

`VLN_SSH_PORT` 与 `VLN_SSH_TARGET` 使用当前获授权实例的端口与登录目标。保留主机密钥检查。请勿将密码或令牌放入文件、参数或日志。

以下只在远端 Bash 运行。先确认机器、当前作业和剩余时间，再决定是否追加实验。

```bash
cd /root/autodl-tmp/vln
if [ -f /tmp/navenv_ARCHIVE ]; then
  source setup_r2
else
  export HF_HOME="$PWD/cache/hf" PYTHONPATH="$PWD/src"
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
  export MODEL="$PWD/models/InternVLA-N1-DualVLN" INTERNVL_ATTN_IMPLEMENTATION=sdpa
  export OUT="$PWD/outputs/round2"
fi
TZ=Asia/Shanghai date
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
df -h .
ps -p 32586,33502,46679,45438 -o pid,ppid,etime,stat,args
ps -eo pid,ppid,etime,stat,args | grep -E '[s]cripts.eval|[s]cripts.train|[i]ros_stepp|[c]onfirm_irostraj'
for f in move_test afterm finaltransfer geval gtf confirmation extra3 floor; do
  if [ -f "$OUT/$f.log" ]; then echo "=== $f"; tail -n 5 "$OUT/$f.log" | cut -c1-190; fi
done
wc -l "$OUT/geval/predictions.jsonl"
ls -lh "$OUT/metrics/"*transfer*.json "$OUT/independent/" "$OUT/seed314/" 2>/dev/null
```

服务器为单 RTX 5090 D（约 32 GB），Ubuntu 22.04。原 Conda base 的 `/root/miniconda3/bin/python` 是 3.12.3，PyTorch 2.12.1+cu130，Transformers 4.51.0，Diffusers 0.33.1。用 SDPA。远端 `src` 是代码快照，不是需要执行 git pull 的地方。`setup_r2` 依赖 `/tmp/navenv_ARCHIVE`，重启后可用上方替代。不要把运行中的源码目录整个覆盖。新增研究请放独立目录或增量同步指定文件。Python 优先 Conda、uv。下载前先查已有缓存和环境变量，优先大陆镜像。`cache/slic` 放了 fast-slic 0.4.0，仅 STEPP 提取需要临时置于 PYTHONPATH 前。

## 2　已排队的任务，接手后先核验

三个 Bash 进程按顺序运行，已通过 nohup 与 SSH 分离。PID 是交接时的快照，必须结合命令名判断。父进程可能只在 sleep，真正占卡的是子进程。**前一个进程退出不等于前一个实验成功。** 逐个检查文件是否完整和日志是否报错。不要直接重跑这三个脚本。

| 顺序 | 当时进程 | 负责什么 | 验收位置，相对 `$OUT` |
|---|---|---|---|
| 已完成 | `move_test.sh` 与 `aftermetrics.sh` | 5 组候选、6 组动态时序、独立记忆、配对统计 | `metrics/timing_test.json`、`metrics/joint_t10_prefill--t10m_prefill.json` |
| 1 已完成 | 32586 · `final2.sh` | 两个 LoRA 的灰图和前一决策帧对照，随后子任务迁移 | `geval/summary.json`、`geval/predictions.jsonl` 应有 1,886 行、`metrics/subtask_transfer.json` |
| 2 | 33502 · `confirmation.sh` | 等 1 退出，准备独立场景，种子 314 双臂运动、1° 限制复核、LoRA 复核 | `independent/splits.json`、`independent/{joint,turn}_{original,limited}.json`、`independent/{gint,gdtest}/summary.json` |
| 3 | 46679 · `extra3.sh` | 等 2 退出，额外场景重新转换含相机姿态的 r3、STEPP 缓存和冻结阈值复核，主场景换种子 | `independent/risk_holdout.json`、`independent/tok.log`、`independent/dep.log`、`seed314/{joint,turn}_original.json` |
| 并行下载 | 45438 · `cache/sim/download.py` | 已校验三个 GLB 和 navmesh，仍在取 Habitat-Sim 包 | `/root/autodl-tmp/vln/cache/sim/download.log`、`cache/sim/habitat-sim-*.conda` |

00:14:24 已开始第 1 组重打分，00:20:21 已完成 1,886/1,886 行和 summary.json。00:23:43 subtask_transfer 也已结束，共 54 条 Scored。配对版 LoRA 在首次原始 DONE 即截断口径下，原判、灰图门控、前帧门控的正确完成率分别是 34.4%、25.3%、30.0%，提前接受率 47.3%、23.2%、34.5%，拒绝率 0%、33.2%、17.2%。低误停伴随覆盖代价，保留门控为可选项。`final2.sh` 没有 fail-fast，检查 `geval.log` 与 `gtf.log`。确认 `confirmation.sh` 和 `extra3.sh` 的 DONE 以及各自输出。GPU 空闲时才做新的模型测试，尤其不能和时序基准竞争显卡。

```bash
cat final2.sh confirmation.sh extra3.sh floor.sh
for arm in t10/prefill t4s/prefill t4/prefill t4sa/prefill t10c/cached t10m/prefill; do
  echo "$arm"
  find "$OUT/$arm" -maxdepth 1 -name '*.json' | wc -l
done
tail -n 12 "$OUT/independent/report.log" 2>/dev/null
ls -lh "$OUT/independent/"{gint,gdtest}/*.json "$OUT/metrics/subtask_transfer.json" 2>/dev/null
```

发生错误时只重跑出错子命令。`src/scripts/eval/confirm_irostraj.sh` 的 `prepare` 冻结清单，`motion` 带 --resume，`report` 只算 CPU 指标，`goal` 用两份冻结 LoRA，`reseed` 复跑第一组场景。不要改动实验定义来使数字好看。若 `data/g3` 已存在，检查其审计，避免重复覆盖。孤立跑新命令时确认路径和日志名称不冲突。

## 3　已经完成的研究和不能越过的证据边界

原型来自 [DualVLN](https://arxiv.org/abs/2512.08186)，权重为 [InternVLA-N1-DualVLN](https://huggingface.co/InternRobotics/InternVLA-N1-DualVLN)。使用 [IROS VLN-PE R2R](https://huggingface.co/datasets/InternRobotics/IROS-2025-Challenge-Nav) 的 MP3D 录像、FGR2R 和连接图。所有数据均来自官方训练分区。拟合 14 场景，开发 4，首轮留出 7，工程校验 1。另 5 个预分配训练场景训练时未下载完成，本轮所有模型均未用它们训练，随后全部下载、校验并解包，专供追加复核。以 `docs/dualvln/data_audit.json` 的实际训练清单为准，不能直接用完整 train 列表重训后再宣称这 5 个独立。

**当前本体是固定专家观察下的因果回放。不能报官方闭环 SR、SPL、实机碰撞率或已经达到 CCF B/C 录用标准。** 专家后续位姿只进入训练标签和离线评估。非 STOP 的箭头也送 DiT，属于候选质量探测，不能混称原生控制器。用户要求的自动子任务拆分必须保留，不能简化成手工子句输入或替换成仅调 MPC。

| 方向 | 已确认的数据与判断 |
|---|---|
| 高层 | 14 场景、246 条物理路线、510 个指令、1,844 决策，rank 8 Q/V LoRA，两轮。对照增加 277 对视觉反事实排序。7 场景 125 路线 254 指令，自历史首次 DONE 恰在终点 29.2% → 34.4%，95% 配对区间为 +2.21 至 +8.49 个百分点。提前结束 52.7% → 47.3%。方向词匹配只有 3.9%。 |
| 自研完成核验 | 相同目标、相同历史、相同 STOP，换成末段未动图。末段净位移 ≥2 m 的 94 条路线两图均答对 18.1% → 29.6%，全体 125 条为 12.3% → 18.7%，全体差值区间跨零。生产判定被拒时 BLOCKED，必须优先看 `stop_on_first_done`，不能把继续读后续专家图的成功算作已执行成功。 |
| 轨迹 | 42 路线 3,665 帧。独立 10 步 vs 4 步共享高斯噪声 + 位姿重投影自适应衔接。0.5 m 衔接误差 4.076 → 2.946 cm，下降 27.7%。专家误差 6.103 → 6.108 cm。即将转弯时航向误差 53.26° → 54.82°。以 1° 约束作后续独立试验，见提交 8bde24e。 |
| 高频链路 | 14 路线、每条 7 秒，同卡动态回放。基准 → 共享四步加快照和衔接，S1 28.58 → 25.90 Hz，新计划 0.337 → 2.296 Hz，源观测年龄 P95 4,813 → 965 ms，750 ms 覆盖 7.2% → 57.1%。38 Hz 轮询时 33.71 Hz，但计划更新变慢，独立 RGB 仍约 5.93 Hz。以上无高层 LoRA、风险和记忆并发负载。 |
| 记忆 | path FIFO 4、latent FIFO 8、不补零、4 个新的 learned queries。绝对不以上一轮输出初始化下一轮 query。CFM 训练 601 更新。隔离分支保留帧的回复类别一致，留出衔接误差 4.147 → 4.850 cm、专家误差 6.177 → 6.670 cm。暂不开默认。cached 查询变体也不可当作无损加速，像素回复消失。 |
| 风险 | 当前图在该相机几何下看不到候选最前方 0.5 m。2 s 历史补回后，默认路径前 0.5 m 里 60.2% 足迹点得到同步深度佐证。原版 STEPP MLP 直接接 Sys1，教师高代价 AUROC 0.444，轻量头 0.879。在深度提前表面代理上直连 0.743，轻量头 0.876，融合 0.847。融合相对轻量头的遮挡检出 34.4% → 54.3%，地面误拦 1.13% → 5.17%。目前仅可选。 |

本轮记录的 `stepp/head.pt` 与发布版原 MLP 均不同于另训的 Depth Anything 专用 STEPP 头。

## 4　入口、数据和本地验收

| 工作 | 仓库入口或远端产物 |
|---|---|
| 高层在线规划与完成门控 | `internnav/model/utils/goal_planner.py`，`goal_lora.py`，`internnav/evaluator/vln_distributed_evaluator.py`，`scripts/realworld/http_internvla_server.py`。`INTERNVL_GOAL_MODE=closed_loop`，`INTERNVL_GOAL_LORA="$OUT/goal_pair.pt"`，`INTERNVL_VERIFY_GOAL_DONE=previous` 或 `gray`，默认 0。此表只是开关说明，不要在所有实验上全局导出。 |
| 训练和验证 | `scripts/train/train_goal_lora.py`、`scripts/train/goal_completion.py`、`scripts/eval/goal_diagnostics.py`、`goal_interventions.py`、`goal_evidence.py`、`subtask_transfer.py`。注意 `subtask_transfer` 逐决策帧比较 direct、generated、expert_subtask、full_r2r，按同一有效样本和空输出率一起看。 |
| 轨迹与系统时序 | `scripts/eval/run_irostraj_benchmark.sh`、`confirm_irostraj.sh`、`paired_prefix.py`、`trajectory_lag.py`、`probe_goal_stream.py`、`summarize_streams.py`、`internnav/model/utils/adaptive_prefix.py`。`joint_*.json` 的主比较位于 `strata.all.{prefix_error_m,expert_error_m}.differences.b_adaptive_prefix_minus_a_default_mean`。 |
| 风险 | `scripts/eval/direct_stepp.py`、`stepp_factors.py`、`iros_depth_audit.py`、`iros_risk_transfer.py`、`internnav/model/utils/trajectory_selection.py`、`risk_calibration.py`。校准冻结在 `$OUT/stepp/floor.json`，融合使用 `risk.head_type=calibrated_fusion` 和 `head/direct_head/calibration` 三个文件路径。仅对验证过的相机外参、底盘和静态地面假设开启。 |
| 远端原始数据 | `data/iros` 里的 SHA 已验证归档、FGR2R 和 connectivity。`data/r2` 含 RGB、深度、实测姿态。`data/r3` 是相机四元数版本。`data/g2` 原始主实验清单，`data/g3` 由复核队列生成。`data/risk/{train,dev,test}` 缓存对应图像和两个编码器输出，`data/risk_extra` 是独立复核。 |
| 本地结果 | `E:\vs_projects\InternNav-RL-research\results\dualvln`。`goal1.pt` 基线、`goal_pair.pt` 配对、`memory.safetensors`、`stepp/head.pt` 与 `stepp/floor.json` 已下载。前三者 SHA-256 前缀分别为 `d9079a126e947b`、`aff7880fa59125`、`8e38fa404cae58`。 |
| 可视化 | 浏览器打开 `results/dualvln/dualvln_replay.html` 和 `results/dualvln/goal_cases.html`。前者 42 路线逐帧播放，后者有 254 条指令、125 条路线、308 张实际帧，支持改善与失败例筛选。素材在 `E:\vs_projects\vln-run-ARCHIVE\traces.json.gz` 与 `views.tar`。原始图和包含原图的 HTML 仅供本地研究，不提交 Git，不公开分发。 |

Windows 完整单测已跑出 **292 passed, 4 skipped**，记录在 `E:\vs_projects\vln-run-ARCHIVE\unit-cli.log`。4 个跳过项为 CUDA 专项。服务器上较早一轮 243 通过、1 失败，源于 SciPy 1.18 对单轴角数组的形状要求。已改成 `angles[:, None]` 并同步。最新全量 CUDA 测试需要等队列完成后再跑。以下给每轮分配独立临时目录。

```powershell
Set-Location -LiteralPath 'E:\vs_projects\InternNav-RL-research'
$py = Join-Path $env:TEMP "internnav-goal-py311\Scripts\python.exe"
$env:Path = ($env:Path.Split(';') | Where-Object { $_ -notlike '*Anaconda*' }) -join ';'
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '2'
$env:HF_HUB_OFFLINE = '1'
$env:TEMP = 'E:\vs_projects\vln-run-ARCHIVE\test-tmp'
$env:TMP = $env:TEMP
$env:TMPDIR = $env:TEMP
& $py -m pytest -q tests/unit_test --basetemp "$env:TEMP\cli-$([guid]::NewGuid().ToString('N'))"
```

```bash
# 在服务器 /root/autodl-tmp/vln 下，确认无计时任务或 GPU 争用
(cd src && PYTHONPATH="$PWD:/root/autodl-tmp/vln/cache/slic" python -m pytest -q tests/unit_test) > "$OUT/unit-cli-gpu.log" 2>&1
tail -n 14 "$OUT/unit-cli-gpu.log"
```

代码快照中未包含整个 Git 历史。需要增量更新某个文件时，Windows 上从研究树用 `tar.exe -czf` 打指定相对路径，`scp -P 36796` 上传到 `/root/autodl-tmp/vln/`，服务器先 `tar -tzf` 核对清单，确认没有运行中会受影响的模块后再解到 `src`。不要把本地未跟踪权重或完整仓库上传覆盖。

## 5　接下来按证据价值排序

1. **先收齐队列及坏例。** 优先看 `geval/summary.json`、`metrics/subtask_transfer.json` 和 5 场景复核。若生成子任务与直接给短目标相比没有改善，应明确报告。分开统计过早完成、未完成、被门控拒绝和真实终点接受。独立场景用于复核，不能继续用它选超参再称独立。将结果追加到 `docs/dualvln_research.md`。
2. **建立会改变下一帧的闭环。** 新代码 `scripts/eval/hab_bridge.py` 是隔离的 Habitat-Sim 子进程接口，`scripts/eval/gs_camera.py` 是高斯场景渲染包装。两者已同步到服务器，前者仅经过模拟 PathFinder 和通信测试，后者仅经过数值、坐标和 SH 测试。真实 GLB/GS 首帧、控制与导航成功率尚未验证。先做最小 GLB 试验，再扩展正式任务。不能把新建场景称为 MP3D val-unseen。
3. **验证自动拆分。** 相同起点、相同地图、只给不同目标的成对任务。主组用短目标 → LoRA NEXT → 冻结 N1/DiT → 真实执行反馈 → 下一次 LoRA。控制组用短目标直达、专家子句上限、置换目标、自历史与无历史。只向策略提供当前画面、已执行的历史和允许的相对里程。禁止把目标真值位置、最短路或未来帧放进模型输入。目标含义必须能从场景核验，不能只用 PointNav 坐标冒充语言目标。真实 STOP 计算测地成功率、SPL、NE、超时、误停、受阻、恢复和每秒有效新计划。记下试验规模、失败和拒绝，不能只筛成功轨迹。
4. **若还有空余 GPU 时段**，优先对主要 LoRA 目标做独立训练种子复核，明确区分噪声换种子与模型重新训练。再验证是否能用真实受阻反馈纠正历史捷径。先用开发集做可行性判断，尚未观察的额外测试才可作独立结论。不要把只跑过单测的实现称为有效改进。

### Habitat 具体接手步骤

`cache/sim/env/bin/python` 为独立 Conda 3.9，NumPy 1.26.4、quaternion、SciPy、Numba 等已经安装，详情在 `cache/sim/conda.sh` 和 `cache/sim/setup.log`。模型继续使用原 3.12。已取得 [官方测试场景](https://huggingface.co/datasets/ai-habitat/habitat_test_scenes/tree/main) apartment_1、skokloster-castle、van-gogh-room 的 GLB 与 navmesh。官方 [Habitat-Sim 0.3.3 无桌面包](https://anaconda.org/aihabitat/habitat-sim/files?version=0.3.3) 由 `cache/sim/download.py` 下载并与 `cache/sim/repo.json` 校验，完整包 195,126,425 字节。00:25 尚是约 154 MiB 的 .part 文件。等出现已校验的 .conda 正式文件再安装，勿把临时文件当成完成。没有 Vulkan ICD，有 EGL NVIDIA、GLX 和 CUDA 13.0 编译器。下面是待验证命令，按实际依赖处理，不能更改原 N1 环境的 Torch 版本。

```bash
cd /root/autodl-tmp/vln
tail -n 10 cache/sim/download.log
ls -lh cache/sim/habitat-sim-* data/hab/*
# 仅对校验完成的正式包，在独立环境里安装
pkg=$(find "$PWD/cache/sim" -maxdepth 1 -name 'habitat-sim-0.3.3-py3.9_headless_linux_*.conda' -print -quit)
if [ -n "$pkg" ]; then
  CONDA_PKGS_DIRS="$PWD/cache/sim/pkgs" conda install -y -p "$PWD/cache/sim/env" --offline --no-deps "$pkg"
  cache/sim/env/bin/python -c 'import habitat_sim; print(habitat_sim.__file__)'
fi
```

如缺动态库只向该隔离环境补齐依赖，核对 EGL 设备映射。先让 PathFinder 读 .navmesh，随后渲染 RGB-D。注意 IROS 的平面坐标为 XY，Habitat 为 Y-up、水平 XZ，零航向朝 −Z，四元数为 xyzw。不要与 IROS 的 wxyz 混用。若测试真实 GLB，独立进程需要可见 GPU。

```bash
python - <<'PY'
from scripts.eval.hab_bridge import HabitatBridge
with HabitatBridge('cache/sim/env/bin/python', 'data/hab/apartment_1.navmesh',
                   'data/hab/apartment_1.glb', width=640, height=480, hfov=79) as sim:
    pair = sim.sample_pair(42, min_distance=4, max_distance=10)
    print(pair)
    sim.reset(pair['start'])
    print({name: array.shape for name, array in sim.observe().items()})
    print(sim.step('turn_left'))
    print(sim.step('move_forward'))
PY
```

进阶备选为 [Habitat-GS 官方实现](https://github.com/zju3dv/habitat-gs)、[GS 场景](https://huggingface.co/datasets/RukawaY/gs_scenes) 和 [原始评测配置](https://huggingface.co/datasets/RukawaY/gs_scenes/blob/main/configs/vln_gs_eval.yaml)。先检查许可与任务格式。GS 权重、验证集和 gsplat 目前尚未安装。可以仅选单个有对应英文指令的场景做端到端烟测。通过 `HabitatBridge(scene=None, ...)` 模式管理 navmesh，`GaussianRenderer.render(position_xyz, orientation_xyzw)` 需要相机世界姿态，必须加传感器高度并组合俯仰。不能直接把身体位置当相机。静态自建渲染不能宣称复现官方动态人物任务。

## 6　收尾与交付

已完成的结果大多在本地，五场景复核及后续的远端产物需要在各阶段完成后拉回。先确认时间、文件完备性及日志。建议新建带时间戳的快照，避免覆盖现有版本。

```bash
cd /root/autodl-tmp/vln
# 确保本会话已按第 1 节设置 OUT
snapshot="cli-results-$(TZ=Asia/Shanghai date +%Y%m%d-%H%M%S).tgz"
(
  cd "$OUT" || exit 1
  shopt -s nullglob
  paths=(metrics/*.json lat_test/*.jsonl geval/*.json* independent/*.json independent/gint/*.json* independent/gdtest/*.json* seed314/*.json stepp/floor.json *.log)
  tar -czf "/root/autodl-tmp/vln/$snapshot" -- "${paths[@]}"
)
sha256sum "$snapshot"
```

```powershell
# 用上一步实际输出的文件名替换本行
$name = 'cli-results-YYYYMMDD-HHMMSS.tgz'
$dst = Join-Path 'E:\vs_projects\vln-run-ARCHIVE' $name
scp -P $env:VLN_SSH_PORT "$($env:VLN_SSH_TARGET):/root/autodl-tmp/vln/$name" $dst
Get-FileHash -Algorithm SHA256 -LiteralPath $dst
$folder = Join-Path 'E:\vs_projects\InternNav-RL-research\results\dualvln' ([IO.Path]::GetFileNameWithoutExtension($name))
New-Item -ItemType Directory -Path $folder
tar.exe -xzf $dst -C $folder
```

交付时写明本地分支、最新提交、训练和推理种子、原始日志与权重位置、闭环是否真的执行、哪些指标退步、哪些结论还需实验。全量 Git diff 检查、CPU/GPU 测试和重点失败案例应可复核。不要上传原始场景、权重、凭据或未经用户确认的 PR。保留服务器工作目录，只有确认属于本轮的作业才可处理，用户未要求关机。
