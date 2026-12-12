# DualVLN 闭环规划试验记录

2026-12-12 · 基于 `906072c` · [训练与复现](closed_loop_vln.md)

## 数据和协议

使用官方 InternVLA-N1-DualVLN 分片权重，GPU 为一张 NVIDIA GeForce RTX 5090 D。数据取自公开的 [ALFRED 图像归档](https://huggingface.co/datasets/bosungkim/alfred-small-img) 和 [轨迹归档](https://huggingface.co/datasets/bosungkim/alfred-small-traj)。仅取 `train-000001.tar` 至 `train-000004.tar` 和 `small-traj.zip`。这是合成室内环境的示范回放。没有使用 MP3D 或实机接触数据。

```bash
python -m scripts.dataset_converters.alfred_goal_pilot \
  --source /path/to/archives --holdout-scene FloorPlan8 --output data/pilot
```

仅抽取 GotoLocation 导航段。目标来自该段的目标物体，连续同类平移动作和旋转动作转成短英文模板。每个动作组用动作前一帧，完成时用该段结束帧。忽略操作和相机俯仰。训练段来自 FloorPlan15 的 3 条示范，9 段、45 个决策。留出段来自 FloorPlan8 的 1 条示范，4 段、14 个决策。两个场景的目标类别不同，场景和类别的影响无法分离。没有不可达样本，也没有跨房间的人工语义拆分监督。

训练使用 rank 8、学习率 0.0001、3 轮、种子 0，共 135 次更新。评估把示范历史喂给模型，使用贪心解码。`NEXT` 只计为动作类别，只有内容也一致时才是文本完全匹配。恒输出 `NEXT` 就有 10/14 的类别准确率。图像对照将 14 次观察循环移位 7 位。目的地对照按输入顺序将每个目标换成另一目标，保持图像和示范历史不变。

## 目标规划器

| 输入和权重 | 答案 CE ↓ | 合法格式 | 动作类别正确 | NEXT 文本完全匹配 | 正确识别结束 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 冻结基座 | 10.2911 | 0/14 | 0/14 | 0/10 | 0/4 |
| LoRA 种子 0 | 0.5669 | 14/14 | 11/14 | 2/10 | 1/4 |
| LoRA 种子 1 | 0.6402 | 14/14 | 11/14 | 4/10 | 1/4 |
| LoRA 种子 2 | 0.6989 | 14/14 | 11/14 | 2/10 | 1/4 |
| 种子 0，替换图像 | 0.6762 | 14/14 | 11/14 | 2/10 | 1/4 |
| 种子 0，替换目标 | 0.6750 | 14/14 | 10/14 | 1/10 | 1/4 |
| 种子 0，移除历史 | 0.7506 | 14/14 | 11/14 | 2/10 | 1/4 |

CE 对每个答案的 token 求均值后按决策等权平均。未训练的 DualVLN 在新提示下仍倾向生成原有方向符号，因此第一行只说明新协议的适配难度。没有用基座协议失败推断原导航系统的成功率。三个种子均只声明一次完成，错过其余三个终点。整体文本完全匹配分别为 3/14、5/14 和 3/14。四段示范中没有任何一段的全部决策都匹配。

种子 0 的训练 CE 依次为 8.7234、4.5427、0.6578。替换图像、替换目标和移除历史依次改变了 6、5 和 6 个生成结果。预测对输入敏感，但换图并未降低总体匹配数。例如前往灶台的示范要求在第二步左转，模型继续让机器人直走，到终点后仍要求直走。该模型适合验证调用接口，可靠的跨房间任务分解仍须训练和检验。

## System 1 稳态延迟

4 个目标分别使用第一张相机图和原始目的地。System 2 每个目标运行一次，产生真实的 4 个轨迹查询状态。这四次生成的文本均是方向符号，未生成像素航点。每个目标对 12 个噪声种子分别采样，每次 32 条候选、10 步流积分。每种模式先预热 3 次，按种子交错测试普通执行和图回放，同步 GPU 后计时。下表每行 48 次，吞吐按平均耗时取倒数。计时含 S1 图像特征和轨迹生成，不含高层规划、S2、传输和控制。

| 执行方式 | 中位 ms | P95 ms | 次/秒 |
| --- | ---: | ---: | ---: |
| 原双分支，第一轮 | 125.43 | 141.19 | 7.83 |
| 仅积分图，双分支 | 35.93 | 37.85 | 27.70 |
| 仅积分图，单分支 | 29.70 | 31.00 | 33.58 |
| 原双分支，第二轮 | 119.06 | 120.94 | 8.41 |
| RGB 和积分图，双分支 | 31.22 | 31.27 | 32.03 |
| 单分支，第二轮普通执行 | 117.67 | 122.18 | 8.46 |
| RGB 和积分图，单分支 | 25.08 | 25.11 | 39.90 |

第二轮同时移除了冗余的 RGB 模块 dtype 转换。每轮相同分支模式下，配对图回放与普通执行的采样增量最大绝对差为 0。guidance scale 为 1 时使用单分支可进一步提速，受有限精度影响，配对候选轨迹在各步的 XY 平均偏差为 3.12 mm。该偏差需要在真实路径上复核。

## 静止时的轨迹衔接

对同一批双分支输出反复选轨，上一时刻到当前时刻里程计保持零变化。在 44 对共同有效相邻预测上比较 0.5 m 前缀中的 10 个等弧长位置。

| 轨迹策略 | 共同前缀平均偏差 | 终点到原点平均距离 |
| --- | ---: | ---: |
| 原始样本均值 | 5.41 cm | 1.433 m |
| 仅选中心候选 | 18.32 cm | 1.406 m |
| 加入历史前缀评分与混合 | 2.01 cm | 1.465 m |

只选中心候选会增加静止抖动。该试验支持在固定条件下引入前缀约束。它没有模拟运动、障碍变化或新规划要求突然转向的情形。

## 完整模型的异步回放

每段从一次全新任务状态开始，使用种子 0 的高层适配器，固定该段首帧和零里程计。每种模式均使用 4 段。计时从发出目标开始，到最后一次返回为止，包含规划、图捕获、等待和选轨，排除载入权重、结束后的后台清理、网络、相机和物理执行。程序在冷启动或过期后等当前后台作业结束，避免把轮询次数当作工作量。所有段在时间窗结束时仍处于运行状态。

短窗每段 24 次调用，未开图时平均输出 5.55 Hz，积分图为 16.17 Hz，积分图加连续性为 15.68 Hz，双图为 18.07 Hz，双图加单分支为 19.92 Hz。各模式均输出 92 条轨迹。此时积分图的共同路径诊断由 8.75 cm 变为加入连续性后的 8.83 cm，没有复现固定条件回放的优势。此处统计的是不同异步执行中的最多 1 m 可对齐前缀，噪声和 S2 刷新时刻可能不同。

下表把每段延长到 120 次调用。均启用 RGB 与流积分图。更新频率只计实际发出轨迹所用的不同 S2 计划，每个计划重复使用只计一次。年龄只统计已发出轨迹，先计算每段 P95 再对 4 段取平均。超龄比例按全部 480 次调用统计。

| 设置 | 轨迹输出 Hz | 所用计划更新 Hz | 计划年龄 P95 ms | 超龄保持 | 前缀偏差 cm |
| --- | ---: | ---: | ---: | ---: | ---: |
| 双分支 | 24.94 | 0.21 | 4305 | 0/480 | 8.57 |
| 单分支 | 29.49 | 0.25 | 3619 | 0/480 | 8.58 |
| 单分支和衔接 | 28.21 | 0.24 | 3786 | 0/480 | 7.89 |
| 单分支，750 ms | 11.82 | 1.66 | 736 | 61/480 | 4.74 |
| 单分支，1500 ms | 21.46 | 0.82 | 1445 | 17/480 | 5.83 |
| 单分支，1500 ms 和衔接 | 19.84 | 0.89 | 1453 | 21/480 | 5.19 |

不限龄时每段只有首个 S2 计划用于输出，其余推理尚未交付就到达了回放窗口末尾。仅根据 S1 吞吐选配置会掩盖这个问题。限龄实验体现了等待新计划带来的代价，数值依赖 GPU、更新周期和输入负载。相机没有移动，不能凭这一结果选择机器人运行的时限，也不能据此宣称已实现 30 Hz 的真实闭环。要同时对照前缀误差、进度、途经障碍和失败率。

## 复测局部轨迹和异步调用

在仓库根目录用[训练说明](closed_loop_vln.md)中的 `MODEL` 和适配器。第一次运行不设置任何加速、选轨或目标适配器开关。首帧条件由完整模型生成。以下命令在没有机器人连接时也能运行。

```bash
python -m scripts.eval.benchmark_dualvln_replans --model "$MODEL" \
  --episodes data/pilot/holdout.jsonl --output outputs/replan
export INTERNVL_GOAL_LORA="$PWD/outputs/goal_pilot.pt"
for graph in 0 1
do
  INTERNVL_S1_CUDA_GRAPH=$graph python -m scripts.eval.probe_goal_stream \
    --model "$MODEL" --episodes data/pilot/holdout.jsonl \
    --output "outputs/stream$graph.jsonl" --ticks 24
done
INTERNVL_TRAJECTORY_CONFIG=scripts/eval/configs/nextdit_trajectory_continuity.json \
  INTERNVL_S1_CUDA_GRAPH=1 python -m scripts.eval.probe_goal_stream \
  --model "$MODEL" --episodes data/pilot/holdout.jsonl \
  --output outputs/stream-cont.jsonl --ticks 24
python -m scripts.eval.aggregate_navigation --variant original=outputs/stream0.jsonl \
  --variant graph=outputs/stream1.jsonl --variant continuity=outputs/stream-cont.jsonl \
  --baseline original --cluster-key scene_id --output outputs/stream-summary.json
```

复跑双图测时，在 `benchmark_dualvln_replans` 命令前加 `INTERNVL_S1_RGB_GRAPH=1`，另指定 `--output outputs/rgb`。120 次的组合实验使用下面的命令。移除最后的轨迹配置即可单独测限龄。按表调整限龄或取消该变量，关闭 `INTERNVL_S1_FAST_PATH` 可复测双分支。

```bash
INTERNVL_S1_CUDA_GRAPH=1 INTERNVL_S1_RGB_GRAPH=1 INTERNVL_S1_FAST_PATH=1 \
  INTERNVL_S2_MAX_AGE_MS=1500 \
  INTERNVL_TRAJECTORY_CONFIG=scripts/eval/configs/nextdit_trajectory_continuity.json \
  python -m scripts.eval.probe_goal_stream --model "$MODEL" \
  --episodes data/pilot/holdout.jsonl --output outputs/age-cont.jsonl --ticks 120
```

[机器可读的实验摘要](closed_loop_pilot.json)包括输入文件摘要、三组适配器摘要、动作类别、运行时对照和场景覆盖。运行 `python -m pytest -q tests/unit_test`，服务器 GPU 环境 105 项通过，Windows CPU 环境 102 项通过、3 项 CUDA 测试跳过。

## 视觉记忆

运行 `python -m scripts.eval.probe_visual_history --frames 10000`。同一时间线首帧固定为锚帧，每 16 帧及序列末尾采样，比较 2500 个非锚帧时间点。全量缓存末尾有 10000 帧，有界缓存有 71 帧。按每帧 384×384×3 字节计算，对应 4423.68 MB 和 31.41 MB。只估算 RGB 字节，不含 PIL 对象、特征和 KV 缓存。采样时间点相对精确均匀采样的绝对偏差 P95 为 126 帧，按当时已经历的帧数归一化后 P95 是 2.67%。长时间回看可能错过关键区域，需要配对的实际长任务验证。

## STEPP 教师代价蒸馏

用原项目已有的 9 张 RGB 和同名 `*_baseline.npy` 原始 MSE 图。用官方 RGB 主干以 FP32 抽取 224×224 的 patch 特征，教师代价截断后除以 10，覆盖率不足 80% 的 patch 排除。文件名分组为 `images (1)` 至 `images (4)` 训练，`images (5)` 和 `images` 验证，`office`、`office2`、`office3` 留出。物理场景身份未核验。训练 20 轮，随机种子 0，教师类别阈值 0.5，学生阈值仅在验证分组确定为 0.4591。训练集有 1021 个有效 patch。

| 数据 | 有效 patch | 常数预测 MAE | 风险头 MAE | 教师高代价被放行 | 教师低代价被拒绝 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 验证 | 512 | 0.0988 | 0.1322 | 4/89 | 204/423 |
| 留出 | 753 | 0.1385 | 0.1047 | 38/249 | 197/504 |

部署路径重新加载头权重后，留出 MAE 为 0.104748。相邻 patch 相关性很强，不能把它们当作独立场景。基线用训练集教师均值 0.3957。验证分组的退化及较高的误拒比例意味着尚不适合启用该检查点控制机器人。需要匹配相机视野的投影标定、独立几何真值和运动回放。以上比率只针对教师代理标签。

## 结论边界

本轮没有获得可用的许可场景和闭环位姿记录，无法报告导航 SR、SPL、碰撞率或动态避障能力。一个留出场景无法估计跨场景置信区间。正式实验应锁定未见物理场景与固定预算，分离调参集和最终测试集，使用多个训练种子和配对路线。[评估协议](navigation_evaluation.md)列出了记录格式、有效样本数和按场景重采样的方法。
