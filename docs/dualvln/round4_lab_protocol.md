# Habitat-Lab 补充评测方案

北京时间 2026 年 12 月 13 日 12:52。此时主实验正在单卡运行。已在 CPU 上通过 Habitat-Lab 解码 1,839 条原始指令、11 场景，核对了所有场景资产路径。还没有在这个新环境渲染或执行导航。原来的[主实验](round4_protocol.md)和六段清单的评测口径保持不变。

## 采用原生指标

- [Habitat-Lab v0.3.3](https://github.com/facebookresearch/habitat-lab/commit/094d6be2f9d057e4781a68ae792132895fd4d3d0) 和 Habitat-Sim 0.3.3，在单独的 Python 3.9 环境运行。通过 `R2RVLN-v1` 构造数据，指定当前 episode，再执行 `habitat.Env.reset` 和 `habitat.Env.step`。直接取原生 DistanceToGoal、Success、SPL，并用动作日志独立核对。策略只看到起点指令、相机、相对位移和朝向、上次动作反馈。评分端可以读取绝对位置与目标距离。
- 采用 [InternNav R2R 设置](https://github.com/Sage-PhysicalAI/InternNav/blob/main/scripts/eval/configs/vln_r2r.yaml)的 RGB-D 640 × 480、79°、0.25 m 平移和 15° 旋转，传感器高 1.25 m。额外下视和复位每次用 15°，由相机动作实现，单列环境步数。使用原生允许贴墙滑动的设置。模拟器动作上限 5000，另设策略上限。3 m 内必须明确 STOP。超时没有补 STOP，非法规划和受阻计失败。
- 项目 YAML 依赖旧版 Hydra 路径。改用此版本自带的 `benchmark/nav/vln_r2r.yaml`，明确设置上述参数。与[通用 VLN-CE 配置](https://github.com/jacobkrantz/VLN-CE/blob/master/habitat_extensions/config/vlnce_task.yaml)区分，该配置是 224 × 224、90°、500 步。新流程仍采用本项目的同步策略、固定回答后查询、4 次欧拉积分和共享噪声，不能称为逐行复现论文的官方提交。

## 两个控制器

1. `matched` 与主实验的 `bounded` 一样使用五张历史、每块至多四个动作、三次前进受阻结束、120 步。只换原生运行环境和反馈机制。对照自建 Habitat-Sim 控制器的相同路线。运动、渲染和碰撞判定都可能变化，不能把整项差值归因于滑动。
2. `extended` 用 [InternNav 双系统配置](https://github.com/Sage-PhysicalAI/InternNav/blob/main/scripts/eval/configs/habitat_dual_system_cfg.py)的八张历史和最多 500 个决策步，参照[像素跟踪循环](https://github.com/Sage-PhysicalAI/InternNav/blob/main/internnav/habitat_extensions/vln/habitat_vln_evaluator.py)，每个像素目标至多跟踪两块、每块至多四步。按实际新图像重算第二块的 DiT。收到碰撞反馈时丢弃当前块并重新观察，去掉三次碰撞直接终止的规则。不重置已花的动作预算。两控制器之间同时改变了多个条件。在相同轨迹上另算到第 120 步时已显式成功的比例，隔离后续多走步数可以解释的部分。

## 评测次序及判据

先在旧的两条演练路线检查原生度量、停止半径和无串扰。通过后优先完成 `extended` 的 444 条预留路线，每条先取最小整数 ID 指令。按整层次追加另外两种说法和已参与开发的 169 条路线，资源允许时补 `matched` 对照。每组都完整记录执行范围、超时、拒绝和未覆盖的名单。不能按中间 SR 选择路线或阈值。报告传统回合平均数，另按主实验相同的路线内平均、场景等权与 10,000 次成对场景重抽样。所有自建与原生环境的比较仅作探索性敏感度检查。

在通用设置下，若个别场景不能复现起点或轨迹测距异常，优先核验资产、环境版本和相机位置。只有执行器或资源问题才允许重跑，保留异常记录。策略表现不佳无需重跑。

## 开跑前的预算核对

13:08。在启动两种原生图形评测前，检查到 `VisualHistory.select` 默认限制了至多五幅历史图，单独将 `num_history` 设为八不会生效。对 `extended` 显式使用八幅预算，活动路点锚帧计入八幅，旧行为及 `matched` 仍为五幅。每次请求核对实送帧号、顺序、首个像素目标的锚帧、可用张数与最大预算。低头图消耗独立的帧号，不能按动作步数直接当作图像编号。保留 `8b94964` 供比较，原生图形实验在修正后的工作树启动。
