# 从目的地指令到在线子任务

新增了完整英文路线的逐步拆分和起点清单两种适配器。[单张 RGB 试用](dualvln/round3_reproduce.md) · [子任务评测](dualvln/subtask_results.md) · [交互结果](dualvln/closed_loop_results.md)

这个分支在 InternVLA-N1-DualVLN 上加入目标规划器。给出 `Go to the bathroom.` 后，规划器只决定当前的一步。到达局部目标、局部超时或连续三次被风险筛选器拒绝后，系统重新观察并决定下一步。未观测到的房间布局无法由目标文本确定。评估时需要允许探索、恢复和报告受阻。

[小样本实验与失败案例](closed_loop_pilot.md) · [轨迹选择和风险头](nextdit_trajectory_selection.md) · [评估指标](navigation_evaluation.md)

## 1. 任务协议

| 环节 | 实际输入和输出 |
| --- | --- |
| 目标规划 | 当前 RGB、原始目的地和最近 8 次尝试及结果。输出 `NEXT <一句英文导航指令>`、`DONE` 或 `BLOCKED` |
| System 2 | 针对当前子指令生成局部导航结果和 4 个轨迹查询状态。局部 STOP 只结束当前尝试 |
| System 1 | 根据最新可用状态和图像生成一组候选。在有标定时可依据风险剔除候选，用里程计对齐上次路径，再交给原控制器 |
| 结束判定 | 高层 DONE 是完成声明。仿真成功要求同时满足停止、目标半径和有效声明。实机未标注时保留空值 |

输入不包含参考路线、未来帧或目标坐标。计划格式错误、第三次连续重复相同步骤、超出步数和总时间限制都会停止并留下状态。多步 YAML 的 `instructions` 仍可用于固定脚本，不能和 `goal` 混写。脚本拥有额外路线信息，应单独报告。

## 2. 训练高层 LoRA

在仓库根目录运行。`MODEL` 指向包含完整权重、分词器和处理器的 [DualVLN 发布目录](https://modelscope.cn/models/InternRobotics/InternVLA-N1-DualVLN)。GPU 试验使用 PyTorch 2.12.1+cu130、transformers 4.51.0、diffusers 0.33.1、accelerate 1.16.0、safetensors 0.8.0 和 SDPA。推理实验可独立于 Isaac Sim 运行。仿真仍需仓库的仿真环境和场景资产。

每行 JSONL 是一条完整示范。图片相对 JSONL 所在目录，`NEXT` 关联动作执行前的相机帧，`outcome` 在下一次决策时才可见。示意格式如下。

```json
{"episode_id":"kitchen-01","scene_id":"home-a","goal":"Go to the refrigerator.","steps":[{"image":"a/000.jpg","target":"NEXT Walk through the open doorway.","outcome":"stop"},{"image":"a/024.jpg","target":"NEXT Approach the refrigerator on the right.","outcome":"stop"},{"image":"a/043.jpg","target":"DONE"}]}
```

每次尝试标记 `stop`、`step_timeout` 或 `blocked`，最后一张图标注 `DONE` 或 `BLOCKED`。为监督纠错，应包含走错路后恢复、不可达、局部停下但尚未到达的样本。按物理环境划分训练、验证和测试，不要随机打散同一条轨迹的帧。对含多个房间的长程任务，应由标注者独立写出仅含目的地的目标，同时核对每段轨迹和当前视野是否能支持其子指令。

```bash
export MODEL=/path/to/InternVLA-N1-DualVLN
export INTERNVL_ATTN_IMPLEMENTATION=sdpa
python -m scripts.train.train_goal_lora --model "$MODEL" \
  --episodes data/pilot/train.jsonl --rank 8 --epochs 3 --lr 0.0001 --seed 0 \
  --output outputs/goal_pilot.pt
python -m scripts.eval.eval_goal_lora --model "$MODEL" \
  --episodes data/pilot/holdout.jsonl --adapter outputs/goal_pilot.pt \
  --compare-base --output outputs/planning.json
for treatment in rotate-images rotate-goals no-history
do
  python -m scripts.eval.eval_goal_lora --model "$MODEL" \
    --episodes data/pilot/holdout.jsonl --adapter outputs/goal_pilot.pt \
    --control "$treatment" --output "outputs/$treatment.json"
done
```

训练冻结基座，只更新语言解码器各层注意力的 q、v 投影增量。只对答案和 EOS 算交叉熵。在线推理只在高层调用时挂载增量，原有航点推理继续使用原权重。训练脚本每轮写入同一适配器文件。正式调参时须在独立验证集上选检查点。

默认共用导航模型。若单独使用 Qwen2.5-VL 作为规划器，训练和离线评测均指定 `--backend qwen2.5-vl --model <独立模型目录>`。运行时设置 `INTERNVL_GOAL_MODEL`、`INTERNVL_GOAL_BACKEND=qwen2.5-vl` 和 `INTERNVL_GOAL_DEVICE`，并使用在该基座上训练的适配器。显存需容纳两个模型。

## 3. 运行与配对

```bash
export INTERNVL_GOAL_LORA="$PWD/outputs/goal_pilot.pt"
export INTERNVL_EPISODE_LOG="$PWD/logs/planner-{rank}.jsonl"
python -m scripts.realworld.http_internvla_server --model_path "$MODEL" \
  --goal "Go to the bathroom."
```

这个命令启动单机器人 HTTP 服务。测试适配器只用于离线回放。`/eval_dual` 接收 multipart 的 `image`、`depth` 和 `json`，沿用原客户端的深度单位。元数据可传 `{"reset":true,"path_key":"home-a-01-seed0","scene_id":"home-a","odom":[0.0,0.0,0.0]}`。控制端应先在回放环境检查输出。启用连续性后，每帧都要有同一世界坐标系、与采图时间同步的实测 `[x,y,yaw]`，单位为米、米和弧度。缺失时暂停输出。冷启动和计划切换期间的保持指令只表示等待，整条任务终止以 `task_completed` 为准，另看 `goal_status` 判断原因。

仿真示例依赖 MP3D、R2R val_unseen、H1 资产和本地单环境 agent。核对 `h1_internvla_n1_async_cfg.py` 的模型目录和数据目录，分别使用独立的任务日志与 LMDB 目录，避免已完成的 episode 被跳过。关闭可视化后再对比速度。

```bash
INTERNVL_GOAL_MODE=closed_loop INTERNVL_EPISODE_LOG='logs/goal-{rank}.jsonl' \
  python scripts/eval/eval.py --config scripts/eval/configs/h1_internvla_n1_async_cfg.py \
  --instruction_file scripts/eval/configs/goal_smoke.yaml
```

对照条件为 `INTERNVL_GOAL_MODE=direct`，将同一个目标直接交给原导航模型。关掉 `INTERNVL_GOAL_LORA` 可测未训练规划器。场景、初始位姿、任务预算、种子和停止半径要一致。默认 H1 配置为 `robot_flash=True`、`flash_collision=False`，不能用它估计物理碰撞率。需要接触传感器、明确的接触判定及逐步覆盖率。

## 4. 可独立消融的改动

| 功能 | 开关与边界 |
| --- | --- |
| 历史图像 | 默认 `bounded`。第一次得到有效像素航点的帧是唯一锚帧，另取最多 4 张过去的图和当前图。锚帧前最多取 5 张历史图。保留最近 32 帧和最多 64 张更早的代表帧，锚帧独立持有。`INTERNVL_VISUAL_HISTORY_MODE=uniform` 复现全量保存 |
| 前缀与记忆 | `INTERNVL_ENABLE_ANCHOR_PREFIX_CACHE=1` 复用锚帧前缀，指令变化即失效。已有 `INTERNVL_PLANNING_MEMORY_ADAPTER` 需要单独训练的权重。最多 4 个路径记忆、8 个压缩状态，随后是 4 个独立可学习查询。不会拿上一轮输出初始化查询。子任务切换保留同一任务记忆 |
| 轨迹衔接 | `INTERNVL_TRAJECTORY_CONFIG=scripts/eval/configs/nextdit_trajectory_continuity.json`。依据里程计投影旧路径到当前坐标系，对齐剩余弧长，在共同前缀上计分和衰减混合。超过横向偏差门限就放弃先验。没有硬性速度、加速度或动力学连续性保证 |
| STEPP | [联合配置模板](../scripts/eval/configs/nextdit_trajectory_combined.template.json) 中填入风险头、相机投影、底盘半径、可见范围限制和评分长度。删除 `continuity` 可单测风险。混合后的路径须重新通过风险检查。全被拒时保持静止并请求刷新。控制器和 MPC 参数未训练 |
| 异步交接 | 复用当前计划的目标图，NextDiT 跳过未用的深度转换。`INTERNVL_S2_MAX_AGE_MS` 和 `INTERNVL_S2_MAX_AGE_TICKS` 限制计划年龄，默认不设限。过期时等待更新。STOP 优先。实机记录图像需显式开启 `INTERNVL_SAVE_REALWORLD_DEBUG=1` |
| DiT 执行 | `INTERNVL_S1_CUDA_GRAPH=1` 捕获固定形状的流积分，每次更新噪声与条件。同时打开 `INTERNVL_S1_RGB_GRAPH=1` 可捕获 RGB 编码器和重采样器，每次刷新当前 patch。图捕获有冷启动和显存代价。`INTERNVL_S1_FAST_PATH=1` 仅在 guidance scale 等于 1 时省略无条件计算，可能引入数值差异。三项默认关闭 |

## 5. 如何支持论文结论

优先检验“在相同的高层目标和时间预算下，闭环子任务规划能否改善未见场景的长程导航”。对比原目标直输、未微调规划器、LoRA、LoRA 去历史和更换图像。报告 SR、SPL、NE、停止精确率和独立核验的子任务完成率。按房间数、路径长度及首次见到目标的时间分层。路线上有多个可行子目标时，单句精确匹配只能衡量示范复现。

固定规划器后，分别替换记忆、风险、轨迹连续性和加速策略，并做风险与连续性的联合实验。检查碰撞、误拒、拒绝覆盖率、进度、连续前缀误差和轨迹输出频率，避免把停滞误判为平滑。运动测试另报速度、角速度和 jerk。保持同一硬件、传感器和采样预算，分开报告首次捕获、稳态和端到端频率。以独立场景为单位配对重采样，报告有效样本量、缺失配对和 95% 置信区间。多个随机种子复测训练方差。

细粒度指令与路径对齐可参照 [Fine-Grained R2R](https://arxiv.org/abs/2004.02707)。[Real-Time Execution of Action Chunking Flow Policies](https://arxiv.org/abs/2506.07339) 启发了对重叠预测区间的处理，本分支采用生成后的几何对齐和重评分，未实现流模型内的 inpainting。路径评测可参照 [nDTW](https://arxiv.org/abs/1907.05446)，分支的平面诊断值须与官方测地距离指标分列。
