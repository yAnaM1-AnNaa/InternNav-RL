# NextDiT 风险融合与跨帧轨迹连续性

设置环境变量 `INTERNVL_TRAJECTORY_CONFIG` 指向 JSON 文件即可启用。未设置时，NextDiT 返回全部采样轨迹，调用方保留已有行为。配置中仅放 `risk` 或 `continuity` 可独立启用对应分支。两项同时配置即为联合模式。`samples` 和 `steps` 可选，省略时沿用调用方参数。

## 风险融合

`nextdit_async` 已经为目标锚帧和当前帧提取 DualVLN RGB 特征。STEPP 蒸馏头读取**当前帧**的 256 个 384 维 patch token，输出 16×16 的归一化重建代价。分数越高越应避免。阈值默认读训练产物中在验证集上拟合的 `threshold`。需要在单独验证集上重定阈值时，可在 `risk` 中显式填写 `threshold`。

每条候选从当前原点起按弧长采样，在每个位置采样圆形足迹的圆心、半径中点和边界，再把这些点投影到 patch 网格。任何可见采样点达到阈值，或未覆盖点的比例超限，就淘汰该候选。通过的候选按样本集中心性、轨迹曲率、风险均值与峰值和未覆盖比例排序。视野外点计入未知比例，风险分数只统计可见点。返回路径截在已评分的弧长末端，后续路点重复端点以保持长度。Isaac 的 0.25 m 前进动作经过离散化后可用同一网格复核。

配置模板 `scripts/eval/configs/nextdit_trajectory_combined.template.json` 需要替换 `null` 字段。以下参数由实际相机和底盘标定决定。

| 字段 | 值 |
| --- | --- |
| `head` | 蒸馏脚本输出的 `head.pt`。相对路径从 JSON 文件所在目录解析 |
| `ground_to_patch` | 把地面前向、左向米制坐标投影到 16×16 网格的 3×3 矩阵 |
| `radius_m` | 底盘足迹的外接圆半径，单位米 |
| `horizon_m` | 从当前原点起沿候选路径评分的最长弧长，单位米。若使用 0.25 m 执行检查，至少填写 0.25 |
| `max_unknown_fraction` | 扫过的采样点中允许投影失败的最大比例，取值为 [0, 1)。在验证集固定参数再运行测试 |
| `step_m` | 相邻风险采样点的目标间距，默认 0.05 m |

矩阵构造使用当前 S1 彩色图对应的像素内参 $K$、图像宽 $W$、高 $H$，以及机器人坐标系到相机光学坐标系的外参 $p_{\mathrm{camera}}=Rp_{\mathrm{base}}+t$。若机器人坐标的原点在地面，则地面投影矩阵为 $\operatorname{diag}(16/W,\,16/H,\,1)K[R_{:,0}\;R_{:,1}\;t]$。若原点在地面以上，第三列使用 $t+z_{\mathrm{ground}}R_{:,2}$。光学轴为右、下、前，投影后的齐次第三轴须在镜头前方为正。内参和外参与 S1 输入的视野、裁切、矫正和安装姿态保持一致。固定投影适用于固定安装姿态和平地近似。评分只覆盖配置的弧长和当前视野，RGB patch 代价也缺少不可见空间和精确障碍距离的证据。

### 训练产物

如果已有原始教师 MSE 图，可以从 CSV 生成下面的 NPZ。表头为 `rgb,teacher_mse,scene_id`，第一列是彩色图，第二列是同一视野的二维原始 MSE 数组（`.npy`），文件路径相对 CSV 解析。第三列用于隔离物理场景。已归一化的代价不能再次除以 10。

```bash
python -m scripts.dataset_converters.cache_stepp_targets \
  --checkpoint "$MODEL" --manifest maps.csv --output paired-patches.npz
```

蒸馏脚本使用冻结 DualVLN 对同一 RGB 帧提取的 patch token 和 STEPP 教师代价。在当前仓库运行即可。将配对结果打包成一个或多个 NPZ，每个文件包含以下字段。

| 字段 | 值 |
| --- | --- |
| `tokens` | `[frame, 256, 384]` 或 `[frame, 16, 16, 384]` 浮点数组，使用与部署同一权重和归一化方式的 224×224 RGB 最终归一化 patch token |
| `costs` | `[frame, 16, 16]` 浮点数组，STEPP 教师归一化代价，较高值表示较高风险 |
| `scenes` | `[frame]` Unicode 场景标识。不同记录中的相同物理场景使用同一个标识 |
| `valid` | 可选的 `[frame, 16, 16]` 布尔掩码，标明可用于回归的教师标签。省略时使用有限值作为有效位置 |
| `labels` | 可选的 `[frame, 16, 16]` RGB-D 几何弱标签，-1 未知、0 可见地面、1 障碍，用于拟合和评估阈值 |

教师原始 MSE 先裁剪到 [0, 10] 并除以 10，再按对应 RGB 视野缩放到 16×16，采用有效像素加权的区域均值。每个 patch 可采用至少 80% 有效覆盖的筛选规则。保持 patch 以从左到右、从上到下的顺序存储。源 RGB、STEPP 网格与学生 token 需要使用一致的裁切和视野，并记录权重与预处理版本。当前训练脚本从这些配对数组开始拟合，RGB 特征与教师代价由采集或离线提取流程提供。

```bash
python -m scripts.train.train_stepp_head \
  --input paired-patches.npz --val-scenes validation-hall \
  --test-scenes heldout-cafe --output results/stepp_head
```

训练用其余场景的有效教师代价拟合 Huber 损失。阈值按验证集的类别平衡准确率拟合。若验证集缺少几何类别，传入预先指定的 `--teacher-threshold` 可用教师预测高低作为替代标签，并通过 `threshold_source` 区分两种结果。测试场景只用于评估。`head.pt` 可直接填入轨迹配置，`metrics.json` 记录文件摘要、场景划分、校准来源、教师 MAE 与恒定训练集均值基线，以及漏拦和误拦率。实际部署特征可能以 BF16 从共享骨干提取，应核对部署域上的代价标定。

## 跨帧连续性

`scripts/eval/configs/nextdit_trajectory_continuity.json` 可直接开启仅连续性模式。使用当前帧对应的米制 `(world_x, world_y, yaw_ccw)` 位姿，yaw 从世界 +X 朝 +Y 为正，单位弧度。路径局部坐标是前、左。选择器将上一条接受的路径缓存到世界系，再变换到本帧机器人坐标系，沿最近线段裁去已走过的部分。旧路径超出 `max_cross_track_m` 或没有剩余前缀时，当前候选独立排序。位姿缺失或无效会阻止这一帧输出路径并清空历史。

连续性代价使用 `horizon_m` 内匹配前缀的误差，前段权重更大。可用 `blend` 控制局部融合比例，0 表示只重排序。在联合模式下，融合轨迹必须重新通过风险阈值和可见性检查，且风险峰值、均值或未知比例均不得增加。每次采样仍由原 NextDiT 条件生成完成。

## 验证

```bash
python -m unittest discover -s tests/unit_test -p test_trajectory_selection.py -v
python -m unittest discover -s tests/unit_test -p test_train_stepp_head.py -v
python -m scripts.eval.replay_trajectory_selection --input episode-a.npz episode-b.npz --config experiment.json --output replay.json
```

每个 NPZ 是单个 episode，保留时间顺序。

| 字段 | 内容 |
| --- | --- |
| `deltas` | 同一次 DiT 去噪后、选择前的 `[frame, sample, timestep, 3]` 原始输出，XY 分量沿用模型尺度 |
| `poses` | 与当前输入帧对齐的 `[frame, 3]` 平面位姿 |
| `tokens` | 风险模式需要 `[frame, 256, 384]`，取每次 `generate_traj` 传入 selector 的当前帧 token |
| `labels` | 可选的独立 RGB-D 几何弱标签 `[frame, 16, 16]`，-1 未标注、0 观察到地面、1 障碍 |

可在研究代码调用层给 `generate_traj` 传入一个临时 selector，记录其 `select(deltas, tokens, pose)` 的参数后交回真实 selector。保存 tensor 时先转为 CPU float32 数组。每个 episode 结束时单独写一个 NPZ。

回放对同一批输入比较原始采样均值、从样本中择中心轨迹、仅风险、仅连续性和联合效果。比较连续性时使用各变体都具有足够前缀的帧对，并同时报告各自的可测配对数量。风险曲线包括同一头的成本、未知比例、阻塞次数和可选的独立弱标签命中。逆向用同一头复核只能验证规则一致性。回放固定记录的位姿与候选，因此还需要用同样的检查点、episode 和采样种子做闭环对照，报告任务成功率、碰撞率、阻塞率、路径长度和延迟。阻塞帧记为局部无有效轨迹，由上层决定等待、重规划或终止。

## Sys2 与 Sys1 的交接

默认沿用原有的异步更新间隔。可设置 `INTERNVL_S2_MAX_AGE_TICKS` 或 `INTERNVL_S2_MAX_AGE_MS`，限制 Sys1 使用的 Sys2 计划距离图像采集的推理 tick 数或毫秒数。实机首次计划在后台运行，等待期间的调用也计入 tick。过期计划返回 `stale_plan` 并触发刷新。风险拒绝返回 `blocked`。这两种状态下机器人保持静止，显式 Sys2 STOP 仍可抢占执行。

Sys1 复用当前计划对应的预处理目标图像，NextDiT 跳过未使用的深度转换。实机如需原始 JPEG 和 Sys2 文本，设置 `INTERNVL_SAVE_REALWORLD_DEBUG=1`。仿真风险检查使用默认控制器的 0.25 m 前进距离。仿真的前缀差异基于动作量化前的连续轨迹，实机则基于返回给控制端的轨迹。
