# 视觉历史与航点记忆的配对回放

GPUHome 杭州，RTX 4090，分支基点 `1fd51b4` 和本次工作树。现有官方分片、本地 processor、BF16、SDPA、贪心文本解码。原始值保存在持久盘 `../runs/history-ablation-yB5U1h/`。独立可启用的两个记忆组件用不同实验检验。

![当前视觉历史实现的双系统架构](figures/dualvln-visual-memory.png)

## 航点记忆

用训练过的九张量增量，在 VL-LN-Bench 场景 gZ6f7yhEvPG 的 episode 0、指令 0、四个有效航点上进行离线对照。三步优化使用 episode 1，两条路线共享场景和任务元素。各组使用同一帧和标注航点，相同历史 RGB 设置与种子 42，S1 采一个 32 步样本、十次去噪，按数据标度还原局部 XY。ADE 为每个预测步到对应示范点的平均欧氏距离，FDE 为最后一步的距离，再在四个航点上求平均。

| 航点隐记忆 | ADE（米） | FDE（米） |
|---|---:|---:|
| 强制清空 | 0.4850 | 0.3752 |
| 按因果顺序写入训练过的摘要 | 0.4857 | 0.3768 |

第一个航点没有前驱，两组输出一致。其余三个航点输出有变化。四个航点的均值没有显示误差改善。

## 视觉历史

使用同一 episode 的九张前视观测，帧号 0、4、8、12、16、20、24、28、32，统一调整为 384×384。各次都以示范帧作为下一观测，独立隔离视觉记忆的贡献，未启用航点增量。图像数使用视觉编码器入口 hook 记录，耗时含输入准备及高层规划，CUDA 同步。当前实现的历史是规划调用的采样点，常规 RGB 模式可从更长的观测历史均匀抽帧。本次第九轮两组可见的历史时间点覆盖一致。

| 第九次决策 | 累计视觉图像数（九轮） | 该轮图像数 | 该轮提示 token | episode 缓存 | 输出 |
|---|---:|---:|---:|---:|---|
| 最多 8 张历史 RGB | 45 | 9 | 1936 | 保留 RGB | STOP |
| 只看当前帧 | 9 | 1 | 345 | 0 | 四次左转 |
| 全宽池化检索 | 9 | 1 | 345 | 224 KiB | 四次左转 |
| rank 256 低秩检索 | 9 | 1 | 345 | 16 KiB | 四次左转 |

在一次采样中，第九轮 RGB 基线耗时 822 ms，低秩分支约 215 ms。数值包括不同文本输出的解码开销，不能当作跨设备吞吐基准。低秩历史大小不计模型共享投影基、注意力工作空间和语言 KV cache。固定当前帧，移除实际历史后下一个 token 的 logits 最大绝对差为 0.25，RMS 为 0.0512；颠倒这八条历史后两值均为零。当前读出会改变网络数值，但没有显式时间信息。设计“第几个路口”的任务前需要检验顺序敏感性。

## 复现

在仓库根目录，用上述既有环境和本地权重。文件 `visual-route.json` 只含指令、按时间排列的真实 RGB 路径与标识，可换成另一条路线。

```bash
source ../venvs/dualvln-memory/bin/activate
export PYTHONPATH=. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -m scripts.eval.compare_trajectory_history \
  --checkpoint ../models/InternVLA-N1-DualVLN \
  --delta ../runs/vlln-gpu-93ddfdf4-20261128T043848Z/traj-memory.safetensors \
  --scene-dir ../scenes/VL-LN-Bench/mp3d_split3/gZ6f7yhEvPG --episode 0
python -m scripts.eval.replay_visual_history \
  --checkpoint ../models/InternVLA-N1-DualVLN \
  --manifest ../runs/history-ablation-yB5U1h/visual-route.json --probe-final
```

## 单个 RxR 英文示例

`val_unseen` episode 4，场景 `2azQ1b91cZZ`。指令要求下楼、从开着的门进入，走到地球仪和书前停下。五个 MP3D 图路点与 CE 参考路点逐个对齐。从每个真实路点的四个候选朝向中选一张无文字标记的 RGB；首个朝向依据起始四元数，其余依据已经发生的移动。图像来自离散视角，90° 的方向量化产生最高 42.08° 的误差。离连续示范最近的采样位置最大相差约 0.43 m。五张原图为 448×448，模型预处理前统一为 384×384。[RxR 发布方](https://github.com/google-research-datasets/RxR) · [CE 示例来源](https://huggingface.co/datasets/oscarqjh/VLN-CE-RxR_easi) · [RGB 视点来源](https://huggingface.co/datasets/VLN-MME/MP3D_feature)

| 模式 | 五次输出（每个左转均为连续四个左转符号） | 视觉塔累计编码图像数 | 最后提示长度 |
|---|---|---:|---:|
| 历史 RGB | 左转、左转、左转、向下看、向下看 | 15 | 1137 |
| 当前帧 | 左转、左转、左转、左转、左转 | 5 | 338 |
| 全宽历史 | 左转、左转、左转、左转、左转 | 5 | 338 |
| 低秩历史 | 左转、左转、左转、左转、左转 | 5 | 338 |

低秩组最后写入五条记录后占 10 KiB；固定当前帧移除此前四条记忆，下一个 token 的 logits 最大绝对变化 0.375。反转先后顺序的最大变化为零。所有自由决策均输出离散动作，未触发像素航点和 S1 的轨迹分支。五轮均消费预先指定的参考路点图像，不能执行向下看等动作；末路点各组均未输出 STOP。没有闭环 SR、SPL。验证了单帧计算流程，导航行为尚未复现多图基线。

```bash
python -m scripts.eval.replay_visual_history \
  --checkpoint ../models/InternVLA-N1-DualVLN \
  --manifest ../raw/rxr-one/visual-route.json --run-s1 --probe-final
```

清单含逐帧路径、视点 ID 与对齐误差；数据目录还含来源及 SHA-256。原始输出在 `../runs/rxr-episode4-bODRuL/replay.log`。

### 独立的 S1 航点控制实验

首个路点的真实图像里有一个可核对的相邻导航图路点。带标记图的绿色路点与未标记图对齐后，其中心在 448 图像的第 373 行、第 19 列；缩放到 384 后，第 320 行、第 16 列。只向模型送入未标记图，外部显式提供该坐标。没有前驱视觉记忆，S1 两个 RGB 槽都使用当前帧，固定种子 42、十步去噪。输出查询形状为 `[1,4,3584]`，轨迹形状为 `[1,32,3]`，数值均有限；按训练标度还原的局部 XY 末点为 (1.806, −0.238) m。该实验验证从指定航点到轨迹的执行通路；图路点标记存在语义放置误差，不能作为真实落脚点或避障精度的真值。首帧自由决策给出左转，工程控制实验与自由决策保存在不同日志。标记依据和误差记录在 `../raw/rxr-one/waypoint-control.json`。[标记图像来源](https://huggingface.co/datasets/VLN-MME/MP3D_marked_obs)

```bash
r=../runs/rxr-episode4-bODRuL
python "$r/waypoint_control.py" --checkpoint ../models/InternVLA-N1-DualVLN \
  --manifest ../raw/rxr-one/visual-route.json --frame 0 --row 373 --col 19
```

专项 CPU 测试覆盖 LOOKDOWN 单图、episode reset、preserve_memory、视觉与航点记忆并用，以及文本和航点共用一次视觉编码。运行 `python -m unittest discover -s tests/unit_test -p test_visual_history.py`，两项通过。旧套件所需 pytest 和 Flask、闭环所需 Habitat 在现有环境中缺失。

## Qwen 原生图文上下文与四个航点查询

可选入口使用当前 DualVLN 的 Transformers `DynamicCache`、Qwen 多模态位置计算与贪心生成。一个 episode 使用一个串行的只追加会话；指令变更须显式重置。视觉 token、文字 token 及有效航点后追加的四个 learned query 都留在逐层缓存中。查询末层输出专供 S1。每 token 的 BF16 KV 约为 28 层 × 2（K/V）× 4 个 KV 头 × 128 × 2 字节，即 56 KiB。当前配置每 4096 token 约 224 MiB，另计模型权重、激活和分配器开销。

- **等价性测试**：RxR 两轮，相同前缀分别做增量计算和全串重算。第二轮只编码新图，539 个上下文 token 占 29.48 MiB，下一 token 的 logits 余弦相似度 0.999995，贪心动作相同。四个查询来自第一轮外给航点。日志位于 `../runs/qwen-native-rxr4-Dwf3O8/check.log`。
- **五路点自由决策**：同一 RxR episode 4，自主输出依次为四次左转、四次左转、下视、下视、坐标（行 318，列 250）。每轮编码一张输入图，末轮 1206 token、65.95 MiB KV，四个航点查询形状为 [1,4,3584]。将末帧作为锚点和当前帧送入 S1 后生成有限的 [1,32,3] 轨迹，局部 XY 末点约 (1.207, −0.185) m。离线观测不随动作改变，下视请求没有产生真实下视图；末轮航点正确性与室外适配仍待验证。自由决策与旧八图评测的对话结构不同。日志位于 `../runs/native-dialogue-s1-rxr4-Cw5GYA/replay.log`。

```bash
source ../venvs/dualvln-memory/bin/activate
export PYTHONPATH=. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -m scripts.eval.replay_qwen_native_dialogue --help
```
