# SAM ViT-B 接入 Qwen 的慢规划

在每个 S2 观测步，SAM ViT-B 的图像编码器处理当前 RGB 一次。Transformers 的自动掩码入口在整帧上放置 16×16 个点，分批提示掩码解码器，依次筛选预测 IoU、稳定性并做 NMS。保留预测 IoU 最高的最多八个区域，按排序绘制细边界与数字。SAM 区域得分衡量预测掩码的质量；通行风险需要结合机器人和场景判断。高置信度的小物体也可能挤掉低置信度的危险区域。

Qwen 接收编号图像、路线和目标底盘描述，为每个区域按序在四种输出中作选择：低、中、高、未知。当前实现限定 A/B/C/D 四种输出，每个区域一个 token。它保证结果可解析，风险预测准确性需要人工真值。将编号图和逐区域结果一并交给同一模型的原生导航会话，导航输出沿用动作、STOP 或像素坐标格式。该轮风险问答和导航共享一次当前图像的 Qwen 视觉编码，复用之前核对预处理像素与网格完全一致。语言模型仍需要分别做风险问答和导航的 prefill；SAM 的独立图像编码也有开销。S1 始终接收原始 RGB 与目标查询。快循环架构不变，共享 GPU 上的时延仍需要实测。

此开关在原生 Qwen 逐路点回放入口提供。使用同一条路线分别运行无 SAM 对照与 SAM；每次重新开始一个 episode。例：

```bash
cd /root/rivermind-data/InternNav-RL
source ../venvs/dualvln-memory/bin/activate
export PYTHONPATH=. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -m scripts.eval.replay_qwen_native_dialogue \
  --checkpoint ../models/InternVLA-N1-DualVLN \
  --manifest ../raw/rxr-one/visual-route.json \
  --sam_checkpoint ../models/sam-vit-base \
  --sam_robot 'Wheeled robot on level ground. Avoid stairs and drops. Treat unknown clearance as unknown.' \
  --sam_overlay_dir ../runs/sam-region-overlays --run-s1
```

如已有对齐掩码，可用 `--sam_mask_dir DIR` 替代 `--sam_checkpoint`。归档名为 `frame_key(rgb) + ".npz"`，并包含同一个 `rgb_sha256` 与布尔 `masks[N,H,W]`。使用传给 S2 的实际视图、尺寸和像素；此回放入口使用 384×384 RGB。预计算归档按给定顺序取前八个非空掩码，其生成器和版本由提供者记录。开关默认关闭。输出中的 `sam` 字段记录本轮区域风险，数量为零表示无保留候选区域。运行中不安装包、获取权重或初始化网络下载。原生对话的视觉缓存由 Qwen 管理，SAM 不修改其 GQA 或过往缓存。

## 杭州实测补充

![原生会话与 SAM 当前架构](figures/dualvln-native-sam.png)

RxR 单例五个路点完成自由决策回放，每次只编码一张新图的 Qwen 视觉特征，一次 SAM 前向和两次 Qwen 语言推理（风险与规划）。本次前五帧的 S2 中位耗时为 965 ms；无 SAM 的相同协议为 265 ms。S1 与磁盘输出不计入此数。第五帧给出（行 290，列 351）并产生有限的 32 步轨迹；无 SAM 时为（318，250）。两次都沿示范采样后续图像，坐标变化不是准确率证据。

首帧反转同组八个掩码的显示顺序，按原几何区域匹配时，八个风险等级全部变化；按编号位置匹配时八个全部一致。该次判级严重依赖编号/展示顺序。即使分割本身有效，也不能据此判断地面安全。先用独立区域裁剪或随机编号配对检查 grounding，再依据人工室外风险标签决定是否做 S2 监督适配。

![RxR 首帧的编号掩码](figures/sam-vit-b-rxr4-regions.png)

## 同一 RxR 样例复验与失败例

杭州持久盘 `../runs/rxr4-native-recheck-rb2sU3/` 下保存三份独立日志。种子 42，384×384 规划输入，同一发布模型、同一条路线。前三列的航点按（行，列）记录。

| 输入 | 第四帧 | 第五帧 | 完成与用量 |
|---|---|---|---|
| 原生 KV + 干净 RGB，`rgb.log` | 下视 | (318, 250) | 5/5 帧，每轮一张新图，末轮 KV 65.95 MiB，生成一条 32 步轨迹 |
| 原生 KV + SAM，归档轮式底盘描述，`sam-reference-robot.log` | (290, 351) | (290, 351) | 5/5 帧，每轮一张新图，末轮 KV 89.47 MiB，两个航点各生成一条 32 步轨迹 |
| 原生 KV + SAM，原说明书的通用底盘描述，`sam.log` | (290, 352) | (298, 438) 越界 | 前四帧完成，最后一帧被输出解析器拒绝；该帧没有轨迹 |

两种成功配置的前两帧均输出四个左转符号，第三帧都是下视。此次复验与归档实验的逐帧动作/航点一致。五帧 S2 中位数为 262 ms（干净 RGB）和 1,021 ms（SAM 准备、风险问答及导航时间求和，再对五帧取中位数）；该计时排除 S1 和落盘，包含首帧初始化。五帧值不适合估计 P95。两组都没有在末帧给出 STOP。

上面命令使用归档原文 `Wheeled robot on level ground. Avoid stairs and drops. Treat unknown clearance as unknown.`。另一次使用 `Ground robot: prefer level, clear ground; unmeasured clearance is unknown.`。两者的底盘约束不同，不能从该对照区分措辞、任务语义和解码各自的贡献。导航指令要求下楼，而第一种描述要求轮式底盘避开楼梯。这条人类演示适合测数据流，但需要底盘可行性或求助标签，才适合评价它在该约束下应如何走。回放没有执行转向/下视，也没有给 S1 提供两张不同时间的图。正式训练时单列统计越界、缺失有效区域与无法执行的指令；越界坐标保持为错误，不裁剪成貌似有效的航点。

## 风险问答的耗时与轻量替代实验

同一台杭州 GPU，同一 RxR episode 4 和归档的底盘描述。在同一进程加载一次模型，整条路线预热一次；接着交替次序运行两种条件（实时、存档、存档、实时），每种共两轮、10 次观测。每一轮重新建立导航会话；各阶段用 CUDA 同步的墙钟时间计时，排除 S1、读图与落盘。存档条件仍在每帧实际计算 SAM 掩码和 Qwen 视觉特征，仅把生成风险字母改成取回预热时同一帧的答案。脚本断言两组的风险提示、各帧导航回答及 KV token 数完全一致。该设置测量同答案条件下可省的计算；部署到新图像需要真正的评分器。

| 每次 S2 决策的耗时中位数 | 实时区域问答 | 回放同一帧的风险答案 |
|---|---:|---:|
| 完整 S2 | 925.9 ms | 693.0 ms |
| SAM 候选区域生成，含图像编码、点提示解码与筛选 | 340.5 ms | 340.0 ms |
| 其中 SAM 图像编码 | 70.7 ms | 70.7 ms |
| Qwen 共享视觉编码 | 55.2 ms | 55.5 ms |
| Qwen 风险语言生成 | 234.7 ms | 跳过 |
| 编号绘制、处理器等其余准备 | 67.3 ms | 68.2 ms |
| Qwen 导航会话 | 224.0 ms | 227.0 ms |

中位数按项目独立计算。总耗时下降约 25%，另加实际替代评分器的成本。这组数字适用于该室内样例、当前设备和实现。原始脚本 `../runs/rxr4-risk-timing-4GOQ5a/timing_probe.py`，逐帧记录 `../runs/rxr4-risk-timing-4GOQ5a/timing.log`。

可以先冻结 SAM ViT-B，每个实际掩码在图像特征图上池化出区域向量，将区域向量、全景上下文与底盘参数一起输入小型分类头，一次并行输出低、中、高或未知。以独立人工风险标签监督，按地点留出，报告高风险召回和错误放行，并与人工风险能否改善航点的对照一起评估。该路线能保留现有的区域接口，但仍须承担候选掩码生成的耗时。更注重延迟时，可在同一冻结编码器输出上直接训练像素风险解码头，每帧输出一张低分辨率风险图，跳过在线点阵提案；须另外验证窄路缘、细障碍和未知区域，并验证 Qwen 对这种新地图表示的利用。两个风险头均为候选研究方案，尚未训练或测速。

ROAM 的类别打分是另一条路线。它低频更新类别及风险表，利用高频语义分割的每像素类别概率计算加权风险。使用它需要跨帧一致的类别语义；当前 SAM 自动掩码只有每帧区域与掩码质量分。场景/底盘变化时可重算类别属性，几何缺失时保留未知。SAM 的 predicted IoU 用于估计掩码质量，训练风险头时保留这一用途。[ROAM 原文 §4.4](https://arxiv.org/html/2611.25215v1#S4.SS4) · [SAM 输出定义](https://github.com/facebookresearch/segment-anything/blob/main/segment_anything/automatic_mask_generator.py#L137-L147)
