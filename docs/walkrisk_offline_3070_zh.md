# RTX 3070 Laptop 上的深度与行走风险三组离线对照

本实验回答两个问题：从冻结的 Sys1 视觉特征预测局部米制深度，能否改善风险判断？加入来自真实几何的监督后，能否在相同的验证集低危误报预算下找出更多障碍？三个模型共享 448×336 RGB、24×32 末层特征网格、训练帧、模型容量、随机种子和训练轮数。推理时只读 RGB 特征。Sys1 轨迹生成、实机控制和闭环导航属于后续实验。

| 组 | 风险输入 | 训练监督 |
|---|---|---|
| baseline | 冻结特征及学习出的外观特征 | 可信风险等级、弱等级或教师分数 |
| depth | 同一特征，增加预测深度、逆深度与局部差分 | 同上，并监督深度代理。有效米制真值优先，缺测位置回退到冻结 DPT 的米制输出 |
| geometry | 与 depth 完全相同 | 在人工标签没有覆盖的位置增加可信几何等级，覆盖冲突的弱标签与教师分数 |

低中高三级使用一个有序预测头。风险分数为 `0.5 × P(mid) + P(high)`。人工标签优先于几何标签，其次为弱等级，最后是教师分数。同一位置只接受一种风险标签。三个实验都旁读同一份冻结的末层特征，原有深度路径在设计上保持恒等。测试独立报告原始 Hypersim DPT 和所学深度代理相对实测深度的误差。若使用 DualVLN 微调过的视觉骨干，原始 Hypersim DPT 只作为独立参考。

## 数据与本地环境

使用已有的 Python 3.10+、NumPy、Pillow、OpenCV 和带 CUDA 的 PyTorch 环境。视觉特征预计算还使用 torchvision。读取 DualVLN 的 safetensors 分片需要 safetensors。运行目录为本仓库根目录，命令适用于 PowerShell 或 Linux shell。所有权重显式指定本地路径。

用 JSONL 清单登记实际数据。每行包含唯一的 `id`、采集地点或路线组 `group`、`split`（train、val 或 test）和 `rgb`。同一地点的相邻视频帧放在同一个分组和划分中。传感器图和标签图均须注册到原始 RGB 视图。路径相对清单所在目录。例如一行已配准的数据可写成

```json
{"id":"office-a-00012","group":"office-a","split":"train","rgb":"rgb/00012.jpg","depth":"depth/00012.png","depth_unit":"mm","weak_grade":"qwen/00012.png","geom_grade":"geometry/00012.png","teacher_risk":"stepp/00012.npy"}
```

- `risk_grade` 保存独立复核的类别图，值 1、2、3 对应低、中、高，0 表示未知。Qwen 等产生的弱标注放在 `weak_grade`。验证和测试只使用 `risk_grade` 作为风险真值。
- `geom_grade` 可直接提供可信几何图，值 1 为安全、3 为危险、0 为未知。若手头只有原始配准深度，可同时提供 `intrinsics`（3×3 相机内参）、`up_camera`（相机坐标中的向上方向）、`camera_height_m` 和 `walk_roi`（独立定义的通行走廊二值图）。程序从真实米制光轴深度生成陡坡及高差标签。缺少证据的区域保留为未知。
- `teacher_risk` 是已校准的 [0,1] 浮点图。RGB 对齐图使用原始画幅。来自 700×700 等比补边的 50×50 教师网格需要显式指定 `"teacher_space":"stepp_700_letterbox"`。若缺少该项，已有的可信等级和弱等级仍可训练风险头。可选的原始教师生成命令见下节。
- `valid_mask` 可排除原图中的黑边和未知视场。实测深度通过 `depth` 和显式的 `depth_unit`（m 或 mm）传入。测试集需要独立实测深度才能报告米制误差。

## 执行与 72 小时预算

先检查已下载数据的配准、独立分组和标签覆盖。若已有校准教师分数，直接使用相应清单。如果要生成教师分数，以下命令读取本地官方 STEPP 代码与合并模型、DINOv2 权重和 STEPP 所需的 SLIC 依赖。它在超像素内汇聚特征，用仅来自训练集、被人工完整标为安全的 patch 做 Q95 校准。输出清单为 `runs/teacher/manifest.jsonl`，生成后在下面所有命令中使用这份清单。

```text
python -m scripts.train.walkrisk.teacher --manifest data/frames.jsonl --stepp-root weights/stepp_code --dino-weights weights/dinov2_small/dinov2_vits14_pretrain.pth --output runs/teacher --device cuda
```

```text
python -m scripts.train.walkrisk.prepare --manifest data/frames.jsonl --validate-only --require-comparison
python -m scripts.train.walkrisk.prepare --manifest data/frames.jsonl --output runs/pilot-cache --hypersim-weights weights/depth_anything_v2_metric_hypersim_vits.pth --dualvln-encoder weights/InternVLA-N1-DualVLN --device cuda --pilot-frames-per-split 1000
python -m scripts.train.walkrisk.train --index runs/pilot-cache/index.jsonl --output runs/pilot --device cuda --batch-size 8 --benchmark-steps 100 --warmup-steps 10
```

指定 `--dualvln-encoder` 时只提取本地 DualVLN 视觉骨干权重，语言模型不需要载入显存。若去掉它，学生使用原始 Hypersim 骨干，结论适用于该骨干。基准计入特征读盘、梯度计算和优化器更新。检查 `benchmark.json` 中三组实测帧率与峰值显存。它的预测时长使用当前索引的**训练帧数**，pilot 数字换算全量时需要替换成完整训练帧数。再计入实测特征提取、教师处理、验证和测试时间。长时间运行时宜复测热稳定后的吞吐。

若每组实际有 10 万训练帧、每组 10 轮，纯训练时长（小时）为 `1,000,000 × (1/f_baseline + 1/f_depth + 1/f_geometry) / 3600`，其中 `f` 单位为帧/秒。若 72 小时里剩下 54 小时能用于训练，三组帧率的调和平均需达到 15.43 帧/秒。448×336 的 10 万帧 FP16 末层特征约 59 GB，另留标签、原图、教师输出和检查点空间。

全量流程使用独立输出目录。初次启动可先用 `--epochs 1` 完成三组相同轮数的验证，然后用 `--resume --epochs 10` 续到总计十轮。已发布的样本缓存支持相同清单和权重的 `prepare --resume`。

```text
python -m scripts.train.walkrisk.prepare --manifest data/frames.jsonl --output runs/cache --hypersim-weights weights/depth_anything_v2_metric_hypersim_vits.pth --dualvln-encoder weights/InternVLA-N1-DualVLN --device cuda
python -m scripts.train.walkrisk.train --index runs/cache/index.jsonl --output runs/three-heads --device cuda --batch-size 8 --epochs 1
python -m scripts.train.walkrisk.train --index runs/cache/index.jsonl --output runs/three-heads --device cuda --batch-size 8 --epochs 10 --resume
python -m scripts.train.walkrisk.evaluate --index runs/cache/index.jsonl --output runs/three-heads --device cuda --target-fpr 0.05
```

各组在相同训练轮数内，按同一验证集上可信等级归一化后的风险分数均方误差选择 `best.pt`。最后一次训练阶段结束后再打开独立测试集。核对 `evaluation.json` 中每组测试高危召回、实际低危误报率、high→low 漏判率、高危 AP、近场深度边界 MAE 以及各地点的样本量。目标 5% 约束的是验证集低危误报率，测试集实际误报率和可用分母一并报告。数值缺少真值时记为 null。
