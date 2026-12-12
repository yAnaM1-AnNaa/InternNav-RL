# 研究协议与复现

## 问题与边界

给一个目的地和在线观测，规划器能否提出下一步可执行子任务，并在本地控制器报告结束后，根据画面确认最终目标？如果慢规划器与快控制器共享一张显卡，控制器能否频繁使用新计划，同时维持局部路径的连续性和跟踪精度？

研究使用发布版 [InternVLA-N1-DualVLN](https://huggingface.co/InternRobotics/InternVLA-N1-DualVLN)、InternNav 公开的 [IROS 2025 VLN-PE-R2R](https://huggingface.co/datasets/InternRobotics/IROS-2025-Challenge-Nav) 训练录像、[Fine-Grained R2R](https://github.com/YicongHong/Fine-Grained-R2R) 子句和 Matterport connectivity。FGR2R 用算法切分文字，人工把子句分配给路线区段。目的地提取、RGB 帧对齐和完成标签属于额外的弱监督。数据遵守各来源许可。仓库不包含场景、录像、基座或教师权重。

场景分配在提交 36190a8 固定。训练集按下载完成时的快照固定为 14 个场景，余下 5 个预分配训练场景未加入本轮拟合。开发集 4 个，留出集 7 个，另 1 个工程诊断场景从分析剔除。名单见 [data_audit.json](data_audit.json)。所有留出路线来自官方训练分区。留出只针对本轮训练，无法证明基座从未接触这些房间。每条轨迹是专家已经走过的记录。预测不能改变下一帧。没有真实或模拟碰撞反馈、真实导航成功率、SPL 或新环境探索结论。

## 准备数据

工作目录包含 data/iros、data/r2、data/g2、data/risk 和输出目录。将本仓库绝对路径赋给 SRC。使用包含 PyTorch、transformers 4.51.0、diffusers 0.33.1、accelerate、safetensors、NumPy、Pillow、SciPy、PyArrow 和 OpenCV 的独立环境。STEPP 另需 fast-slic 0.4.0。运行前把 MODEL 指向已校验的模型目录。所有命令从工作目录运行。

```bash
export PYTHONPATH="$SRC"
export OUT="$PWD/outputs/round2"
export INTERNVL_ATTN_IMPLEMENTATION=sdpa
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
mkdir -p "$OUT"
python - <<'PY'
import json, os
from pathlib import Path
src = Path(os.environ['SRC'])
a = json.loads((src/'docs/dualvln/data_audit.json').read_text())
parts = {k: a['splits'][k]['scenes'] for k in ['train', 'dev', 'test']}
parts['calibration'] = ['gZ6f7yhEvPG']
Path('used.json').write_text(json.dumps(parts))
PY
scenes() {
  python -c 'import json,sys; print(" ".join(s for k in sys.argv[1:] for s in json.load(open("used.json"))[k]))' "$@"
}
python -m scripts.dataset_converters.iros_routes --root data/iros --output data/r2 \
  --include-depth --scenes $(scenes train dev test)
python -m scripts.dataset_converters.iros_decisions --routes data/r2 \
  --episodes data/iros/train.json.gz --fgr2r data/iros/FGR2R_train.json \
  --connectivity data/iros/connectivity --splits used.json --output data/g2
```

data/iros/index 取 Hugging Face 数据集 API 的 vln_pe/traj_data/r2r 目录列表，保留各归档的 LFS SHA-256。对应场景的 tar.gz 放入同目录。train.json.gz 来自 vln_pe/raw_data/r2r/train。FGR2R_train.json 取作者仓库版本 305ed4c。connectivity 目录使用各场景的 *_connectivity.json。转换器流式读取已校验归档。

先验证场景、路线、指令、节点的水平及高度对应关系。过滤非 success、少于 15 帧和起终点明显错位的录像。对齐使用单调动态规划。目标样本要求起点误差不超过 0.6 m、中间节点与终点误差不超过 1 m。每个非空子段起点标 NEXT，最后一次实际观测标 DONE。方向歧义、没有可提取终点实体、原始文本被改写等均记录在审计中。教师的低层 outcome 统一标作 stop，缺少执行失败的真实反馈。

## 高层训练

```bash
train_goal() {
  python -m scripts.train.train_goal_lora --model "$MODEL" --episodes data/g2/train.jsonl \
    --rank 8 --epochs 2 --lr 0.00005 --seed 42 --log-every 100 "$@"
}
train_goal --output "$OUT/goal1.pt"
train_goal --output "$OUT/goal_pair.pt" --contrastive-routes data/r2 \
  --contrast-weight 0.25 --min-displacement-m 2
python -m scripts.eval.goal_diagnostics --episodes data/g2/test.jsonl --model "$MODEL" \
  --adapter "$OUT/goal1.pt" --adapter "$OUT/goal_pair.pt" --batch-size 12 --vectorized-vision \
  --modes teacher self_history history_free goal_swap image_free --output "$OUT/gdtest/predictions.jsonl" --seed 42
python -m scripts.eval.goal_diagnostics --episodes data/g2/test.jsonl --model "$MODEL" --base \
  --batch-size 12 --vectorized-vision --modes teacher self_history --output "$OUT/gbase/predictions.jsonl" --seed 42
python -m scripts.eval.goal_interventions --model "$MODEL" --episodes data/g2/test.jsonl --routes data/r2 \
  --adapter "$OUT/goal1.pt" --adapter "$OUT/goal_pair.pt" --batch-size 12 --vectorized-vision \
  --output "$OUT/gint/predictions.jsonl" --seed 42
```

LoRA 更新语言解码器的 Q、V 投影。基座冻结，目标文本使用因果交叉熵。两次训练使用内容相同的 1,844 个决策，训练清单 SHA-256 为 ea976016eb34e14b3dc32e7d51e10d93461eb90c1dd3db890340b77bd9a0b0b9。第二次额外对 277 个末段净位移至少 2 m 的样本固定目标与历史，构造相同低层 STOP 反馈下的终点画面和末段起点画面。令 s 为首个输出位置 DONE 与 NEXT 首 token 的 logit 差，增加 0.25 × softplus(1 − s到达 + s未动)。该目标鼓励视觉敏感性。净位移不能保证起点一定不满足语义目标，尤其是在大型房间。

teacher 使用专家历史，self_history 用模型已经输出的 NEXT 历史。两者都遵循示范的决策时刻和观察轨迹，保留提前 DONE 之后的观察。首次完成恰在终点的比例由首次 DONE 判定。动作类别正确率只看 NEXT、DONE、BLOCKED。还要检验下一步内容、方向、空图、替换目标与不移动反事实，防止模型依靠格式与历史长度。先对同一路线的多种表述平均，再对物理路线取宏平均。置信区间按场景重采样。

## 记忆与局部轨迹

```bash
python -m scripts.train.train_irostraj_memory --model "$MODEL" --routes data/r2 \
  --limit-per-scene 3 --scenes $(scenes train) --width 64 --lr 0.0001 --seed 42 \
  --output "$OUT/memory.safetensors" --log-every 25
for task in motion metrics timing memory memory-metrics; do
  bash "$SRC/scripts/eval/run_irostraj_benchmark.sh" "$task"
done
```

记忆训练冻结 VLM 和 DiT，使用未来专家位姿产生离线 CFM 监督。推理阶段只读截至当前的历史。路径最多 4 个 token，隐状态最多 8 个 token，不补齐，查询固定是 4 个可学习向量。相邻轮次不传递查询初值。隔离模式从当前图文 prompt 的 KV 副本读取记忆与独立查询，控制用的隐状态按增益 0.25 融合，生成文字的 KV 保持独立。适配器只在显式指定时加载。

局部实验按路线 ID 的 SHA-256 取每场景前 6 条合格轨迹，采用录制时对应的完整 R2R 指令。S2 每 6 帧刷新，S1 每帧 32 条候选，各含 32 个增量。基准使用 10 步 Euler、独立噪声。基于开发集提前选定 4 步、路线内共用同一组高斯噪声、按实测位姿重投影并自适应融合前缀。另测独立 4 步、共享正负成对噪声、回答后查询、隔离记忆。噪声复用只作用于流模型的随机输入。所有分支使用相同单条件快速路径与 CUDA Graph。选择器保持当前起点，用候选离散度、当前与历史的分歧、位移和转角决定历史权重。风险开启时先过滤候选，再重新核验融合结果，无法通过则回退到合格候选或拒绝。

前缀误差比较前一条计划在当前真实位姿下的剩余轨迹与本次轨迹。专家误差比较本次轨迹与从该帧开始的后续真实位姿。两项均按 0.5 m 内 10 个等弧长位置的欧氏距离平均。短路径没有完整支持时统计缺失。各方法先独立推进自己的因果历史，后取共同有效帧和原本连续的帧对。先路线再场景等权，按场景配对自举 2,000 次，切分重规划边界、每帧转角至少 5° 和时间至少 10 s 的区间。时间较长不等价于多房间长程序列。

回放遵循本研究分支的 latent-only 约定，非 STOP 输出包括方向箭头均能送给 DiT。原始 DualVLN 的方向动作及下视相机交互没有在固定画面中重现。数值衡量候选轨迹，不能当成原版控制器效果。时间实验每场景取 2 条路线，预热另用开发路线，固定 7 s 窗口。频率均以完整窗口为分母。替换数扣除初次计划。覆盖率只计返回轨迹之后、离下一次返回之前、最长 50 ms 内且 S2 源图年龄满足预算的时间。单列相机帧去重频率，传感器为约 6 Hz。

## 风险蒸馏

```bash
for split in train dev test; do
  FSLIC_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python -m scripts.dataset_converters.iros_stepp \
    --routes data/r2 --split "$split" --scenes $(scenes "$split") \
    --limit-per-scene 6 --frame-stride 5 --batch-size 4 \
    --dinov2 dinov2_vits14_pretrain.pth --stepp all_ViT_small_input_700_big_nn_checkpoint_20240827-1935.pth \
    --checkpoint "$MODEL" --output data/risk --device cuda:0 --resume
done
python -m scripts.train.train_stepp_head --input data/risk/*/*/*.npz --output "$OUT/stepp" \
  --val-scenes $(scenes dev) --test-scenes $(scenes test) --teacher-threshold 0.5 \
  --seed 42 --epochs 10 --batch-size 16 --threads 2 --device cpu
python -m scripts.eval.camera_consistency --input data/r2/GdvgFV5R1Z5/6633 --output "$OUT/camera.json"
```

教师来自 [STEPP](https://github.com/RPL-CS-UCL/STEPP-Code) 的 all-data MLP 和 DINOv2 ViT-S/14。前者 SHA-256 为 dced85950d845617712d3bc4084740249c322353b2b1c6751b647d8af71680ed，后者为 b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9。教师代价为截断到 0 至 10 的重建 MSE 除以 10，按面积对齐到 16×16 网格。学生读取冻结 S1 RGB 编码器当前帧 token，使用独立 MLP。代理正类阈值固定为 0.5，学生阈值只在开发集按平衡准确率选择。没有碰撞真值，教师也可能出错。

## 额外场景复核的事前约定

第一组 7 场景分析之后，观察到 4 步共享噪声与自适应前缀在转弯航向上的副作用。以下追加检验使用本次训练清单中缺席的 5 个候选场景，以首次启动复核时已完成校验和解包的全部场景为准，至少 3 个。固定清单后禁止替换。它们最初预留作训练，未参与当前权重拟合、开发选择和上述首轮测试。它们也来自官方训练分区，不视为官方未见集。

- 每场景按路线 ID 哈希选前 6 条合格录像。用种子 314 比较独立噪声 10 步和共享噪声 4 步。
- 对同一组 4 步候选比较默认均值、原自适应前缀和 1° 约束版。约束作用于从当前位姿到本次轨迹 0.5 m 弧长点的弦方向，相对本次未经平滑的均值轨迹。若改动过大，逐次缩小整条修正量。失败或退化时退回均值。约束不会使用专家未来。
- 主要观察衔接误差和专家误差相对于 10 步均值的变化，另看专家未来 0.5 m 弦方向相对机身偏转至少 20° 时的角度误差。与主报告按相邻机身姿态变化至少 5° 分组的定义不同。两项指标各自按可配对样本汇总。若转弯航向没有改善，保留负结果。
- 高层复核冻结两份 LoRA，在相同新场景上按原标准选择全部合格子任务，核对原地判定的配对正确率、首次 DONE 在终点的比例。高层生成用同一确定性解码设置。若排班允许，再用种子 314 复核第一组场景的运动结果。

运行 `scripts/eval/confirm_irostraj.sh` 的 prepare、motion、report、goal、reseed 子命令。追加实验为探索性复核。置信区间只表达场景抽样不确定性，未校正多重比较。
