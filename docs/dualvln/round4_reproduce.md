# 第四轮 · 复核、训练与评测

全部命令供持有数据和模型的 Linux 环境使用。工作目录为项目根目录。一次运行使用同一个 `R4`，复核已有记录时直接指向原目录。希望重新采样时另设空输出目录。切勿把不同版本的中间文件放在同一目录。Windows 用于 SSH、校验传回的文件和阅读结果。

## 只复核已导出的导航表格

独立脚本只依赖 Python 3.10+ 和 NumPy。它不导入项目包。将路径替换为导出结果的目录即可。字段定义和量纲见下。原始导航文字、图像和基础模型均不在这三份 CSV 内。

```bash
python scripts/eval/check_panel_tables.py --csv-only results/dualvln/round4/tables/held_3
```

1. `episodes.csv` 每行是同一个英文指令下两种策略的结果。`uid` 标识指令，`scene` 和 `route` 联合标识路线，`part` 是该路线的整数指令 ID 升序序号。`exclusive` 表示该路线起点图像不与旧开发组重合。`source` 区分预留与旧路线。
2. `metrics.csv` 的 `main` 是全组，`long` 的起点测地距离至少为 10 m。`part1` 到 `part3` 按上述序号分层。`micro` 直接平均指令，`macro` 先在路线内平均，再对场景内的路线等权，最后对场景等权。`difference` 为场景等权的覆盖检索减原有界记忆。`lower`、`upper` 来自种子 42、10,000 次的成对场景重采样。`gained`、`lost` 是新增和丢失成功的指令数，不是路线数。
3. `scenes.csv` 是同一子组逐场景的两组均值与差。`audit.json` 保存 CSV 与计算脚本的 SHA-256。脚本先核对 CSV 哈希，再从逐指令列独立计算场景、总体、配对差与区间。CSV 只含已测得的逐回合指标，无法单独验证模拟器的测地距离或识别底图版本。

成功率、曾到达、SPL、nDTW、sDTW、明确停在 1 m 内、到过却未成功、误停、受阻、超时均用小数。终点距离和行走距离单位为米。`moves` 只计实际发出的平移与旋转命令。`s2` 包含俯视追加问答，`elapsed_s` 单位为秒。只有执行 STOP 且最终测地距离严格小于 3 m 才按成功计算。nDTW 使用密集参考、相邻重复位置去重的智能体轨迹、三维欧氏代价、精确动态规划和 3 m 归一化。

## 只复核已导出的 N1 损失与整句成绩

```bash
python scripts/eval/check_outline_tables.py --tables results/dualvln/round4/tables/outlines
```

这项复核也只依赖 Python 和 NumPy。`instructions.csv` 以指令与模型为键，保存 token 数、各组 NLL 总和、正确 token 数、失败类别和解码指标。预留 1,332 条按同一路线的三条合并，1,284 条具备可编码的教师答案。排除原因分别是段数超限和执行格式拒绝。分界取非末段结束引号所在 token，EOS 独立计算，剩余的 token 归为另一组。见[分组定义](round4_loss_partition.md)。

`metrics.csv` 中的 `count` 表示对应分母。`delta` 与区间相对此前 LoRA。`contribution_to_total_ce` 表示该组的 NLL 总量变化除以全部 44,380 个 token。三组贡献相加应等于每 token 的总 CE 变化。`outcomes.csv` 列出全部生成的互斥成败类别，`lower_loss_lost` 只看教师损失降低但整句由对转错的指令。脚本检查面板、排除原因和原始分母的指纹，再从逐例数值重新计算成对区间和汇总。CSV 本身不包含指令、模型权重、原始 token 或图片，所以该模式能复算统计量，无法独立核对原始预测内容。

## 具备原始文件时

本次使用一张 RTX 5090 D。主环境为 Python 3.12.3、PyTorch 2.12.1+cu130、Transformers 4.51.0、NumPy 2.5.5、Pillow 12.2.0、SciPy 1.18.1 和 Matplotlib 3.11.0。另有隔离的 Habitat-Sim 工作进程和 Habitat-Lab 环境。数据沿用[第三轮复现说明](round3_reproduce.md)。既有场景、特征和权重需要各自的授权。语料标签来源为 [FGR2R](https://github.com/YicongHong/Fine-Grained-R2R#data)，密集参考来自 [VLN-CE](https://github.com/jacobkrantz/VLN-CE)。预处理与原始任务在评分前逐条核对。

```bash
set -euo pipefail
export SRC="$PWD" ROOT="$(dirname "$PWD")"
export R3="$SRC/results/dualvln/round3" R4="$SRC/results/dualvln/round4"
export MODEL="$ROOT/models/InternVLA-N1-DualVLN"
export SIM="$ROOT/cache/sim/env/bin/python" PYTHONPATH="$SRC"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
# 本实例的工作进程需要单独指定 libEGL 所在目录
export LD_LIBRARY_PATH="$ROOT/cache/sim/glvnd/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet
mkdir -p "$R4"
git status --short --branch
git rev-parse HEAD
df -h "$R4"
nvidia-smi
```

### 先生成清单与冻结版本

```bash
python -m scripts.eval.route_panel --archive "$R3" --output "$R4/protocol/panels"
python - <<'PY'
import json
import os
from pathlib import Path

r = Path(os.environ['R4'])
expected = json.loads(Path('docs/dualvln/round4_panels.json').read_bytes())
result = json.loads((r/'protocol/panels/summary.json').read_bytes())
if result != expected:
    raise ValueError('Panel hashes differ')
PY
mkdir -p "$R4/code"
if [ ! -e "$R4/code/panel" ]; then
  git worktree add --detach "$R4/code/panel" e9f5460
fi
test "$(git -C "$R4/code/panel" rev-parse HEAD)" = "$(git rev-parse e9f5460)"
test -z "$(git -C "$R4/code/panel" status --porcelain)"
```

预留 444 条路线，扩展 169 条。扩展与上轮开发有交叉。在**干净的环境**使用既有模型默认配置，避免继承先前的 `INTERNVL_*` 开关。冻结工作树负责主比较、真实图像 LoRA 和清单预测。后续脚本用本轮最终代码。调用冻结代码时离开本仓库目录，避免 Python 把当前工作树置于 `PYTHONPATH` 之前。

```bash
run_frozen() (
  cd "$ROOT"
  PYTHONPATH="$R4/code/panel" CUDA_VISIBLE_DEVICES=0 python -u -m "$@"
)
run_pair() {
  local panel="$1"
  shift
  run_frozen scripts.eval.run_route_panel --model "$MODEL" \
    --panel "$R4/protocol/panels/$panel.json" \
    --episodes "$ROOT/data/n1/val_unseen.json.gz" --root "$ROOT/data/n1" \
    --sim-python "$SIM" --output "$R4/nav/$panel" --modes bounded coverage_start \
    --capture-stride 12 --seed 42 --resume "$@"
}
run_pair pilot --max-new 4
run_pair pilot
run_pair held
run_pair extension
```

每个策略各保存一份回合级 JSON、关键帧和身份清单。`--resume` 只复用与清单及配置匹配的记录。先核对已有进程、已完成记录和上次退出码再重启。按单卡串行执行。需要中断时保留原件，不把超时、被阻挡或错误停车的回合视为坏数据。

### 不加载导航模型，复核轨迹原件

```bash
for panel in held extension all; do
  CUDA_VISIBLE_DEVICES="" python -m scripts.eval.score_route_panel \
    --root "$R4" --archive "$R3" --cohort "$panel" --through 3
  CUDA_VISIBLE_DEVICES="" python scripts/eval/check_panel_tables.py \
    --root "$R4" --archive "$R3" --panel "$panel" --through 3
done
for panel in held extension; do
  CUDA_VISIBLE_DEVICES="" python -m scripts.eval.analyze_visual_history \
    --root "$R4" --archive "$R3" --panel "$panel" --through 3
  CUDA_VISIBLE_DEVICES="" python -m scripts.eval.fixed_path_history \
    --root "$R4" --archive "$R3" --panel "$panel" --through 3
done
```

第一套评分检查运行配置与清单，生成 `scores/<分组>_3`。第二套评分不复用项目里的轨迹评价函数。它读取原始指令、起止位置、动作、测地距离序列和密集参考，重计成功、路径长度和另外 13 个指标。采用逐行前缀最小值独立计算 DTW，再与第一套逐条记录、每个场景、总体、子组及区间对照。绝对和相对容差均为 10⁻¹¹。两套核算都使用日志中的测地距离。单独的模拟器重放用于检查已执行路径或指定截断前缀的位置和距离。

### 真实起点 LoRA、生成与 loss

在同一个 Bash 会话内使用上文的变量和 `run_frozen`。原始子任务标签取自训练语料，序列长度与可执行性筛选见[研究协议](round4_protocol.md)。默认第 2 轮是预定主比较。复现单个模型时可只跑种子 42。

```bash
for seed in 42 314; do
  run_frozen scripts.train.fit_clause_lora --model "$MODEL" \
    --train "$ROOT/data/g2/train.full.jsonl" --dev "$ROOT/data/g2/dev.full.jsonl" \
    --clauses "$ROOT/data/iros/FGR2R_train.json" --reference "$R3/source_outline.pt" \
    --output "$R4/train/seed$seed" --seed "$seed" --rank 8 --epochs 4 --lr 5e-5 --resume
done

predict_clauses() {
  local tag="$1" adapter="$2" folder="$R4/predict/$1" f
  mkdir -p "$folder"
  for f in raw ce_starts ce_main ce_extra ce_distant_prior transfer.json fgr_split ce_predict; do
    if [ ! -e "$folder/$f" ]; then ln -s "$R3/$f" "$folder/$f"; fi
    test "$folder/$f" -ef "$R3/$f"
  done
  if [ ! -e "$folder/fgr_outline.pt" ]; then ln -s "$adapter" "$folder/fgr_outline.pt"; fi
  test "$adapter" -ef "$folder/fgr_outline.pt"
  run_frozen scripts.eval.predict_start_outlines --model "$MODEL" \
    --source "$folder/fgr_outline.pt" --starts "$R3/ce_starts/held.jsonl" \
    --output "$folder/fgr_predict" --batch-size 24 --resume
  run_frozen scripts.eval.score_clause_adapter --root "$folder" \
    --clauses "$ROOT/data/iros/FGR2R_val_unseen.json"
}
predict_clauses seed42_e2 "$R4/train/seed42/epoch2.pt"
predict_clauses seed42_e3 "$R4/train/seed42/epoch3.pt"
python -u -m scripts.eval.score_clause_loss --model "$MODEL" --archive "$R3" \
  --clauses "$ROOT/data/iros/FGR2R_val_unseen.json" --output "$R4/held_loss" \
  --adapter seed42_e2="$R4/train/seed42/epoch2.pt" seed42_e3="$R4/train/seed42/epoch3.pt"
CUDA_VISIBLE_DEVICES="" python -m scripts.eval.audit_outline_learning --root "$R4" \
  --archive "$R3" --clauses "$ROOT/data/iros/FGR2R_val_unseen.json" --tags seed42_e2 seed42_e3
```

扩展到更多检查点时，先用对应的 tag 完成生成。每次计算 loss、生成汇总或导出查看器时给出完整的标签集合。复核不同适配器要同时保留每个 epoch 的 JSON 和 checkpoint。不要把 `resume.pt` 中优化器的参数交给推理程序。

### 仅用文字监督的大规模适配

```bash
python -u -m scripts.train.prepare_language_outlines --model "$MODEL" \
  --train "$ROOT/data/iros/FGR2R_train.json" --dev "$ROOT/data/g2/dev.full.jsonl" \
  --exclude "$ROOT/data/g2/test.full.jsonl" "$ROOT/data/g3/test.full.jsonl" \
  --starts "$R3/ce_starts/starts.jsonl" --manifest "$R3/fgr_split/training.json" --output "$R4/language_data"
python -u -m scripts.train.fit_language_outlines --model "$MODEL" --data "$R4/language_data" \
  --output "$R4/train/gray42" --seed 42 --rank 8 --lr 1e-4 --batch-size 4 --epochs 3 --resume
```

固定灰图训练仍需视觉基座生成一次图像嵌入。不得把这项当作只有文本编码器的成本。若在此模型上做候选排序，按[候选排序协议](round4_reranking.md)独立选择权重。

### 多种子、开发集组合与候选排序

确保两个种子的 4 轮真实图像训练、灰图训练均已结束。组合和重排使用本轮代码。在两个单项训练都已完成的空白汇总目录下，运行下面的片段。`mix` 的选择函数只有开发划分入口。`predict_clauses` 使用上文函数。重复跑生成会检查并复用已存记录。

```bash
python -m scripts.train.mix_clause_lora --model "$MODEL" --train "$R4/train" \
  --dev "$ROOT/data/g2/dev.full.jsonl" --clauses "$ROOT/data/iros/FGR2R_train.json" \
  --reference "$R3/source_outline.pt" --output "$R4/mix"
gray_epoch=$(python -c 'import sys,json;print(json.load(open(sys.argv[1]))["selected"])' "$R4/train/gray42/metrics.json")
mixed=$(python -c 'import sys,json;print(json.load(open(sys.argv[1]))["selected"])' "$R4/mix/summary.json")
tags=(seed42_e2 seed42_e3 seed42_e1 seed42_e4 seed314_e2 seed314_e3 seed314_e1 seed314_e4 "gray42_e$gray_epoch")
adapters=()
for tag in "${tags[@]}"; do
  p="$R4/train/${tag%_e*}/epoch${tag##*_e}.pt"
  predict_clauses "$tag" "$p"
  adapters+=("$tag=$p")
done
case "$mixed" in
  reference|seed42_e2|seed314_e2) ;;
  *) tags+=(mix_dev)
     predict_clauses mix_dev "$R4/mix/selected.pt"
     adapters+=("mix_dev=$R4/mix/selected.pt") ;;
esac
python -m scripts.eval.score_clause_loss --model "$MODEL" --archive "$R3" \
  --clauses "$ROOT/data/iros/FGR2R_val_unseen.json" --output "$R4/held_loss" --adapter "${adapters[@]}"
CUDA_VISIBLE_DEVICES="" python -m scripts.eval.audit_outline_learning --root "$R4" --archive "$R3" \
  --clauses "$ROOT/data/iros/FGR2R_val_unseen.json" --tags "${tags[@]}"
python scripts/eval/check_outline_tables.py --root "$R4"
python -m scripts.eval.figures.gen_fig_partition --root "$R4"
```

排序要求已训练的 `context/context.pt` 及对应语料指纹。候选只用指令与冻结切分器生成，最终混合权重按开发组选择。与上文批量生成不同，候选打分时两套 N1 都用灰图。

```bash
CUDA_VISIBLE_DEVICES="" python -m scripts.eval.prepare_reranking --model "$MODEL" --root "$R4" \
  --train "$ROOT/data/iros/FGR2R_train.json" --dev "$ROOT/data/g2/dev.full.jsonl" \
  --exclude "$ROOT/data/g2/test.full.jsonl" "$ROOT/data/g3/test.full.jsonl" \
  --starts "$R3/ce_starts/starts.jsonl" --manifest "$R3/fgr_split/training.json"
for tag in seed42_e2 "gray42_e$gray_epoch"; do
  p="$R4/train/${tag%_e*}/epoch${tag##*_e}.pt"
  python -m scripts.eval.predict_reranking --model "$MODEL" --root "$R4" --tag "$tag" --adapter "$p" --batch 8
  CUDA_VISIBLE_DEVICES="" python -m scripts.eval.score_reranking --root "$R4" --tag "$tag" --adapter "$p"
done
```

### 其余实验与验收

- [文本训练与基准](round4_text_results.md)和[格式扰动](round4_partial_formats.md)提供多种模型与数据分组的定义。[行动 LoRA](round4_action_lora.md)给出切换方式及测试。不要把行动对齐与通用英文切分的标签互换。
- [长程记忆与连续轨迹](round4_recorded_results.md)分别在固定录像和真实执行轨迹上读数。[同路径选图](round4_fixed_history.md)只重放请求，不重新推理。[原生环境](round4_lab_protocol.md)与自建环境的动作规则分开。
- [停车模型](round4_early_stop.md)、[组合停车](round4_joint_stop.md)和[接触恢复](round4_recovery_results.md)分别验证触发时刻、误停代价及切换目标后的恢复。先看每项实际完成的样本和冻结时间。
- 运行 `python -m pytest -q --disable-warnings tests/unit_test`。网页导出需要 Node.js，浏览器测试还使用 Playwright、Chromium、中文字体和 PyMuPDF。测试时选择浏览器可执行文件，启动脚本会在断网环境检查页面、目录链接、图片、表格宽度、分页、PDF 书签和每页标题。
