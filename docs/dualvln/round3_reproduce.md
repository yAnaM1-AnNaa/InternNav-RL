# 复现拆分训练与导航实验

[实验结论](closed_loop_results.md) · [输入数据与早期回放](protocol.md) · [匹配清单](report_sources.json) · [聚合报告](recorded_results.json)

## 在服务器上检查已归档的结果

工作目录为 `/root/autodl-tmp/vln/InternNav-RL`。项目开发、单元测试、计分与复现均在服务器执行。先运行 `export PATH=/root/miniconda3/bin:$PATH`。已有输出仅用于复核。以下历史命令含训练及运行示例，复跑时请使用新的输出目录，并保留原始数据。

本页也收录后续实验的运行方法。`ce_distant` 两个策略的 43 条长路线已经完成。受阻恢复闭环、原始 FGR2R 子句监督的 `fgr_outline.pt` 和九组流式计时仍是待运行项目。已测的原文清单权重为 `source_outline.pt`。可用[报告清单](report_sources.json)核对哪些结果已经归档。

在服务器的研究工作树中，离线看板位于 `results/dualvln/round3/index.html`。可以查看闭环指标、切换场景、跳转到动作和画面。打开 `subtasks.html`，用参照选择框在原始对齐标注和按原文还原的分段之间切换。两种参照只有文字不同，画面时刻相同。页面内嵌数据，浏览不需要网络。权重、图像和原始指令只在本地和授权服务器保留。

没有模拟器、显卡或模型基座时，仍可用以下命令生成不含图片的汇总页。第二条需要随实验保留的 0.4 MB 文本分类器权重。运行位置为仓库根目录。文本工具只依赖 Python 标准库。为保证保留每个字符，前一段结尾可能包含空格，原文区间使用从零开始的左闭右开字符下标。

```bash
python -m scripts.eval.build_review_index --summary-only --root results/dualvln/round3/overview
python -m scripts.eval.split_instruction --weights results/dualvln/round3/boundary.json \
  --instruction "Leave the room, turn left and stop at the bathroom entrance." --attach-end
```

实测返回 `[0, 16)` 和 `[16, 60)` 两段。可另外用 `--outline` 传入一份原始 JSON 字符串数组，让清单参与切点选择。该工具只负责文本，不向机器人发送动作。

## 用一张照片试验

在 Linux 的研究数据目录运行下列命令。设 `SRC` 为本仓库的绝对路径，`MODEL` 为已下载的 [N1-DualVLN](https://huggingface.co/InternRobotics/InternVLA-N1-DualVLN) 目录。服务器工作目录为 `/root/autodl-tmp/vln`，受 Git 管理的工作树在 `InternNav-RL`。`cli_lab_3` 仅为旧快照。复核用的权重在 `InternNav-RL/results/dualvln/round3/`，原始实验文件留在 `outputs/round3/`。原数据和权重不入 Git。

```bash
cd /root/autodl-tmp/vln
export PATH=/root/miniconda3/bin:$PATH
export SRC="$PWD/InternNav-RL"
export MODEL="$PWD/models/InternVLA-N1-DualVLN"
export PYTHONPATH="$SRC${PYTHONPATH:+:$PYTHONPATH}"
export OUT="$PWD/outputs/round2" R3="$PWD/outputs/round3"
export PYTHONUTF8=1 TOKENIZERS_PARALLELISM=false
python -m scripts.eval.plan_route --model "$MODEL" \
  --image data/g2/frames/17DRP5sb8fy/2464/000000.png \
  --instruction "Leave the room, turn left and stop at the bathroom entrance." \
  --adapter "$R3/full.pt" --outline-adapter "$R3/outline.pt"
```

服务器用两份真实权重得到以下标准输出。起点只有一张图，逐步模型还没有收到前一段的 STOP。

```json
{"decision": "NEXT Leave the room.", "outline": ["Leave the room.", "Turn left and stop at the bathroom entrance."]}
```

[单次预测入口](../../scripts/eval/plan_route.py)只需图像和英文指令，无需安装模拟器。使用训练场景照片和另写的指令演示接口，不能当作泛化结果。输出 JSON 的 `decision` 是当前一步，`outline` 是从起点一次性生成的候选清单。只传一个适配器即可只执行对应的任务。要看执行后的重规划，使用新观测，去掉 `--outline-adapter`，传入 `--history attempts.json`，内容例如 `[{"step":"Leave the room.","outcome":"stop"}]`。最多八个已结束的局部尝试，允许 `stop`、`blocked` 和 `step_timeout`。这个入口只生成文字。

## 运行环境与数据

- 训练与推理环境为 Python 3.12.3，PyTorch 2.12.1+cu130，Transformers 4.51.0，diffusers 0.33.1，accelerate 1.16.0，safetensors 0.8.0，Pillow 12.2.0，NumPy 2.5.5，SciPy 1.18.1。视觉 SDPA 优化检查 Transformers 的精确版本。分词边界回归另外使用 scikit-learn。新训练请使用新的输出目录，避免覆盖既有模型和正式结果。
- 交互环境另在 Python 3.9 的独立环境安装具备 EGL 的 headless Habitat-Sim 0.3.3。默认解释器位置为 `cache/sim/env/bin/python`，可以通过 `--sim-python` 指定。主进程不导入 Habitat-Sim。高斯场景另需 gsplat 1.5.3。本次主机已准备依赖路径的片段在 `cache/cli_gs/env.sh`，不要求其他主机复制本机的二进制文件。
- 依据各数据集许可获得 [Scene-N1](https://huggingface.co/datasets/InternRobotics/Scene-N1) 的 `mp3d_ce.tar.gz` 和 [InternData-N1](https://huggingface.co/datasets/InternRobotics/InternData-N1/tree/main/vln_ce/raw_data/r2r) 的三个 split 压缩包。把任务文件放在同一个目录，命名为 `train.json.gz`、`val_seen.json.gz`、`val_unseen.json.gz`。下面的命令检查[归档及场景内容散列](../../scripts/eval/configs/mp3d_ce_sha256.json)，只取 12 组 GLB 与 navmesh。测试专用的 [Habitat 网格](https://huggingface.co/datasets/ai-habitat/habitat_test_scenes) 放到 `data/hab`，[Habitat-GS](https://huggingface.co/datasets/RukawaY/gs_scenes) 的 `<场景>.gs.ply`、同名 `.navmesh`、`val.json.gz` 和 `train.json.gz` 放到 `data/gs`。
- 从 [VLN-CE 官网](https://jacobkrantz.github.io/vlnce/data) 取得 `R2R_VLNCE_v1-3_preprocessed` 中的 `val_unseen/val_unseen.json.gz` 和 `val_unseen/val_unseen_gt.json.gz`。这两个文件只在离线复核时读取，分开保存，不能覆盖原始任务。未见场景密集轨迹压缩包的 SHA-256 为 `46a2e02c4a5e3b9d3d3c936009cbe1a4e9ea8f34156589f1e69ff1ff7080c044`。

```bash
# 本机已有平铺资源时，直接运行第二条核验命令。
python -m scripts.eval.prepare_ce_scenes --archive mp3d_ce.tar.gz --episodes split_files --root data/n1
python -m scripts.eval.prepare_ce_scenes --root data/n1
```

## 训练清单与 LoRA

按[原协议](protocol.md)准备 `data/iros`、`data/r2` 和 `data/g2`。生成 G3 时用下列五个场景的独立清单，只转换 test。它们的录像也位于 `data/r2`。已有转换清单的主机直接执行 `full_instructions` 即可。代码会核对场景审计和各图像路径，拒绝覆盖内容不同的文件。

```bash
cat > g3_splits.json <<'JSON'
{"train":[],"dev":[],"test":["29hnd4uzFmX","7y3sRwLe3Va","82sE5b5pLXE","SN83YJsR3w2","V2XKFyX4ASd"],"calibration":[]}
JSON
python -m scripts.dataset_converters.iros_routes --root data/iros --output data/r2 \
  --include-depth --scenes 29hnd4uzFmX 7y3sRwLe3Va 82sE5b5pLXE SN83YJsR3w2 V2XKFyX4ASd
python -m scripts.dataset_converters.iros_decisions --routes data/r2 \
  --episodes data/iros/train.json.gz --fgr2r data/iros/FGR2R_train.json \
  --connectivity data/iros/connectivity --splits g3_splits.json --output data/g3
python -m scripts.dataset_converters.full_instructions --routes data/r2 \
  --decisions data/g2 --audit data/g2/audit.json
python -m scripts.dataset_converters.full_instructions --routes data/r2 \
  --decisions data/g3 --audit data/g3/audit.json --splits test

# 训练逐步、起点清单、原文监督起点清单，另复现短目标第二个种子。
bash "$SRC/scripts/eval/fit_full_route.sh"
python -u -m scripts.train.train_goal_lora --model "$MODEL" --episodes data/g2/train.full.jsonl \
  --output "$R3/outline.pt" --outline --rank 8 --epochs 2 --lr 5e-5 --seed 42 --log-every 100
python -u -m scripts.train.train_goal_lora --model "$MODEL" --episodes data/g2/train.full.jsonl \
  --output "$R3/source_outline.pt" --outline --source-spans --rank 8 --epochs 2 --lr 5e-5 --seed 42 --log-every 100
bash "$SRC/scripts/eval/repeat_goal.sh" 314
```

完整指令的训练、开发、G2、G3 清单对应 SHA-256 前缀为 `f34d0c26553b`、`12febf2e8450`、`3e21c8355b88`、`8248cbbdb235`。两轮训练后逐步权重为 `ee950d962deb28adf599eb8979edb678a33de0677df3e619f642811a4fc31d76`，清单权重为 `6d490a704f834e28cbad26714d188feccf67091002dd5206ff6df5409c85e757`。散列用于核验本次文件，重新训练受库版本和浮点实现影响。

```bash
common=(--model "$MODEL" --adapter "$R3/full.pt" --batch-size 12 --vectorized-vision --seed 42)
python -m scripts.eval.goal_diagnostics "${common[@]}" --episodes data/g2/test.full.jsonl \
  --modes self_history teacher history_free image_free goal_swap --output "$R3/full_diag/predictions.jsonl"
python -m scripts.eval.goal_diagnostics "${common[@]}" --episodes data/g3/test.full.jsonl \
  --modes teacher self_history image_free --output "$R3/full_confirm/predictions.jsonl"
for group in full_diag full_confirm; do
  python -m scripts.eval.route_fidelity --input "$R3/$group/predictions.jsonl" --output "$R3/$group/fidelity.json"
done
sets=(data/g2/test.full.jsonl data/g3/test.full.jsonl)
preds=("$R3/full_diag/predictions.jsonl" "$R3/full_confirm/predictions.jsonl")
python -m scripts.eval.outline_diagnostics --model "$MODEL" --adapter "$R3/outline.pt" \
  --episodes "${sets[@]}" --stepwise "${preds[@]}" --vectorized-vision --gray --batch-size 12 \
  --output "$R3/outline_eval"
python -m scripts.eval.route_boundaries --train data/g2/train.full.jsonl --dev data/g2/dev.full.jsonl \
  --test "${sets[@]}" --stepwise "${preds[@]}" \
  --outline "$R3/outline_eval/0/predictions.jsonl" "$R3/outline_eval/1/predictions.jsonl" \
  --output "$R3/boundaries.json" --export "$R3/boundary.json"
python -m scripts.eval.outline_diagnostics --model "$MODEL" --adapter "$R3/source_outline.pt" \
  --episodes "${sets[@]}" --stepwise "${preds[@]}" --vectorized-vision --gray --batch-size 12 \
  --output "$R3/source_outline_eval"
python -m scripts.eval.source_retention --test "${sets[@]}" --stepwise "${preds[@]}" \
  --weights "$R3/boundary.json" --outline "$R3/outline_eval/0/predictions.jsonl" "$R3/outline_eval/1/predictions.jsonl" \
  --replacement "$R3/source_outline_eval/0/predictions.jsonl" "$R3/source_outline_eval/1/predictions.jsonl" \
  --output "$R3/retention.json"
python -m scripts.eval.export_decompositions --root "$R3" --datasets data \
  --boundary-model "$R3/boundary.json" --replacement "$R3/source_outline_eval" --output "$R3/subtasks.html"
```

原文监督只改目标序列，仍使用原版 N1 提示和 160 个生成 token。文本模型在本地 scikit-learn 1.2.2 上额外导出，训练和开发集的切点都和 scikit-learn 一致。两组留出报告与先前脚本完全相同。图像权重和原文切分器联合使用的示例为

```bash
python -m scripts.eval.plan_route --model "$MODEL" \
  --image data/g2/frames/17DRP5sb8fy/2464/000000.png \
  --instruction "Leave the room, turn left and stop at the bathroom entrance." \
  --outline-adapter "$R3/source_outline.pt" --boundary-model "$R3/boundary.json" --attach-end
```

返回的 `outline` 为模型生成的英文清单，`source.spans` 来自输入原句。清单非法时，命令行工具返回 `outline_error` 并提供纯文本的区间建议。接入在线任务时，执行器对非法清单拒绝执行。启动前设置 `INTERNVL_GOAL_OUTLINE` 为完整清单适配器，选择性设置 `INTERNVL_GOAL_BOUNDARIES` 为文本权重。后者也会启用终点动词修正。在线逐步模型则只设 `INTERNVL_GOAL_LORA`，不要与清单同时设置。见[执行入口](../closed_loop_vln.md)。

## 交互执行

保持一个干净的环境，尤其避免继承其他回放的权重或轨迹选择配置。历史帧预处理缓存只缓存不可变图像的预处理结果。控制器本次使用相同的 4 步积分和共享噪声。原始基线与查询顺序更换使用同一个冻结的源码快照。新增诊断会多写可视化字段，不应改变默认动作。

```bash
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2
export INTERNVL_ATTN_IMPLEMENTATION=sdpa INTERNVL_VECTORIZED_VISION=1
export INTERNVL_S1_FAST_PATH=1 INTERNVL_S1_RGB_GRAPH=1 INTERNVL_S1_CUDA_GRAPH=1
export INTERNVL_S1_EULER_STEPS=4 INTERNVL_S1_NOISE=shared INTERNVL_PREPROCESS_CACHE=1
export INTERNVL_QUERY_ORDER=prefill
unset INTERNVL_GOAL_MODEL INTERNVL_GOAL_LORA INTERNVL_GOAL_OUTLINE INTERNVL_GOAL_BOUNDARIES INTERNVL_VERIFY_GOAL_DONE
unset INTERNVL_TRAJECTORY_CONFIG INTERNVL_PLANNING_MEMORY_ADAPTER INTERNVL_VISUAL_HISTORY_MODE
unset INTERNVL_MEMORY_ISOLATE INTERNVL_MEMORY_GAIN INTERNVL_ENABLE_ANCHOR_PREFIX_CACHE
unset INTERNVL_ANSWER_CACHE

r2r=(python -u -m scripts.eval.run_interactive --dataset r2r --episodes data/n1/val_unseen.json.gz
     --root data/n1 --model "$MODEL" --adapter "$R3/full.pt" --resume)
first=(--limit 6 --capture-stride 4)
next=(--skip 6 --limit 12 --capture-stride 6)
arms=(--arms direct lora sentence)
"${r2r[@]}" "${first[@]}" "${arms[@]}" --output "$R3/ce_main"
INTERNVL_VISUAL_HISTORY_MODE=coverage \
  "${r2r[@]}" --limit 6 --capture-stride 6 --arms direct lora --output "$R3/ce_memory"
INTERNVL_TRAJECTORY_CONFIG="$SRC/scripts/eval/configs/nextdit_bearing_limit.json" \
  "${r2r[@]}" --limit 6 --capture-stride 6 --arms direct --output "$R3/ce_limited"
INTERNVL_QUERY_ORDER=answer_first \
  "${r2r[@]}" "${first[@]}" "${arms[@]}" --output "$R3/ce_answer"

env -u INTERNVL_PREPROCESS_CACHE python -u -m scripts.eval.run_interactive --dataset landmarks \
  --episodes "$SRC/scripts/eval/configs/paired_landmarks.json" --root data/hab \
  --model "$MODEL" --adapter "$OUT/goal_pair.pt" --arms direct lora history_free guide \
  --output "$R3/landmark_main" --capture-stride 4 --resume
```

交互脚本从单条指令开始。每个回合完成后落盘，`--resume` 在配置、权重、任务和样本顺序核对一致时才跳过已完成记录。若生成器版本、模型内容或底层库变了，使用新目录重新评测。旧版日志只保留前 9 个轨迹点，新版另外保存完整轨迹，两版都可按相同短前缀复核。

### 第二批与长路线

下列命令接在上面的 Bash 进程中。首轮和第二轮的清单只按场景内的哈希顺序取样。长路线另用新的最小距离门槛，此时 `--limit` 作用于剔除前 12 条并按距离过滤后的样本。原地和前进控制不使用模型。

```bash
"${r2r[@]}" "${next[@]}" "${arms[@]}" --output "$R3/ce_extra"
INTERNVL_QUERY_ORDER=answer_first \
  "${r2r[@]}" "${next[@]}" --arms direct lora --output "$R3/ce_extra_answer"
python -m scripts.eval.query_order_audit --root "$R3" --output "$R3/order_audit.json"

sim=(python -m scripts.eval.run_interactive --episodes data/n1/val_unseen.json.gz --root data/n1 --dataset r2r)
"${sim[@]}" --arms stationary forward --resume --output "$R3/ce_priors"
long=(--after-rank 12 --min-start-m 10 --limit 5)
"${sim[@]}" "${long[@]}" --arms stationary --resume --output "$R3/ce_distant_prior"
INTERNVL_QUERY_ORDER=answer_first \
  "${r2r[@]}" "${long[@]}" --arms direct --capture-stride 4 --output "$R3/ce_distant"
INTERNVL_QUERY_ORDER=answer_first INTERNVL_VISUAL_HISTORY_MODE=coverage_start \
  "${r2r[@]}" "${long[@]}" --arms direct --capture-stride 4 --output "$R3/ce_distant_mem"

gs=(python -m scripts.eval.run_interactive --dataset gs --root data/gs --episodes data/gs/val.json.gz --resume)
"${gs[@]}" --arms stationary forward --keep-near --output "$R3/gs_prior"
"${gs[@]}" --arms stationary forward meters metric_text --output "$R3/gs_far"
python -m scripts.eval.gs_instruction_controls --reference "$R3/gs_far/metric_text" \
  --output "$R3/gs_controls" --resume
"${gs[@]}" --model "$MODEL" --adapter "$R3/full.pt" --limit 5 --capture-stride 8 \
  --arms direct lora sentence --output "$R3/gs_main"
```

### 受阻后的单次恢复

两种恢复均使用固定的直接执行日志并校验共同的前缀。涉及重新渲染的新动作必须使用原模型和模拟器。恢复组刻意保持最初约定的 `outline.pt`，训练时保留原文的新权重另列评测。

```bash
python -m scripts.eval.route_progress --train data/g2/train.full.jsonl --test "${sets[@]}" \
  --routes data/r2 --output "$R3/progress.json"
contact=(python -u -m scripts.eval.recover_contact --model "$MODEL" --episodes data/n1/val_unseen.json.gz
         --root data/n1 --progress "$R3/progress.json" --outline-adapter "$R3/outline.pt" --resume)
INTERNVL_QUERY_ORDER=answer_first "${contact[@]}" --limit 6 \
  --direct "$R3/ce_answer/direct" --output "$R3/ce_contact"
INTERNVL_QUERY_ORDER=answer_first "${contact[@]}" --skip 6 --limit 12 \
  --direct "$R3/ce_extra_answer/direct" --output "$R3/ce_extra_contact"
```

### 原始子句复核

用作者发布的 [Fine-Grained R2R](https://github.com/YicongHong/Fine-Grained-R2R) 的验证文件。推理时只需要模拟器起点和英文文字。标签文件由评分脚本单独读取。评分锁定这次[预先指定的样本和文件散列](fgr_transfer_plan.md)，包括两份 LoRA、文本分类器和任务清单。复训权重不同则需要明示新版本，不能把该结果冒充锁定的复核。

```bash
python -m scripts.eval.capture_route_starts --episodes data/n1/val_unseen.json.gz --root data/n1 \
  --output "$R3/ce_starts"
python -u -m scripts.eval.predict_start_outlines --model "$MODEL" --original "$R3/outline.pt" \
  --source "$R3/source_outline.pt" --starts "$R3/ce_starts/starts.jsonl" \
  --output "$R3/ce_predict" --batch-size 24 --resume
python -m scripts.eval.score_clause_transfer --episodes data/n1/val_unseen.json.gz \
  --starts "$R3/ce_starts/starts.jsonl" --clauses data/iros/FGR2R_val_unseen.json \
  --weights "$R3/boundary.json" --predictions "$R3/ce_predict" \
  --exclude "$R3/ce_main/direct" "$R3/ce_extra/direct" "$R3/ce_distant_prior/stationary" \
  --output "$R3/transfer.json"
```

下面是独立的 FGR2R 训练对照。评分时把上面的输入任务原件放在 `$R3/raw/val_unseen.json.gz`。先准备预留指令，训练进程仅加载 G2 训练图片与 FGR2R 训练集，预测进程不读取分类器或验证标注。

```bash
python -m scripts.train.fit_fgr_boundaries --train data/iros/FGR2R_train.json \
  --dev data/g2/dev.full.jsonl --exclude data/g2/test.full.jsonl data/g3/test.full.jsonl \
  --starts "$R3/ce_starts/starts.jsonl" --output "$R3/fgr_split"
python -m scripts.eval.score_fgr_boundaries --root "$R3" --clauses data/iros/FGR2R_val_unseen.json
python -m scripts.eval.score_clause_adapter --root "$R3" --prepare
python -u -m scripts.train.train_goal_lora --model "$MODEL" --episodes data/g2/train.full.jsonl \
  --output "$R3/fgr_outline.pt" --outline --fgr-clauses data/iros/FGR2R_train.json \
  --rank 8 --epochs 2 --lr 5e-5 --seed 42 --log-every 100
python -u -m scripts.eval.predict_start_outlines --model "$MODEL" --source "$R3/fgr_outline.pt" \
  --starts "$R3/ce_starts/held.jsonl" --output "$R3/fgr_predict" --batch-size 24 --resume
python -m scripts.eval.score_clause_adapter --root "$R3" --clauses data/iros/FGR2R_val_unseen.json
```

## 历史选择、轨迹和频率

`sets` 沿用上面的两份完整留出指令清单。使用[之前的轨迹回放](protocol.md)中保存的增量。第一组是开发集，只用于检查。三组评价输出按首批、独立场景、首批换种子的顺序保存。保留 4 动作的配置见 [nextdit_preserve_block.json](../../scripts/eval/configs/nextdit_preserve_block.json)。

```bash
for tag in g2 g3; do
  for mode in landmark coverage; do
    python -m scripts.eval.probe_landmarks --mode "$mode" --episodes "data/$tag/test.full.jsonl" \
      --routes data/r2 --output "$R3/${mode}_${tag}.json"
  done
done
python -m scripts.eval.probe_old_views --episodes "${sets[@]}" --routes data/r2 \
  --mode coverage --output "$R3/old_views"
python -m scripts.eval.probe_old_views --episodes "${sets[@]}" --routes data/r2 \
  --mode coverage_start --output "$R3/start_views"
python -m scripts.eval.probe_memory_drift --episodes "${sets[@]}" --routes data/r2 --output "$R3/drift"
recordings=("$OUT/dev4/prefill" "$OUT/t4s/prefill" "$OUT/independent/t4s/prefill" "$OUT/seed314/t4s/prefill")
python -m scripts.eval.exported_actions --recordings "${recordings[@]}" --output "$R3/actions"
python -m scripts.eval.benchmark_prefix_spread --recordings "${recordings[@]}" --output "$R3/dispersion.json"
python -m scripts.eval.handoff_window --recordings "${recordings[@]:1}" --output "$R3/window.json"
for comparison in restoration handoff; do
  python -m scripts.eval.exported_actions "--$comparison" --recordings "${recordings[@]:1}" --output "$R3/$comparison"
  short=${comparison/restoration/restore}
  python -m scripts.eval.exported_actions "--$comparison" --recordings "${recordings[0]}" --output "$R3/${short}_dev"
done
python -m scripts.eval.exported_actions --handoff --recordings "$OUT/t10/prefill" \
  "$OUT/independent/t10/prefill" "$OUT/seed314/t10/prefill" "$OUT/t4/prefill" "$OUT/t4sa/prefill" \
  --output "$R3/handoff_noise"
tags=(dev main held r314)
for i in 0 1 2 3; do
  python -m scripts.eval.multiscale_prefix --recordings "${recordings[i]}" --output "$R3/control_${tags[i]}.json"
done
bash "$SRC/scripts/eval/measure_dual_stream.sh"
```

九组流式计时均要求独占同一张卡，输入为 `$OUT/timing/test_warm.jsonl`。每组 15 个 7 秒窗，第一个预热，剩余 14 个匹配。速度、不同图像产生的轨迹数、S2 更新数、相机时间戳到控制结果的年龄分别统计。窗口内的图像按时间到达，动作不改变录像内容。

## 离线拆分复核

服务器导出的试拆页位于 `results/dualvln/round3/split_lab.html`。可以输入新的英文指令，页面使用内嵌的 `fgr_split/large.json` 推断。样本区用已归档的起点画面、参考子句和 LoRA 结果，按原始切点对比，未额外修正终点动词。输入新指令时不会运行视觉模型。重新生成需要保留初始画面、原始标注、预测及同口径分类器。

```bash
cd /root/autodl-tmp/vln/InternNav-RL
python -m scripts.eval.export_split_lab --root results/dualvln/round3 \
  --clauses ../data/iros/FGR2R_val_unseen.json --output results/dualvln/round3/split_lab.html
```

## 服务器上的一致性检查

在仓库根目录执行以下命令。全量切点复核需要生成的 `split_lab.html`，且 `node` 位于 PATH。没有这些条件时，测试文件会明确跳过全量校验。校验用 Node.js 执行受版本控制的模板代码，并将页面里嵌入的 JSON 当数据输入。它检查所有 1,839 条纯文本切分与 5,517 个投票结果，核对原文逐字还原和预留组汇总。浏览器布局需要另外验收。

```bash
cd /root/autodl-tmp/vln/InternNav-RL
export PATH=/root/miniconda3/bin:$PATH
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q tests/unit_test --tb=short -rs
```

## 离线重算

至少要有完整的回合 JSON 才能重算指标。录像图片只供可视化和逐帧查重。下面展示重算和导出单组的方式。服务器工作树中的 R2R 清单在 `results/dualvln/round3/raw`，密集轨迹目录在同级的 `reference`。全部汇总还需要保留早期实验文件，文件路径与校验值见 [recorded_results.json](recorded_results.json) 的 `source_sha256`，不需要启动仿真器。

```bash
manifest="$SRC/docs/dualvln/report_sources.json"
python -m scripts.eval.rescore_rollouts --root "$R3" --manifest "$manifest" \
  --episodes data/n1 --reference-dir R2R_VLNCE_v1-3_preprocessed --only ce_order ce_extra_order
python -m scripts.eval.export_rollouts direct="$R3/ce_main/direct" answer="$R3/ce_answer/direct" \
  --limit 6 --output "$R3/ce_order.html"
python -m scripts.eval.export_rollouts direct="$R3/ce_extra/direct" answer="$R3/ce_extra_answer/direct" \
  --skip 6 --limit 12 --output "$R3/ce_extra_order.html"
```

在服务器从仓库根目录重新生成整个总览时，先确认已保留各项试验文件。正式归档采用服务器上 Python 3.12 的重算文件。跨平台文件哈希可能受序列化和浮点运算影响。以新文件名输出汇总，避免误覆盖随代码发布的聚合报告。

```bash
cd /root/autodl-tmp/vln/InternNav-RL
r=results/dualvln/round3
python -m scripts.eval.rescore_rollouts --root "$r" --episodes "$r/raw" --reference-dir "$r/reference"
python -m scripts.eval.collect_vln_reports --root results/dualvln --manifest docs/dualvln/report_sources.json \
  --output "$r/verified.json"
python -m scripts.eval.build_review_index --root "$r" --report "$r/verified.json"
cmp docs/dualvln/recorded_results.json "$r/verified.json"
```

要重新生成全部配对轨迹页，使用相同的清单、排名和参考组。该步骤需要相机图与逐回合 JSON，耗时取决于磁盘。

```bash
cd /root/autodl-tmp/vln/InternNav-RL
python - <<'REPLAYS'
import json
from pathlib import Path
from scripts.eval.build_review_index import PAGES
from scripts.eval.export_rollouts import render

root = Path('results/dualvln/round3')
groups = json.loads(Path('docs/dualvln/report_sources.json').read_bytes())['rollouts']
for key, spec in groups.items():
    arms = {name: root / folder for name, folder in spec['arms'].items()}
    ref = spec['reference']
    render({ref: arms[ref], **arms}, root / (PAGES.get(key, key) + '.html'),
           skip=spec.get('skip', 0), limit=spec.get('limit'))
REPLAYS
python -m scripts.eval.build_review_index
```
