# 复现拆分训练与导航实验

[实验结论](closed_loop_results.md) · [输入数据与早期回放](protocol.md) · [匹配清单](report_sources.json) · [聚合报告](recorded_results.json)

## 用一张照片试验

在 Linux 的研究数据目录运行下列命令。设 `SRC` 为本仓库的绝对路径，`MODEL` 为已下载的 [N1-DualVLN](https://huggingface.co/InternRobotics/InternVLA-N1-DualVLN) 目录。服务器工作目录为 `/root/autodl-tmp/vln`，更新后的源码快照在 `cli_lab_3`。本机适配器在本工作树的 `results/dualvln/round3/`，两地的 `full.pt` 与 `outline.pt` 分别相同。原数据和权重不入 Git。

```bash
export SRC="$PWD/cli_lab_3"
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

# 训练两份完整指令的适配器，另复现短目标第二个种子。
bash "$SRC/scripts/eval/fit_full_route.sh"
python -u -m scripts.train.train_goal_lora --model "$MODEL" --episodes data/g2/train.full.jsonl \
  --output "$R3/outline.pt" --outline --rank 8 --epochs 2 --lr 5e-5 --seed 42 --log-every 100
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
  --output "$R3/boundaries.json"
```

## 交互执行

保持一个干净的环境，尤其避免继承其他回放的权重或轨迹选择配置。历史帧预处理缓存只缓存不可变图像的预处理结果。控制器本次使用相同的 4 步积分和共享噪声。原始基线与查询顺序更换使用同一个冻结的源码快照。新增诊断会多写可视化字段，不应改变默认动作。

```bash
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2
export INTERNVL_ATTN_IMPLEMENTATION=sdpa INTERNVL_VECTORIZED_VISION=1
export INTERNVL_S1_FAST_PATH=1 INTERNVL_S1_RGB_GRAPH=1 INTERNVL_S1_CUDA_GRAPH=1
export INTERNVL_S1_EULER_STEPS=4 INTERNVL_S1_NOISE=shared INTERNVL_PREPROCESS_CACHE=1
export INTERNVL_QUERY_ORDER=prefill
unset INTERNVL_GOAL_MODEL INTERNVL_GOAL_LORA INTERNVL_GOAL_OUTLINE INTERNVL_VERIFY_GOAL_DONE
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
