# 在一张 RTX 4090 上验证 DualVLN 轨迹记忆

在 `multi-step-instructions` 分支的仓库根目录运行。首轮回答三个问题：真实示范损失能否更新四个查询和两个记忆 MLP，同一场景是否能复原正确的历史，24 GB 显存能否完成这三次优化。室外路线成功率要在独立的验证集和闭环任务上测量。[设计与记忆时序](../ROAM_DualVLN_Outdoor_Design.md) · [单卡入口](../scripts/train/qwenvl_train/smoke_traj_memory.py)

## 算力与磁盘

建议一张 RTX 4090（24 GB）、8 vCPU、64 GB 主机内存和 **100 GB 可用持久数据盘**。系统盘独立时从现有环境启动。新机器若只有一块系统数据共用盘，可申请 **150 GB 总盘**。下表使用十进制 GB，环境和临时空间是预留值。[NVIDIA 4090 规格](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/)

| 持久数据盘项目 | 首轮预算 | 依据 |
| --- | ---: | --- |
| 一个公开 DualVLN 基座快照 | 16.8 GB | 四个权重分片共 16,767,232,438 字节。可复用原快照目录；本仓单卡入口从完整快照恢复异步视觉骨干。 |
| Python、PyTorch、CUDA 用户态依赖及安装缓存 | 20–30 GB | 估算值。在独立系统盘已有可用环境时可复用。 |
| 两个小场景的压缩包、所需帧和 Parquet | 5–10 GB | 首两个压缩包合计 305,018,422 字节。解包占用以选中场景实测值为准。 |
| 记忆权重、运行记录、临时文件和余量 | 15–30 GB | 每份 FP32 增量约 490.1 MiB。完整训练器保存全模型时还需为每份检查点另留约一个基座以上的空间，并计入优化器状态。 |

R2R 只是 InternData-N1 的一个部分。固定版本的 `vln_ce/traj_data/r2r` 有 61 个场景压缩包，共 **334.10 GB（311.16 GiB）**。完整数据预算要加上解包和实验产物。若需保留全部 R2R 压缩包、解包和多轮检查点，可先按 **1 TB 可扩容盘**预算，用首批场景的实际膨胀率校正。[官方模型分片](https://huggingface.co/InternRobotics/InternVLA-N1-DualVLN/tree/a698a9e898b4001621a319e1bc89f02ec715cc86) · [官方 R2R 分包及版本](https://huggingface.co/datasets/InternRobotics/InternData-N1/tree/7b05993b21813c3787f2f7f604bfc22b80c48c8e/vln_ce/traj_data/r2r)

## 选择数据

- 原始下载放在持久盘的 `raw/`，解好的场景放在 `scenes/`，实验输出放在 `runs/<run-id>/`。代码仓只保存数据清单、配置和小型回归样例。记录发布源、revision 或文件 SHA-256、场景、episode、指令索引、相机高度和视角。
- 最小场景 `gZ6f7yhEvPG.tar.gz` 为 69,184,469 字节，可先用于验证。第二个场景 `YmJkqBEsHnH.tar.gz` 为 235,833,953 字节，可单独留出。同一场景的回放、同一路线的多种语言描述以及重叠时间窗口归到同一 split，先按场景或路线划分再采样。两场景只用于检查管线；跨路线表现需要更多独立路线。
- 训练读取同一场景下的 `meta/episodes.jsonl`、`data/chunk-*/episode_*.parquet` 与 `videos/chunk-*/observation.images.*`。默认相机为 125 cm，前视 0°、下视 30°，使用前视 RGB、下视 RGB 和下视深度。有效路径必须含至少五个有坐标的规划轮次。纯评测指令 `val_unseen.json.gz` 缺少这些图像和监督。
- 正式室外数据用相同的版本管理方式保存日志、时间同步、相机内外参、坐标协议和标注版本。数据中显式区分同一任务的有序子指令与同一路线的语言改写。前者可跨已完成子段延续推理记忆，后者各自从路线起点训练。当前监督读取器按同场景、同 episode、同视角和同指令回放较早的有效坐标。后续更改模型参数时重新计算历史隐藏状态。[数据读取与样本构造](../internnav/dataset/internvla_n1_lerobot_dataset.py)

## 单卡运行

以下路径采用杭州实例的持久盘布局。`scene` 指向直接包含 `meta/`、`data/` 和 `videos/` 的目录。Hugging Face 的 R2R 文件需要该账号已获得数据集访问权限。首次选择数据时先在 CPU 完成预检，可独立于 GPU 计费进行。项目环境用 uv 创建，复用基础镜像中的 CUDA PyTorch。

杭州实例使用 Python 3.12.13、PyTorch 2.12.1+cu130、torchvision 0.27.1+cu130、transformers 4.51.0、diffusers 0.33.1、accelerate 1.4.0 和 PyArrow 26.0.1。uv 的虚拟环境通过 `--system-site-packages` 复用 CUDA PyTorch，项目依赖从清华 PyPI 镜像安装。在这台机器上绕过代理访问 Hugging Face 官方域名超时，魔搭可以直接下载发布方的全部模型分片，并逐个对照 SHA-256 校验。[魔搭 DualVLN 模型](https://www.modelscope.cn/models/InternRobotics/InternVLA-N1-DualVLN) · [清华 PyPI 镜像](https://mirrors.tuna.tsinghua.edu.cn/help/pypi/)

持久盘上的 Git 裸仓库为 `/root/rivermind-data/git/InternNav-RL.git`。本地通过 SSH 推送 `multi-step-instructions` 分支，服务器的训练工作区用 `git pull --ff-only` 同步。首次部署通过 Git bundle 完成。基座、场景、增量与运行日志保存在工作区之外，各次运行用 Git 提交 ID 关联代码。

```bash
cd /root/rivermind-data/InternNav-RL
disk=/root/rivermind-data
source "$disk/venvs/dualvln-memory/bin/activate"
ckpt="$disk/models/InternVLA-N1-DualVLN"
scene="$disk/scenes/gZ6f7yhEvPG"
run_dir="$disk/runs/traj-memory-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$run_dir"
set -o pipefail

python -m scripts.train.qwenvl_train.smoke_traj_memory \
  --checkpoint "$ckpt" --scene-dir "$scene" --check-data-only

CUDA_VISIBLE_DEVICES=0 python -m scripts.train.qwenvl_train.smoke_traj_memory \
  --checkpoint "$ckpt" --scene-dir "$scene" --seed 42 --cuda-memory-limit-gib 22 \
  --output-delta "$run_dir/traj-memory.safetensors" | tee "$run_dir/smoke.log"
```

省略 `--episode-index` 会在选定场景内选取首条有足够航点的路线并记录 ID。指定 `--episode-index`、`--instruction-index` 可以精确重放。预检需通过坐标、深度、下视帧以及长度校验。入口固定三组样本，其历史分别包含 0、1、4 个航点。最后一组必须触发一次历史压缩。每个样本监督一个当前 S1 帧，保留 32 个轨迹点。[验证入口](../scripts/train/qwenvl_train/smoke_traj_memory.py)

4090 验证以 BF16 冻结 Qwen 和 S1，四个查询与两个 MLP 使用 FP32。用 batch 1、短视觉上下文、梯度检查点和无动量 SGD 控制显存。发布基座的 BF16 权重约 15.62 GiB，新增训练参数及其梯度约 0.96 GiB，实际峰值还包括激活、工作区和 CUDA 缓存。`--cuda-memory-limit-gib 22` 限制 PyTorch 分配器；同时记录设备实际容量及 `peak_allocated_mib`、`peak_reserved_mib`。每组损失应有限，四条查询各自有梯度。有一个前驱的样本要更新单步 MLP，有四个前驱的样本要更新两套 MLP。增量权重须通过重载，首次保存或恢复时还会读取并校验基座分片的 SHA-256。[权重索引](https://huggingface.co/InternRobotics/InternVLA-N1-DualVLN/blob/a698a9e898b4001621a319e1bc89f02ec715cc86/model.safetensors.index.json)

## 杭州 4090 实测

代码版本 `93ddfdf` 在发布方公开的 **VL-LN-Bench** 上完成了三步有监督的流匹配。魔搭直连下载的 `traj_data/mp3d_split3/gZ6f7yhEvPG.tar.gz` 为 26,418,383 字节，SHA-256 为 `c6dd6f77cf4d8cc0a7224607ac8eb4a16b06de15a3eb4ae54fd69ff6915df52c`。该场景有两条路线。本次选择 episode 1、instruction 0，以每 4 帧为步长得到 6 个有效航点。复现时将上面的 `scene` 设为 `$disk/scenes/VL-LN-Bench/mp3d_split3/gZ6f7yhEvPG`，并保留种子 42。它是单独的公开基准数据集，正式 R2R 训练和评测使用各自的划分。此回放只用于工程验收。[魔搭公开场景包](https://www.modelscope.cn/datasets/InternRobotics/VL-LN-Bench/resolve/master/traj_data/mp3d_split3/gZ6f7yhEvPG.tar.gz)

| 当前样本的历史航点数 | 重放过程中的队列长度 | 流匹配损失 | 优化器实际更新的参数组 |
| ---: | --- | ---: | --- |
| 0 | 空 | 0.01706 | 四个本轮查询 |
| 1 | 1 | 0.01001 | 四个查询、单轮压缩 MLP |
| 4 | 1 → 2 → 3 → 1 | 0.02702 | 四个查询、单轮压缩 MLP、历史压缩 MLP |

三步共训练 128,479,232 个参数，四个查询在每一步都有非零梯度。第四轮历史压缩后，两个 MLP 的梯度范数分别为 0.01668 和 0.01649。GPU 分配器峰值为 **17,477.3 MiB 已分配、17,844 MiB 已预留**。驱动报告物理显存 49,140 MiB，实验将 PyTorch 的上限设为 22 GiB。这个实测支持用标准 24 GB 卡复验同样的短上下文配置，长上下文和使用 AdamW 的正式训练需要另测。

增量文件包含 9 个 FP32 张量，共 **490.1 MiB**，已逐项重载校验。服务器的 `/root/rivermind-data/runs/vlln-gpu-93ddfdf4-20261128T043848Z/` 保存了 `traj-memory.safetensors`、`smoke.log` 和含命令、代码版本及场景校验和的 `manifest.json`。三个损失来自同一路线的不同航点，不宜用来估计收敛速度或成功率。

同一增量在该路线的第六个有效航点做了离线推理。先用之前五个标注航点重建记忆，队列长度依次为 1、2、3、1、2。只给当前轮前视图和提示时，S2 自回归输出 `←←←←`，解析为四个左转动作。该帧记录的航点标签为 `197 259`，所以这次自由决策与坐标示范的输出分支不一致。另一次回放显式给出该坐标，得到形状 `[1,4,3584]` 的本轮查询与形状 `[1,32,3]` 的 S1 轨迹。固定种子 42、相同观测和两步去噪，仅将查询置零，轨迹在模型输出空间的 RMS 差异为 **0.14425**，两个输出均为有限值。该数值衡量查询对 S1 输出的影响；路线精度需用独立评测度量。运行目录中的 `check-inference.py` 和 `inference-check.jsonl` 保留了这两次推理的命令入口和结果。

首次载入官方权重还暴露了一个依赖兼容问题。原代码在 diffusers 0.33.1 下将 12 层 NextDiT 的 SwiGLU 中间宽度建成 1536，而发布权重是 1024。现按发布架构构建，四个分片完整载入，只有新增两套记忆 MLP 的八个权重和偏置从头初始化。[S1 前馈网络](../internnav/model/basemodel/internvla_n1/nextdit_traj.py) · [参数形状回归](../tests/unit_test/test_traj_queries.py)

## 正式训练与评测

首轮仍用示范轨迹做有监督的流匹配。通过单卡工程验证后，再在固定训练 split 联合训练查询、记忆和 S1，按场景留出验证与测试。若迁移到未做过导航微调的基座，先用航点、动作和 STOP 监督 S2，再进入轨迹阶段。GRPO 对应后续闭环奖励实验，有独立的采样和验收要求。[双系统训练脚本](../scripts/train/qwenvl_train/train_dual_system.sh) · [闭环训练规划](go2_grpo_guide_zh.md)

在同一预处理、基座、种子和轨迹采样条件下比较启用历史与强制空历史。两组均在本轮有效航点后读取四个可学习查询。记录划分清单、代码版本、命令与权重版本，按路线报告轨迹误差、停车错误、走错路口和闭环成功率。正式长路线训练目前按样本重放因果前缀，一条路线用满 $T$ 个坐标步时额外需要 $T(T-1)/2$ 次历史 S2 前向；训练耗时和显存基准应包含长路线。
