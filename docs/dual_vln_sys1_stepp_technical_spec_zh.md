# Dual VLN System 1 融合 STEPP 行走风险判别与深度信息保留技术方案规范

> **文档状态**：工程 / 实验可执行级技术规范（只读对齐仓库现有代码，**不修改仓库代码，不执行模型训练或 Isaac Sim 仿真**）  
> **基准代码库**：`/Users/shaocaoyang/github_repos/InternNav-RL`（分支 `main`，commit `55c1eba`）  
> **目标交付物**：`/Users/shaocaoyang/github_repos/InternNav-RL/docs/dual_vln_sys1_stepp_technical_spec_zh.md`  
> **信息分级与事实边界约定**：为确保工程可核查性与实验严谨性，全文严格区分三类陈述：
> - **`[Code-Verified]`（代码核验事实）**：直接核验自 `/Users/shaocaoyang/github_repos/InternNav-RL` 源文件行号、类/函数符号与配置参数，或公开权威论文/数据手册规格；
> - **`[Analytical]`（解析计算值）**：基于模型维度与算子结构的数学解析推导（全文统一口径：**`1 MAC = 2 FLOPs`**）；
> - **`[Empirical Target / Gate]`（经验目标与验收门禁）**：面向后续训练、蒸馏与实机/仿真评测设定的定量核查阈值，非已实测结果。

单卡验证深度线索与几何监督对风险判断的贡献，可运行 [RTX 3070 Laptop 三组离线对照](walkrisk_offline_3070_zh.md)。该实验使用冻结的 Sys1 特征和独立测试集，对应本文的视觉感知阶段。

---

## 目录

- [1. 总体架构概览、代码精确对齐与端到端统一张量流](#1-总体架构概览代码精确对齐与端到端统一张量流)
  - [1.1 Dual VLN Sys1 现行架构与代码锚点](#11-dual-vln-sys1-现行架构与代码锚点)
  - [1.2 Depth Anything ViT 严格冻结改造规范](#12-depth-anything-vit-严格冻结改造规范)
  - [1.3 端到端统一流水线与张量维度契约](#13-端到端统一流水线与张量维度契约)
- [2. Post-ViT MLP 模块结构与双通路下游 Risk 接口（R1）](#2-post-vit-mlp-模块结构与双通路下游-risk-接口r1)
  - [2.1 Post-ViT 约束定位：单隐层最小 MLP 与 STEPP 7 层对称瓶颈的关系](#21-post-vit-约束定位单隐层最小-mlp-与-stepp-7-层对称瓶颈的关系)
  - [2.2 `WalkRiskAdapterMLP` 精确 PyTorch `nn.Module` 规格与接口契约](#22-walkriskadaptermlp-精确-pytorch-nnmodule-规格与接口契约)
  - [2.3 精确参数量统计与 `MACs / FLOPs` 算力预算](#23-精确参数量统计与-macs--flops-算力预算)
  - [2.4 Risk 向量的下游计算双通路接口（Path A & Path B）](#24-risk-向量的下游计算双通路接口path-a--path-b)
- [3. STEPP 蒸馏策略与非开源 8 万张数据集替代方案（R1）](#3-stepp-蒸馏策略与非开源-8-万张数据集替代方案r1)
  - [3.1 为何不能直接拷贝 STEPP 预训练权重至 `DepthAnythingV2`](#31-为何不能直接拷贝-stepp-预训练权重至-depthanythingv2)
  - [3.2 离线冻结 Teacher 伪标签与跨分辨率空间对齐机制](#32-离线冻结-teacher-伪标签与跨分辨率空间对齐机制)
  - [3.3 六项协同蒸馏总损失函数与数学定义](#33-六项协同蒸馏总损失函数与数学定义)
  - [3.4 非开源 8 万张数据集的开源替代配方、域校准与两阶段课程](#34-非开源-8-万张数据集的开源替代配方域校准与两阶段课程)
- [4. 深度信息保留机制、深度增强 Risk 判断与网络形态对比（R2）](#4-深度信息保留机制深度增强-risk-判断与网络形态对比r2)
  - [4.1 冻结 ViT 下的三重深度信息防退化机制](#41-冻结-vit-下的三重深度信息防退化机制)
  - [4.2 利用深度信息进一步强化 Risk 判断能力](#42-利用深度信息进一步强化-risk-判断能力)
  - [4.3 ViT 后接其他形态网络的定量对比分析](#43-vit-后接其他形态网络的定量对比分析)
- [5. RealSense D455 相机规格、700×700 Resize 设计与原生分辨率分支（R3）](#5-realsense-d455-相机规格700700-resize-设计与原生分辨率分支r3)
  - [5.1 RealSense D455 硬件模态与 `InternNav-RL` 实时部署链路](#51-realsense-d455-硬件模态与-internnav-rl-实时部署链路)
  - [5.2 技术澄清：DINOv2 `518×518` 位置编码机制 vs STEPP 固定 `700×700`](#52-技术澄清dinov2-518518-位置编码机制-vs-stepp-固定-700700)
  - [5.3 分支 A：相机输入后 Resize 至 `700×700` 的设计与影响精算](#53-分支-a相机输入后-resize-至-700700-的设计与影响精算)
  - [5.4 分支 B：保留 D455 原生纵横比分辨率的方案与定量判定依据](#54-分支-b保留-d455-原生纵横比分辨率的方案与定量判定依据)
- [6. 三层可执行评价指标、消融矩阵与工程实施核对清单（R4）](#6-三层可执行评价指标消融矩阵与工程实施核对清单r4)
  - [6.1 第一层：深度信息保留能力指标（Depth Preservation Metrics）](#61-第一层深度信息保留能力指标depth-preservation-metrics)
  - [6.2 第二层：STEPP 行走风险分级能力指标（Walking Risk Grading Metrics）](#62-第二层stepp-行走风险分级能力指标walking-risk-grading-metrics)
  - [6.3 第三层：最终导航与避障能力指标（Navigation & Obstacle Avoidance Metrics）](#63-第三层最终导航与避障能力指标navigation--obstacle-avoidance-metrics)
  - [6.4 消融实验矩阵与工程改造文件级清单](#64-消融实验矩阵与工程改造文件级清单)
- [7. Isaac Sim VLN-PE 仿真验证方案讨论（仅作方案讨论，不执行仿真）](#7-isaac-sim-vln-pe-仿真验证方案讨论仅作方案讨论不执行仿真)
  - [7.1 环境约束与仓库现有 Isaac Sim VLN-PE 挂接点](#71-环境约束与仓库现有-isaac-sim-vln-pe-挂接点)
  - [7.2 面向 STEPP + 深度协同的五类合成危险场景设计](#72-面向-stepp--深度协同的五类合成危险场景设计)
  - [7.3 Sim-to-Real 迁移鸿沟与部署校准管控](#73-sim-to-real-迁移鸿沟与部署校准管控)

---

## 1. 总体架构概览、代码精确对齐与端到端统一张量流

### 1.1 Dual VLN Sys1 现行架构与代码锚点

`[Code-Verified]` 基于对 `/Users/shaocaoyang/github_repos/InternNav-RL` 的只读核查，当前 Dual VLN 主线训练与异步部署链路统一采用 `system1='nextdit_async'`（`scripts/train/qwenvl_train/train_dual_system.sh:35`），仓库内尚无任何 `STEPP` 实现，但在 `docs/walkrisk_rgb_v1_zh.md` 与 `scripts/dataset_converters/` 中已构建 `640×480` RealSense 对齐的四分类步行风险标注管线。下表梳理全部核心代码锚点：

| 系统层级 | 仓库精确文件路径 | 关键符号与行号 | 现行真实行为与约束摘要 |
|---|---|---|---|
| **双系统封装** | `internnav/model/basemodel/internvla_n1/internvla_n1.py` | `InternVLAN1ForCausalLM` (`forward:245-310`, `generate_traj:530-606`) | `nextdit_async` 训练与推理仅消费 `[pix_goal, cur]` 双帧 RGB（硬编码 `224×224`），`traj_depths` / `depths_dp` **完全被忽略**（仅 `navdp` 分支在 `310-326, 608-615` 消费深度）。 |
| **Sys1 构建器与胶水模块** | `internnav/model/basemodel/internvla_n1/internvla_n1_arch.py` | `build_depthanythingv2:28-40`, `MemoryEncoder:76-94`, `QFormer:97-118`, `InternVLAN1MetaModel:121-173` | 加载 `checkpoints/depth_anything_v2_metric_hypersim_vits.pth`，仅保留 `DAv2_model.pretrained` 作为 `self.rgb_model` 并**丢弃 `DPTHead`**。`MemoryEncoder` 硬编码 `max_len=512`（`memory_pos` 为 `[512, 384]`）。 |
| **Depth Anything V2 与 DINOv2** | `internnav/model/encoder/depth_anything/depth_anything_v2/{dpt.py,dinov2.py,dinov2_layers/patch_embed.py}` | `DPTHead:38-149`, `DepthAnythingV2:152-186`, `DinoVisionTransformer.interpolate_pos_encoding:180-211`, `get_intermediate_layers:298-322`, `PatchEmbed.forward:69-75` | `DINOv2('vits')`：`patch_size=14`, `embed_dim=384`, `depth=12`, `num_heads=6`, `mlp_ratio=4.0`, `init_values=1.0`, `num_register_tokens=0`。原生 `pos_embed` 为 `518×518`（`[1, 1370, 384]`），`PatchEmbed` 强制 `H % 14 == 0` 且 `W % 14 == 0`。`DPTHead` 读取 `[2, 5, 8, 11]` 层并输出 `max_depth=20.0` m 度量深度。 |
| **Flow-Matching 轨迹扩散** | `internnav/model/basemodel/internvla_n1/{nextdit_crossattn_traj.py,nextdit_traj.py}` | `NextDiTCrossAttn:48-95`, `LuminaNextDiT2DModel:250-368` | 12 层 `LuminaNextDiTBlock`，`hidden_size=384`, `cross_attention_dim=768`；`nextdit_crossattn_traj.py:91` 动态构造 `encoder_mask`（支持扩展 `z_latents` 序列长度）；`time_caption_embed` 输出 `temb` 维度为 `384`。 |
| **训练冻结过滤器** | `internnav/trainer/internvla_n1_trainer.py` | `set_model:78-123` | **`nextdit` 分支（`105-116` 行）将 `'rgb_model'` 列入可训练 `modules` 列表，导致默认训练会解冻微调 ViT**；与之对比，`navdp` 分支（`118-121` 行）跳过了 `rgb_model`。 |
| **训练集与后处理** | `internnav/dataset/internvla_n1_lerobot_dataset.py`, `internnav/model/utils/vln_utils.py` | `NavPixelGoalDataset:1110-1132`, `traj_to_actions:63-137` | 训练集 `traj_images` 硬编码缩放至 `(224, 224)`；`traj_to_actions` 将 `32` 条扩散采样轨迹 `/4.0` 积分并**无差别算术平均**（`131` 行）成 `[33, 2]` 车体坐标轨迹。 |
| **实机采集、服务端与 MPC** | `deploy/go2/realsense_publisher.py`, `scripts/realworld/{http_internvla_client.py,http_internvla_server.py,controllers.py}`, `internnav/agent/internvla_n1_agent_realworld.py` | `realsense_publisher:20-93`, `CAMERA_INTRINSIC:14-16`, `planning_thread:117-232`, `Mpc_controller:14-150`, `_step:189-270` | D455 默认以 `640×480@30fps` + `rs.align(color)` 发布；客户端 `DESIRED_TIME=0.3s`（3.33 Hz），`control_thread` 10 Hz 运行 CasADi MPC（`N=20, T=0.1s`），Bunker `velocity_bridge.py:20` 看门狗超时 `0.5s` 急停。服务端硬编码 `640×480` `CAMERA_INTRINSIC`，`async` 代理将 Sys1 输入压扁为 `224×224`。 |
| **WalkRisk-RGB v1 资产** | `docs/walkrisk_rgb_v1_zh.md`, `scripts/dataset_converters/{prepare_sam_risk.py,walkrisk_sensor_views.py,walkrisk_qwen.py,walkrisk_color_maps.py}` | `output_intrinsics:75-85`, `walkrisk_color_maps:18-56` | 120 帧（108 train / 12 test，4,323 区域），`640×480` 等比补黑对齐，4 类 `uint8` 掩码：`0:void, 1:low, 2:mid, 3:high`（明确规范 `0` 不得监督低风险）。 |
| **Isaac Sim 评测与指标** | `scripts/eval/configs/h1_internvla_n1_async_cfg.py`, `internnav/agent/internvla_n1_agent.py`, `internnav/env/utils/internutopia_extension/{metrics/vln_pe_metrics.py,controllers/vln_move_by_flash_with_collision_controller.py,tasks/utils.py}`, `internnav/evaluator/utils/result_logger.py`, `internnav/habitat_extensions/vln/habitat_vln_evaluator.py` | `VLNPEMetrics:10-118`, `ResultLogger:238-326`, `DoneChecker` (`tasks/utils.py:14-71`) | 现有 `result.json` 含 `SR, SPL, NE, OS, TL, FR, StR`，**缺失碰撞率 `CR`、净空与风险暴露指标**；`h1_internvla_n1_async_cfg.py:68` 默认 `flash_collision=False`；`VlnMoveByFlashCollisionController.get_obs()` 当前未回传碰撞计数。 |

*(注：`system1='navdp_async'` 存在于 `internnav/model/basemodel/internvla_n1/navdp.py` 与 `internnav/model/encoder/navdp_backbone.py`，为独立 RGB-D 备选架构，加载 `depth_anything_v2_vits.pth` 并含 `critic_head`；本文规范严格锚定 `DualVLN` 主线 `nextdit_async`。)*

---

### 1.2 Depth Anything ViT 严格冻结改造规范

`[Code-Verified]` 为严格满足“**冻结当前 Dual VLN Sys1 使用的 Depth Anything ViT，所有参数改动仅限于后接网络**”的硬性前提，后续工程实施时必须按如下四处精确规范修复现行代码：

| 目标文件与位置 | 现行行为 | 工程改造规范（Spec） |
|---|---|---|
| `internnav/trainer/internvla_n1_trainer.py:104-117` (`set_model`) | `modules = ['action_encoder', 'action_decoder', 'traj_dit', 'cond_projector', 'memory_encoder', 'rgb_resampler', 'rgb_model']` 使 `rgb_model` 在训练时被意外解冻 | 1. 从 `modules` 中**彻底移除 `'rgb_model'`**；<br>2. 新增可训练模块前缀 `'walk_risk_adapter'`（Stage 1/2）、`'risk_summary_proj'` 与 `'risk_film'`（Stage 2）；<br>3. 显式执行：`model.model.rgb_model.requires_grad_(False); model.model.rgb_model.eval()`；若加载 `depth_oracle_head`（`DPTHead`），同样冻结并置为 `.eval()`。 |
| `internnav/model/basemodel/internvla_n1/internvla_n1_arch.py:28-40` (`build_depthanythingv2`) | 加载 `depth_anything_v2_metric_hypersim_vits.pth` 后丢弃 `DAv2_model.depth_head` | 新增布尔开关 `keep_depth_head: bool = False`（蒸馏训练与 Tier-1 深度评估开启，纯线上推理关闭以节省约 `2.7M` 参数）：返回 `rgb_model` 及可选冻结的 `depth_oracle_head = DAv2_model.depth_head`。 |
| `internnav/model/basemodel/internvla_n1/internvla_n1_arch.py:121-173` (`InternVLAN1MetaModel`) | 仅构建 `rgb_model`, `memory_encoder`, `rgb_resampler` | 在 `'async' in system1` 分支构建 `self.walk_risk_adapter = WalkRiskAdapterMLP(...)`（及可选 Path A2/A3 模块）；重写 `train(self, mode=True)`，在 `super().train(mode)` 后强制 `self.rgb_model.eval()` 与 `self.depth_oracle_head.eval()`，防止 HF `Trainer` 切换 Dropout/BN 状态。 |
| `internnav/model/basemodel/internvla_n1/internvla_n1.py:265-275, 540-554` (`forward` & `generate_traj`) | `forward()` 未对 `rgb_model` 包裹 `torch.no_grad()` | 训练 `forward()` 调用 `rgb_model.get_intermediate_layers(...)` 必须包裹在 `with torch.no_grad():` 中，避免保存 12 层 ViT 前向激活图（在 DeepSpeed ZeRO-2 下大幅节省显存）；当计算 $\mathcal{L}_{\text{depth}}$ 时一次前向提取 `n=[2, 5, 8, 11]`（`return_class_token=True`），否则提取 `n=1`。 |

---

### 1.3 端到端统一流水线与张量维度契约

为无缝贯通 **R1（Post-ViT Risk MLP 与双通路接口）**、**R2（深度保留与深度强化 Risk）** 与 **R3（RealSense D455 分辨率适配）**，全链路统一架构如下。系统在冻结的 `DepthAnythingV2('vits').pretrained` 前端支持两条严格几何对齐的分辨率分支——**分支 A1（`700×700` 等比 Letterbox + 非对称双帧 + 掩码池化，兼容 `MemoryEncoder(max_len=512)`）** 与 **分支 B（D455 原生纵横比整除-14，如 `448×336` 或 `644×476`）**，两分支共享同一套 `WalkRiskAdapterMLP` 与下游 Path A / Path B 接口：

```text
[RealSense D455 (640×480 / 848×480, rs.align(color)) 或 仿真相机]
   │  RGB + Aligned Depth (可选传感器补强，Min-Z < 0.52m 盲区置 valid=0) + 原始内参 K
   ├──► pix_goal (S2 锚点帧): 固定 Resize (224×224) ──► Frozen rgb_model ──► f_goal [B', 256, 384]
   │                                                      (推理期按 PLAN_STEP_GAP=4 缓存复用)
   └──► cur_image (当前帧):
          ├─ [分支 A1: 700×700 Isotropic Letterbox] ─► (700×700) + M_valid [50×50] + K' = S_edge·K
          └─ [分支 B: 原生纵横比整除-14 (如 448×336)] ─► (W_s×H_s) + M_valid(全1) + K' = S_edge·K
                │
                ▼  Frozen DepthAnythingV2('vits').pretrained (interpolate_pos_encoding)
                   训练期附加提取 [2,5,8,11] 层喂入冻结 DPTHead Oracle 算 L_depth / L_ortho
          f_11: [B', N_cur, 384]   (分支 A1: N_cur=2500 [50×50]; 分支 B 448×336: N_cur=768 [32×24])
                │
                ▼  WalkRiskAdapterMLP (仅 Post-ViT MLP + 固定 3×3 Sobel/Laplacian 有限差分)
          ├─► z_out:          [B', N_cur, 384]  (深度保留 + 零初始化残差注入: f_11 + alpha_res * delta_z)
          ├─► risk_cont_logit:[B', N_cur, 1]    (原始连续风险 logit，供 fp32 BCEWithLogitsLoss)
          ├─► risk_cont:      [B', N_cur, 1]    (连续步行风险 r_p = sigmoid(risk_cont_logit) ∈ [0, 1])
          ├─► risk_probs:     [B', N_cur, 4]    (4槽位分布: [void占位, 活跃3类softmax(logits[...,1:4])])
          ├─► depth_proxy:    [B', N_cur, 1]    (patch 级度量深度代理 d_hat，用于传感器盲区补全)
          └─► g_depth:        [B', N_cur, 64]   (局部深度梯度/曲率几何特征)
                │
                ├─────────────────────────[Path A: 注入 Sys1 扩散条件]──────────────────────────┐
                │  (1) 接口 A1: Masked Valid-ROI Pool(z_out, M_valid) ─► [B', 256, 384]         │
                │      cat([f_goal, z_cur_pool], dim=1) ─► [B', 512, 384] ─► MemoryEncoder       │
                │      ─► 残差拼接 [B', 512, 768] ─► QFormer ─► memory_tokens [B', 32, 768]      │
                │  (2) 接口 A2: 有效内容区 2×2 Avg+Max 象限池化 ─► RiskSummaryProjector [B',4,768]│
                │      latents = cat([memory_tokens, s2_traj_latents, risk_sum]) ─► [B', 40, 768]│
                │  (3) 接口 A3: risk_delta 下半视野有效ROI Avg+Max [B',768] ─► Zero-FiLM        │
                │      ─► NextDiTCrossAttn(..., delta_t_risk) ─► temb += delta_t_risk [B', 384]  │
                │      (CFG 推理时无条件半批严格置零并 repeat_interleave(32))                     │
                │                                                                               ▼
                │                                              NextDiTCrossAttn (10 Euler 步) ─► [32, 32, 3]
                │                                                                               │
                └─────────────────────────[Path B: 安全滤波与控制闭环]───────────────────────────┘
                   使用与预处理完全一致的变换内参 K' + 标定外参 c_T_b + M_valid + D_eff(D455/d_hat):
                   在 traj_to_actions() 内对集成后 [32, 33, 2] 候选轨迹 (含局部法向 ±W/2 包络) 反投影
                   ─► 剔除高危碰撞轨迹 + 安全加权聚合 / 不足截断则末点补齐至 33 点 ─► Mpc_controller (10 Hz)
```

> **核心闭环契约（M1 与 M2 统一校验）**：无论系统运行于分支 A1（`700×700` Letterbox）还是分支 B（如 `448×336` 无补边缩放），Path B 轨迹反投影**严禁使用原始 `http_internvla_server.py:14-16` 的 `CAMERA_INTRINSIC`**，必须使用经过 $K' = S_{\text{edge}} K$ 变换后的分辨率匹配内参 $K'$，并在分支 A1 下同步校验像素落入 `valid_patch_mask == 1` 区域，防止 Letterbox 黑边产生错误投影代价。

---

## 2. Post-ViT MLP 模块结构与双通路下游 Risk 接口（R1）

### 2.1 Post-ViT 约束定位：单隐层最小 MLP 与 STEPP 7 层对称瓶颈的关系

围绕需求 R1 与 R2 中“在冻结 Depth Anything ViT 后新建一层 MLP，通过蒸馏迁移基于同尺寸 DINO ViT 训练的 STEPP MLP 能力（STEPP 自身也是使用 MLP 来解读 risk 信息）”的设计要求，需在架构层面明确**最小单隐层 MLP 基线**与**STEPP 镜像结构 `WalkRiskAdapterMLP`** 的演进关系：

1. **为什么工程主方案采用 STEPP 镜像对称瓶颈，而非仅用单隐层 `384 -> H -> 384/risk`**：
   - **拓扑同源性**：STEPP 原文（*Watch Your STEPP*, `arXiv:2501.17594`, `RPL-CS-UCL/STEPP-Code`）并不是单层线性投影，而是采用 **7 隐层对称瓶颈自编码器 MLP**（`384 -> 256 -> 128 -> 64 -> 32 -> 64 -> 128 -> 256 -> 384`），通过低维 32-d 瓶颈强迫网络仅对“安全可行走表面”的低秩分布流形完成无损重构，从而把非安全障碍自然分离为高重构误差 $e_p$。若学生在冻结 ViT 后仅放一个单隐层 MLP（如 `384 -> 512 -> 384+1`），则无法复现“流形压缩—重构残差”机理，只能做静态线性/浅层回归，在未见室内外异常物体上极易过拟合训练集表面纹理（在消融矩阵 §6.4 中将其作为对比基准组 **M-1Layer**）。
   - **Post-ViT 规则的严格遵守**：在 `WalkRiskAdapterMLP` 中，所有可学习变换（`DepthCueMLP`、`STEPPStudentAutoencoderMLP` 与 `WalkRiskPredictionHead`）**100% 由逐 patch 的 `nn.Linear + nn.LayerNorm + nn.GELU` 构成**。其中唯一涉及 2D 网格的 `DepthCueMLP` 仅使用 **3 个固定无参数有限差分核**（$3\times 3$ Sobel X、Sobel Y 与 Laplacian，`requires_grad=False`、`persistent=False`），不包含任何可学习空间卷积核或注意力层，完全保持“冻结 ViT 之后单处后接纯 MLP 适配模块”的架构纯洁性。

### 2.2 `WalkRiskAdapterMLP` 精确 PyTorch `nn.Module` 规格与接口契约

以下代码规格完整定义了挂载于 `self.get_model().rgb_model` 之后的 `WalkRiskAdapterMLP` 及其数据结构，内置 `valid_patch_mask` 支持以同时兼容分支 A1（含 Letterbox 黑边）与分支 B（全图有效）：

```python
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class WalkRiskOutput:
    z_out: torch.Tensor            # [B_img, N, 384]  保留深度+零初始化注入risk的下游patch向量
    risk_cont_logit: torch.Tensor  # [B_img, N, 1]    连续风险原始logit（供fp32 BCEWithLogitsLoss）
    risk_cont: torch.Tensor        # [B_img, N, 1]    连续步行风险 r_p = sigmoid(risk_cont_logit) ∈ [0, 1]
    risk_logits: torch.Tensor      # [B_img, N, 4]    4槽位风险logits (0:void占位, 1:low, 2:mid, 3:high)
    risk_probs: torch.Tensor       # [B_img, N, 4]    活跃3类softmax分布 [0/1_void, p_low, p_mid, p_high]
    risk_delta: torch.Tensor       # [B_img, N, 384]  纯风险表征增量 Δz_risk
    bottleneck: torch.Tensor       # [B_img, N, 32]   STEPP对齐瓶颈潜向量 b_p
    recon_feat: torch.Tensor       # [B_img, N, 384]  重构规范化ViT特征 f_hat
    recon_error: torch.Tensor      # [B_img, N, 1]    逐patch MSE重构误差 e_p
    depth_proxy: torch.Tensor      # [B_img, N, 1]    patch级度量深度代理 d_hat (meters)
    depth_cue: torch.Tensor        # [B_img, N, 64]   局部深度与坡度/跳变几何特征 g_depth


class DepthCueMLP(nn.Module):
    """
    从冻结 DepthAnythingV2('vits') patch token 提取局部度量深度代理与无参数二维几何差分特征。
    仅使用逐 patch MLP 变换 + 固定 Sobel/Laplacian 有限差分核（0 个可学习空间卷积参数）。
    """

    def __init__(self, embed_dim: int = 384, cue_dim: int = 64, max_depth: float = 20.0):
        super().__init__()
        self.max_depth = max_depth
        self.norm = nn.LayerNorm(embed_dim)
        self.depth_head = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        # 5个几何标量: [log(d_eff), 1/(d_eff+0.1), gx, gy, laplacian]
        self.geom_proj = nn.Sequential(
            nn.Linear(5, cue_dim),
            nn.LayerNorm(cue_dim),
            nn.GELU(),
        )
        # 固定无参数空间差分核 (3x3 Sobel X/Y 与 Laplacian)
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
        sobel_y = sobel_x.t().contiguous()
        lap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
        kernels = torch.stack([sobel_x, sobel_y, lap], dim=0).unsqueeze(1)  # [3, 1, 3, 3]
        self.register_buffer("geom_kernels", kernels, persistent=False)

    def forward(
        self,
        f_vit: torch.Tensor,
        grid_hw: tuple[int, int],
        valid_patch_mask: torch.Tensor | None = None,
        sensor_depth_patch: torch.Tensor | None = None,
        sensor_valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B_img, N, _ = f_vit.shape
        H_p, W_p = grid_hw
        assert H_p * W_p == N, f"Grid mismatch: {H_p}x{W_p} != {N}"

        # 预测连续度量深度代理: 平滑映射到 [0.1, max_depth] m
        raw_d = self.depth_head(self.norm(f_vit))  # [B_img, N, 1]
        d_proxy = 0.1 + (self.max_depth - 0.1) * torch.sigmoid(raw_d)

        # 可选实机 D455 有效深度补强（Min-Z < 0.52m / 反光空洞处 sensor_valid_mask=0，自动回退 d_proxy）
        # 使用 torch.where + nan_to_num + clamp，避免 0.0 * NaN 传播与 log(0) 崩溃
        if sensor_depth_patch is not None and sensor_valid_mask is not None:
            safe_sensor_d = torch.nan_to_num(
                sensor_depth_patch, nan=1.0, posinf=self.max_depth, neginf=0.1
            ).clamp(0.1, self.max_depth)
            d_eff = torch.where(sensor_valid_mask > 0.5, safe_sensor_d, d_proxy)
        else:
            d_eff = d_proxy
        d_eff = d_eff.clamp(0.1, self.max_depth)

        d_map = d_eff.transpose(1, 2).reshape(B_img, 1, H_p, W_p)  # [B_img, 1, H_p, W_p]
        # 若存在 Letterbox 无效补边掩码，先 replicate 补边再无填充 3×3 池化，防止默认 zero-padding 腐蚀外围有效边界列/行
        if valid_patch_mask is not None:
            m_2d = valid_patch_mask.reshape(B_img, 1, H_p, W_p).to(d_map.dtype)
            m_pad = F.pad(m_2d, (1, 1, 1, 1), mode="replicate")
            m_grad = F.avg_pool2d(m_pad, kernel_size=3, stride=1, padding=0)
            m_grad = (m_grad > 0.99).to(d_map.dtype)
        else:
            m_grad = None

        d_pad = F.pad(d_map, (1, 1, 1, 1), mode="replicate")
        grads = F.conv2d(d_pad.float(), self.geom_kernels.float()).to(f_vit.dtype)  # [B_img, 3, H_p, W_p]
        if m_grad is not None:
            grads = grads * m_grad
        grads = grads.flatten(2).transpose(1, 2)  # [B_img, N, 3]: (gx, gy, lap)

        inv_d = 1.0 / (d_eff + 0.1)
        log_d = torch.log(d_eff)
        geom_vec = torch.cat([log_d, inv_d, grads], dim=-1)  # [B_img, N, 5]
        g_depth = self.geom_proj(geom_vec)  # [B_img, N, 64]
        return d_proxy, g_depth


class STEPPStudentAutoencoderMLP(nn.Module):
    """
    镜像 STEPP (arXiv:2501.17594) 7隐层对称瓶颈自编码器 [256, 128, 64, 32, 64, 128, 256],
    并通过零初始化 Depth-FiLM 将深度几何线索注入安全流形编码器前端。
    """

    def __init__(self, embed_dim: int = 384, cue_dim: int = 64, bottleneck_dim: int = 32):
        super().__init__()
        # 无仿射参数 LayerNorm：固定重构目标 x_norm 尺度，防止 L_ae-safe 下 in_norm.weight -> 0 导致平凡坍缩
        self.in_norm = nn.LayerNorm(embed_dim, elementwise_affine=False)
        # Depth-FiLM 调制 (零初始化保证训练起点为恒等变换: gamma=0, beta=0)
        self.depth_film = nn.Linear(cue_dim, embed_dim * 2)
        nn.init.zeros_(self.depth_film.weight)
        nn.init.zeros_(self.depth_film.bias)

        self.encoder = nn.Sequential(
            nn.Linear(embed_dim, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(),
            nn.Linear(128, 64), nn.LayerNorm(64), nn.GELU(),
            nn.Linear(64, bottleneck_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_dim, 64), nn.LayerNorm(64), nn.GELU(),
            nn.Linear(64, 128), nn.LayerNorm(128), nn.GELU(),
            nn.Linear(128, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, embed_dim),
        )

    def forward(
        self, f_vit: torch.Tensor, g_depth: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_norm = self.in_norm(f_vit)  # [B_img, N, 384]
        gamma, beta = self.depth_film(g_depth).chunk(2, dim=-1)  # 各 [B_img, N, 384]
        x_mod = x_norm * (1.0 + gamma) + beta
        b_p = self.encoder(x_mod)  # [B_img, N, 32]
        f_hat = self.decoder(b_p)  # [B_img, N, 384]
        e_p = (x_norm - f_hat).pow(2).mean(dim=-1, keepdim=True)  # [B_img, N, 1]
        return b_p, f_hat, e_p


class WalkRiskAdapterMLP(nn.Module):
    """
    挂载于冻结 DepthAnythingV2('vits').pretrained 之后的完整 Post-ViT MLP 模块。
    """

    def __init__(
        self,
        embed_dim: int = 384,
        cue_dim: int = 64,
        bottleneck_dim: int = 32,
        num_risk_classes: int = 4,  # 0:void, 1:low, 2:mid, 3:high
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.depth_cue = DepthCueMLP(embed_dim=embed_dim, cue_dim=cue_dim)
        self.stepp_ae = STEPPStudentAutoencoderMLP(
            embed_dim=embed_dim, cue_dim=cue_dim, bottleneck_dim=bottleneck_dim
        )

        # Risk 融合推理头: 输入 [b_p(32), log(1+e_p)(1), g_depth(64)] -> 97
        head_in = bottleneck_dim + 1 + cue_dim
        self.risk_fusion = nn.Sequential(
            nn.Linear(head_in, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.risk_cont_head = nn.Linear(64, 1)
        self.risk_cls_head = nn.Linear(64, num_risk_classes)
        self.risk_to_token = nn.Sequential(
            nn.Linear(64, embed_dim),
            nn.LayerNorm(embed_dim),
        )
        # 零初始化残差尺度因子，保证 Step 0 对原有 Sys1 表征零扰动
        self.alpha_res = nn.Parameter(torch.zeros(embed_dim))

    def forward(
        self,
        f_vit: torch.Tensor,
        grid_hw: tuple[int, int],
        valid_patch_mask: torch.Tensor | None = None,
        sensor_depth_patch: torch.Tensor | None = None,
        sensor_valid_mask: torch.Tensor | None = None,
    ) -> WalkRiskOutput:
        d_proxy, g_depth = self.depth_cue(
            f_vit,
            grid_hw,
            valid_patch_mask=valid_patch_mask,
            sensor_depth_patch=sensor_depth_patch,
            sensor_valid_mask=sensor_valid_mask,
        )
        b_p, f_hat, e_p = self.stepp_ae(f_vit, g_depth)

        risk_in = torch.cat([b_p, torch.log1p(e_p), g_depth], dim=-1)  # [B_img, N, 97]
        h_risk = self.risk_fusion(risk_in)  # [B_img, N, 64]

        risk_cont_logit = self.risk_cont_head(h_risk)             # [B_img, N, 1]
        risk_cont = torch.sigmoid(risk_cont_logit)                # [B_img, N, 1]
        risk_logits = self.risk_cls_head(h_risk)                  # [B_img, N, 4]
        # 仅在活跃 3 类 {1:low, 2:mid, 3:high} 上执行 fp32 softmax，保证 sum_{c=1}^3 p_{p,c} == 1
        active_probs = F.softmax(risk_logits[..., 1:4].float(), dim=-1)
        risk_probs = torch.cat(
            [torch.zeros_like(active_probs[..., :1]), active_probs], dim=-1
        ).to(f_vit.dtype)                                         # [B_img, N, 4]
        risk_delta = self.risk_to_token(h_risk)                   # [B_img, N, 384]

        # 若为 Branch A1 Letterbox 帧，统一屏蔽黑边补丁全部输出与残差注入（保持 ViT 原特征与 void=1 语义）
        if valid_patch_mask is not None:
            m = valid_patch_mask.reshape(f_vit.shape[0], f_vit.shape[1], 1).to(f_vit.dtype)
            risk_cont_logit = risk_cont_logit * m
            risk_cont = risk_cont * m
            risk_logits = risk_logits * m
            risk_probs = torch.cat([1.0 - m, risk_probs[..., 1:4] * m], dim=-1)
            risk_delta = risk_delta * m

        z_out = f_vit + self.alpha_res.view(1, 1, -1) * risk_delta  # [B_img, N, 384]

        return WalkRiskOutput(
            z_out=z_out,
            risk_cont_logit=risk_cont_logit,
            risk_cont=risk_cont,
            risk_logits=risk_logits,
            risk_probs=risk_probs,
            risk_delta=risk_delta,
            bottleneck=b_p,
            recon_feat=f_hat,
            recon_error=e_p,
            depth_proxy=d_proxy,
            depth_cue=g_depth,
        )


class RiskSummaryProjector(nn.Module):
    """
    Path A2: 将有效内容区 2×2 象限的 [risk_delta(384), g_depth(64), risk_cont(1), risk_probs(4)] (453d)
    经 Avg+Max 池化得到的 [B', 4, 906] 映射为 4 个摘要 Token；quad_pos 与末层均零初始化，保证 Step 0 严格为 0。
    """

    def __init__(self, in_dim: int = 453, out_dim: int = 768):
        super().__init__()
        self.fc1 = nn.Linear(in_dim * 2, out_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(out_dim, out_dim)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        self.quad_pos = nn.Parameter(torch.zeros(4, out_dim))

    def forward(self, q_feat_906: torch.Tensor) -> torch.Tensor:
        # q_feat_906: [B', 4, 906] (仅在有效内容 ROI 内掩码池化)
        return self.fc2(self.act(self.fc1(q_feat_906))) + self.quad_pos.unsqueeze(0)


class RiskZeroFiLM(nn.Module):
    """
    Path A3: 严格抽取 risk_delta [B', 384, H_p, W_p] 在有效内容下半视野近场 ROI 的 Avg+Max 池化 [B', 768]，
    经零初始化 Linear(768, 384) 生成 temb 调制残差 delta_t_risk。
    """

    def __init__(self, embed_dim: int = 384):
        super().__init__()
        self.proj = nn.Linear(embed_dim * 2, embed_dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(
        self,
        risk_delta_map: torch.Tensor,
        valid_patch_mask: torch.Tensor | None,
        valid_roi: tuple[int, int, int, int],
    ) -> torch.Tensor:
        y0, y1, x0, x1 = valid_roi
        y_mid = (y0 + y1) // 2
        roi = risk_delta_map[:, :, y_mid:y1, x0:x1]  # [B', 384, H_near, W_roi]
        if valid_patch_mask is not None:
            m = valid_patch_mask[:, :, y_mid:y1, x0:x1].to(roi.dtype)
            v_avg = (roi * m).sum(dim=(-2, -1)) / m.sum(dim=(-2, -1)).clamp_min(1.0)
            v_max = roi.masked_fill(m < 0.5, float("-inf")).amax(dim=(-2, -1))
            v_max = torch.where(m.sum(dim=(-2, -1)) > 0, v_max, torch.zeros_like(v_avg))
        else:
            v_avg = roi.mean(dim=(-2, -1))
            v_max = roi.amax(dim=(-2, -1))
        v_risk = torch.cat([v_avg, v_max], dim=-1)  # [B', 768]
        return self.proj(v_risk)                    # [B', 384]
```

---

### 2.3 精确参数量统计与 `MACs / FLOPs` 算力预算

`[Analytical]` 按线性层每权重乘法累加记为 `1 MAC = 2 FLOPs` 的标准口径精确统计如下：

| 子模块 | 内部层结构（含权重、偏置与 `LayerNorm` 仿射参数） | 精确参数量 | 单帧 `224×224` (`N=256`) 算力 | 单帧 `700×700` (`N=2500`) 算力 |
|---|---|---:|---:|---:|
| `DepthCueMLP` | `LN(384)` (`768`) + `384→128` (`49,280`) + `128→1` (`129`) + `5→64` (`384`) + `LN(64)` (`128`) | **50,689** | `0.013 GMACs` (`0.025 GFLOPs`) | `0.124 GMACs` (`0.248 GFLOPs`) |
| `STEPPStudentAutoencoderMLP` | `LN(384, affine=False)` (`0`) + `depth_film(64→768)` (`49,920`) + `encoder` (`142,688`) + `decoder` (`143,040`) | **335,648** | `0.085 GMACs` (`0.170 GFLOPs`) | `0.829 GMACs` (`1.659 GFLOPs`) |
| `WalkRiskAdapterMLP` 输出头 | `risk_fusion(97→64+LN)` (`6,400`) + `risk_cont(64→1)` (`65`) + `risk_cls(64→4)` (`260`) + `risk_to_token(64→384+LN)` (`25,728`) + `alpha_res(384)` (`384`) | **32,837** | `0.008 GMACs` (`0.016 GFLOPs`) | `0.078 GMACs` (`0.156 GFLOPs`) |
| **核心 `WalkRiskAdapterMLP` 合计** | — | **419,174 (~0.42M)** | **~0.11 GMACs (~0.21 GFLOPs)** | **~1.03 GMACs (~2.06 GFLOPs)** |
| **Path A2/A3 下游注入附件（Stage 2）** | `RiskSummaryProjector`: `906→768` (`696,576`) + `768→768` (`590,592`) + `quad_pos(4×768)` (`3,072`) = `1,290,240`；`RiskZeroFiLM`: `768→384` (`295,296`) | **1,585,536 (~1.59M)** | `< 0.01 GMACs` (`< 0.02 GFLOPs`) | `< 0.01 GMACs` (`< 0.02 GFLOPs`) |
| **总新增可训练参数量** | 对比冻结 `rgb_model` (`~22.1M`) 与 Sys1 DiT 群组 (`~68M`) | **2,004,710 (~2.00M)** | 占比 Sys1 `< 3%` | 相比 ViT (`111.32 GMACs`) 仅占 **`0.93%`** |

*(注：`DepthCueMLP` 中 `3×3` 无参数有限差分仅占 `~27×N` 次浮点运算，量级为 `10^-5 GFLOPs`，可忽略不计。)*

---

### 2.4 Risk 向量的下游计算双通路接口（Path A & Path B）

#### Path A：向 Dual VLN Sys1 流匹配扩散模型注入 Risk 条件（`nextdit_async`）

面向 `internvla_n1.py:265-278, 544-555` 与 `nextdit_traj.py:322-324`，定义三级递进耦合接口（**A1 为必需核心默认路径，A2/A3 为 Stage 2 联合微调增强接口**）：

1. **接口 A1 — Patch Token 级零初始化残差替换与有效 ROI 掩码池化（`MemoryEncoder` 输入侧）**：
   - 将当前帧（`cur`）经过 `WalkRiskAdapterMLP` 得到的 $\mathbf{z}^{\text{out}}_{\text{cur}} \in \mathbb{R}^{B'\times H_p \times W_p \times 384}$ 与锚点目标帧（`pix_goal`）冻结 ViT 特征 $\mathbf{f}_{\text{goal}} \in \mathbb{R}^{B'\times 256 \times 384}$ 对齐：
     - **基线 `224×224`（`16×16`）**：直接替换 `cur` 侧 256 token。**严格限定：在 `InternVLA-N1-DualVLN` 检查点上，由于 `alpha_res = 0` 使 $\mathbf{z}^{\text{out}} = \mathbf{f}^{(11)}$，Step-0 零扰动完全兼容仅在 `cur` 为基线 `224×224` 时严格成立**；
     - **分支 A1（`700×700` Letterbox, `50×50`）与分支 B（如 `448×336`, `32×24`）**：**严禁直接对包含黑边的整幅 `50×50` 画布做 `AdaptiveAvgPool2d((16, 16))`**（否则第 `0,1,14,15` 行将变成全零向量并把有效场景纵向压缩至第 `2..13` 行，严重破坏与 `f_goal` 的 `ceiling-to-floor` 空间行对齐）。必须先按有效内容框 `[y_roi_0:y_roi_1, x_roi_0:x_roi_1]`（对 `640×480`→`700×700` Letterbox 为 `y_p ∈ [6:44), x_p ∈ [0:50)`；或对像素有效边界 `[p_y/700, (p_y+h_fit)/700] × [p_x/700, (p_x+w_fit)/700]` 使用有效像素坐标 `grid_sample`）裁剪出有效内容 ROI，再在 ROI 内对 $\mathbf{z}^{\text{out}}_{\text{cur}} \odot M_{\text{valid}}$ 执行**掩码归一化池化**至 `(16, 16)`：
       $$\mathbf{z}^{\text{pool}}_{\text{cur}} = \frac{\text{AdaptiveAvgPool}_{(16,16)}\big((\mathbf{z}^{\text{out}}_{\text{cur}} \odot M_{\text{valid}})_{\text{ROI}}\big)}{\max\big(\text{AdaptiveAvgPool}_{(16,16)}((M_{\text{valid}})_{\text{ROI}}),\, 10^{-4}\big)} \in \mathbb{R}^{B' \times 256 \times 384}$$
       对无补边分支 B（`M_valid` 全 1），ROI 即整幅 `(32, 24)` 网格，池化后与 `f_goal` 上下行完全对齐。
     - 与 $\mathbf{f}_{\text{goal}}$ 拼接为 `[B', 512, 384]`，**完全不修改 `MemoryEncoder(max_len=512)` 与 `QFormer` 拓扑**；需要强调的是，分支 A1（`700×700`）与分支 B（`448×336`）虽在 Step 0 保持 $\mathbf{z}^{\text{out}}_{\text{cur}} = \mathbf{f}^{(11)}(\text{cur}_{\text{highres}})$，但因输入分辨率与无畸变重采样改变了特征分布，**须经 Stage 2 联合微调使 `MemoryEncoder`/`QFormer` 适配池化后的高分辨率网格**。
2. **接口 A2 — 象限空间 Risk 摘要 Token 追加（`NextDiTCrossAttn` Cross-Attn 侧）**：
   - 为避免 `QFormer`（32 queries）稀释近场危险方位，抽取当前帧融合张量 `[risk_delta(384), g_depth(64), risk_cont(1), risk_probs(4)]` 共 **`453`** 维重排为 `[B', 453, H_p, W_p]`，**严格在有效内容 ROI `[y_roi_0:y_roi_1, x_roi_0:x_roi_1]` 内结合 `M_valid` 执行掩码 `2×2` 平均池化与最大池化**（消除 Letterbox 黑边与 `risk_probs[..., 0]=1` 污染），拼接得到 4 个象限（左上 / 右上 / 左下近场 / 右下近场）的 **`906`** 维向量；经 `RiskSummaryProjector`（末层 `Linear(768, 768)` 与 `quad_pos = nn.Parameter(torch.zeros(4, 768))` 均零初始化，或将 `quad_pos` 置于零初始化末层之前）输出 $\mathbf{Z}^{\text{risk}}_{\text{sum}} \in \mathbb{R}^{B'\times 4 \times 768}$，**确保 Step 0 严格满足 $\mathbf{Z}^{\text{risk}}_{\text{sum}} \equiv \mathbf{0}$**（避免 `LuminaNextDiT2DModel.time_caption_embed` 对 `L=40` 求均值时扰动 `temb`）。
   - 替换 `internvla_n1.py:278, 554` 拼接逻辑：
     `latents = torch.cat([memory_tokens, traj_hidden_states, risk_summary_tokens], dim=1)  # [B', 40, 768]`
   - `[Code-Verified]` 由 `nextdit_crossattn_traj.py:91` 核实：`encoder_mask` 动态跟随 `z_latents.shape[1]` 构造，因此 `L=40` 无需修改交叉注意力维度即可直接参与注意力交互。
3. **接口 A3 — `Zero-FiLM` 轨迹时间步调制（实现 `README.md:5, 17-19` TODO）**：
   - **明确输入源与 ROI**：由 §2.2 `RiskZeroFiLM` 从 **`risk_delta`**（`[B', 384, H_p, W_p]`，而非 453 维拼接张量）中切片**有效内容区下半视野近场 ROI**（`[y_mid:y_roi_1, x_roi_0:x_roi_1]`，避开 Letterbox 底部黑边行），执行掩码 `AvgPool + MaxPool` 拼接得到 $\bar{\mathbf{v}}^{\text{risk}} \in \mathbb{R}^{B'\times 768}$，经零初始化 `Linear(768, 384)` 预测全局调节残差 $\Delta \mathbf{t}_{\text{risk}} \in \mathbb{R}^{B'\times 384}$。
   - **DiT 接口签名扩展**：扩展 `NextDiTCrossAttn.forward(self, x, timestep, z_latents, delta_t_risk=None, **kwargs)`（`nextdit_crossattn_traj.py:86-95`）透传参数至 `LuminaNextDiT2DModel.forward(..., delta_t_risk=None, ...)`（`nextdit_traj.py:299-324`），并在第 323 行 `temb = self.time_caption_embed(...)` 之后执行：`if delta_t_risk is not None: temb = temb + delta_t_risk`。
   - **`[Code-Verified]` CFG 推理批量对齐约束**：在 `internvla_n1.py:557-573` 的 Classifier-Free Guidance 推理中，`hidden_states_input` 先拼接无条件全零半批再按 `num_sample_trajs=32` 沿 batch 维度重复；因此须同步构造：
     `delta_t_risk_input = torch.cat([torch.zeros_like(delta_t_risk), delta_t_risk], dim=0).repeat_interleave(32, dim=0)  # [2*B'*32, 384]`
     并传入 `self.get_model().traj_dit(..., delta_t_risk=delta_t_risk_input)`，确保无条件分支保持零调制、CFG `guidance_scale` 同步放大安全避障引导。

#### Path B：实机推理 Best-of-32 安全轨迹重排序与 `Mpc_controller` 保护接口

面向 `scripts/realworld/{http_internvla_server.py,http_internvla_client.py,controllers.py}` 与 `internnav/model/utils/vln_utils.py:129-131`，解决现有“对 32 条采样轨迹无差别取算术平均导致直穿正前方障碍”的结构性缺陷：

1. **张量形态对齐、标定外参 ${}^{c}T_{b}$ 与局部法向包络反投影**：
   - `[Code-Verified]` `generate_traj()`（`internvla_n1.py:606`）返回的是 **`[32, 32, 3]` 归一化位姿增量**，而非 `33` 点坐标；因此 Best-of-32 安全重排序**必须位于 `traj_to_actions()`（`vln_utils.py:129-131`）内部**——在执行 `dp_actions[:, :, :2] /= 4.0` 反归一化并经 `reconstruct_xy_from_delta()` 积分为机器人基座系（`+X_b` 前向、`+Y_b` 左向、`+Z_b` 朝上、`z_b=0` 地平面）下的 `all_trajectory` **`[32, 33, 2]`** 坐标后执行（替代第 131 行的无差别 `np.mean`）。
   - 将当前帧高分辨率网格（`50×50` 或 `32×24`）的混合危险度图 $R_{\text{eff}} = 0.5 r_p + 0.5 (p_{p,3} + 0.5 p_{p,2}) \in [0, 1]^{H_p \times W_p}$ 双线性插值至学生输入画幅 $(W_s, H_s)$（分支 A1 为 `700×700`，分支 B 为 `448×336`；并在分支 A1 下同步保留 `valid_pixel_mask`）。
   - **显式相机-底盘标定外参 ${}^{c}T_{b} \in SE(3)$**：由于现有 `scripts/realworld/` 未定义 ${}^{c}T_{b}$，实机部署须通过 URDF / 手眼标定显式配置由基座系 `b` 到 OpenCV 相机系 `c`（`+X_c` 右、`+Y_c` 下、`+Z_c` 前光轴）的刚体变换 ${}^{c}T_{b} = \begin{bmatrix} {}^cR_b & {}^ct_b \\ \mathbf{0}^\top & 1 \end{bmatrix}$（名义水平安装基准为轴置换 $X_c=-Y_b,\ Y_c=-Z_b,\ Z_c=X_b$ 叠加相机俯仰角与安装平移 ${}^ct_b$）。
   - **沿局部轨迹法向量的底盘半宽包络**：在每个路标步 $t \in \{0, \dots, 32\}$，按局部航向切线 $\theta_{k,t} = \text{atan2}(y_{k,t}-y_{k,t-1}, x_{k,t}-x_{k,t-1})$（$t\ge 1$，$\theta_{k,0}=0$）构造单位左法向 $\mathbf{n}_{k,t} = (-\sin\theta_{k,t}, \cos\theta_{k,t})$，沿法向偏移 $\pm W_{\text{robot}}/2$（Bunker `0.6 m` / Go2 `0.4 m`）生成中心及左右边线 3 个车体包络点 $\mathbf{p}^{b,\text{env}}_{k,t} \in \{\mathbf{p}_{k,t},\, \mathbf{p}_{k,t} \pm \frac{W_{\text{robot}}}{2}\mathbf{n}_{k,t}\}$：
     $$\mathbf{p}^c_{k,t} = {}^{c}T_{b} [x^{\text{env}}_{k,t}, y^{\text{env}}_{k,t}, 0, 1]^\top, \quad u_{k,t} = f_x' \frac{X^c}{Z^c} + c_x', \quad v_{k,t} = f_y' \frac{Y^c}{Z^c} + c_y'$$
     使用 **§5.3 推导的分辨率匹配内参 $K'$**（严禁使用原始 `CAMERA_INTRINSIC`），并在每个步长 $t$ 取中心与左右包络点中的最大有效风险值。
   - **视场越界与双重有效性门控**：先严格过滤出界或近相机无效点——若 $Z^c \le Z_{\min}$（`0.25 m`）、$(u, v) \notin [0, W_s) \times [0, H_s)$ 或 `valid_pixel_mask(u, v) == 0`（如 Go2 低机位 $h_{\text{cam}}\approx 0.4\text{ m}$ 时近身 `< 0.5 m` 地面点会跌出图像下缘 $v > H_s$，以及 Letterbox 黑边区），直接跳过该采样点不计误报代价；对视场内有效点再校验非遮挡深度一致性 $|Z^c - D_{\text{eff}}(u,v)| < 0.35\text{ m}$（$D_{\text{eff}}$ 优先采用对齐 D455 深度，Min-Z/反光盲区回退至 `depth_proxy`）。
2. **风险积分重排序、`len==33` 安全截断补齐与 MPC 速度衰减**：
   - 对有效视场内步长计算近端贴现风险积分 $J_{\text{risk}}(\tau_k) = \sum_{t\in\mathcal{V}_k} 0.95^t R_{\text{eff}}(u_{k,t}, v_{k,t})$ 与峰值风险 $R_{\max}(\tau_k)$；过滤 $R_{\max}(\tau_k) > \tau_{\text{high}}$（默认 `0.75`）的碰撞样本，在安全子集内以中心最优模态做加权平均输出 `[33, 2]` 轨迹。
   - **安全截断与 `len >= 5` 兼容补齐（对齐 `http_internvla_client.py:175-178`）**：当某条最优轨迹在步长 $t_{\text{safe}}$ 后撞入高危区或 32 条候选在近场（$< 1.0\text{ m}$）全部触警（$R_{\max} > 0.85$）时，**严禁将 JSON `trajectory` 数组长度截短至 `< 5`**（否则 `http_internvla_client.py:175-178` 会直接丢弃整条轨迹并置 `last_plan_at = None`，在 `max_data_age > 0` 下立即触发 `control_data_is_fresh()` 急停）。正确做法是：**重复最后一个安全路标点 $(x_{t_{\text{safe}}}, y_{t_{\text{safe}}})$ 将响应轨迹补齐至固定长度 `33`（满足 `len >= 5`）**，并在 JSON 中附加向后兼容可选字段 `risk_speed_scale` $\in [0.0, 1.0]$，客户端据此平滑缩放 `Mpc_controller` 的 `desired_v`（`0.3 m/s`）与 `v_max`（`0.4 m/s`），以平滑减速追踪安全终点或原地静止，**维持 10 Hz `/cmd_vel_bridge` 心跳稳定且避免异常丢包**。

---

## 3. STEPP 蒸馏策略与非开源 8 万张数据集替代方案（R1）

### 3.1 为何不能直接拷贝 STEPP 预训练权重至 `DepthAnythingV2`

`[Code-Verified]` 尽管 `STEPP-Code` 所用的 `dinov2_vits14` 与 `InternNav-RL` 中的 `DepthAnythingV2('vits').pretrained` 具有**完全同构的骨干网络拓扑**（ViT-S/14，`embed_dim=384`，12 层，6 头，`num_register_tokens=0`），但绝不能直接将 `RPL-CS-UCL/STEPP-Code` 公开的 `all_data.pth` / `richmond_forest.pth` 权重直接拷贝加载到 `DepthAnythingV2` 之后，原因有三点：

1. **端到端深度微调导致的流形漂移**：Depth Anything V1/V2 虽以 DINOv2 初始化，但编码器联合 `DPTHead` 进行了全网微调（V1 仅施加余弦容差 $\alpha=0.85$ 的弱语义正则）；而本仓库使用的 `depth_anything_v2_metric_hypersim_vits.pth` 进一步在合成室内 Hypersim 数据集上对编码器执行了度量深度精细微调。由此产生的空间 $\mathcal{M}_{\text{DAv2}}$ 相对原始 $\mathcal{M}_{\text{DINOv2}}$ 存在系统的通道旋转、尺度重标定与几何分量增益。
2. **自编码器异常检测器的协方差脆弱性**：STEPP 权重拟合的是 $\mathcal{M}_{\text{DINOv2}}$ 下“安全通行地面”的紧致子流形。若将发生流形偏移的 `DepthAnythingV2` token 直接输入 `all_data.pth`，平坦安全的瓷砖或柏油路面也会落到重构流形外部，导致大面积误报（False Positive 失控）与 `cutoff` 崩溃。
3. **蒸馏至 Post-ViT MLP 的结构必然性**：冻结 `DepthAnythingV2` 守住度量深度主干，通过教师—学生蒸馏训练新建 `WalkRiskAdapterMLP`，让后接 MLP 显式学习从 $\mathcal{M}_{\text{DAv2}}$ 到 STEPP 风险流形与分级空间的精准映射。

---

### 3.2 离线冻结 Teacher 伪标签与跨分辨率空间对齐机制

1. **离线冻结 Teacher 管线**：
   - 使用官方 Meta `dinov2_vits14`（严格冻结）串联 `RPL-CS-UCL/STEPP-Code` 公开权重 **`all_data.pth`**（`big_nn`，跨真实森林与 Unreal 合成场景主力教师）及 **`richmond_forest.pth`**（`bin_nn`，户外林地土路参考校准）。
   - 所有训练图像在离线伪标签生成阶段统一按 **Isotropic Letterbox** 映射至 STEPP 原生最优工作点 **`700×700`**（`50×50 = 2500` patch），提取并缓存三项教师信号（屏蔽 Letterbox 补边区）：
     1. 原始 MSE 重构误差图 $E^{\text{T}} \in \mathbb{R}_{\ge 0}^{50\times 50}$；
     2. 分域校准后的连续风险图 $R^{\text{T}} \in [0, 1]^{50\times 50}$；
     3. 教师瓶颈隐向量 $\mathbf{B}^{\text{T}} \in \mathbb{R}^{50\times 50 \times 32}$（`float16` 存储）。
2. **跨分辨率空间对齐算子（统一兼容分支 A1 与分支 B）**：
   - **当学生运行在分支 A1（`700×700`）时**：学生与教师共享同一 `50×50` 网格与同一套 Letterbox 掩码 $M_{\text{valid}}$，直接逐 patch 对齐无插值损失。
   - **当学生运行在分支 B（如 `448×336` 对应 `32×24`，无补边）或 `224×224` 时**：**严禁对包含黑边的完整 `50×50` 教师图做全局双线性缩放**（该错误操作会导致物理地面位置错位高达 `25%`）。必须采用**精确 ROI 坐标对齐（`grid_sample` + 风险敏感池化 $\mathcal{A}$）**：
     - 根据 §5.3 的物理变换参数 $(w_{\text{fit}}, h_{\text{fit}}, p_x, p_y)$，将学生网格每个 patch 中心 $(u_s, v_s)$ 映射回教师 `700×700` 画布有效内容坐标 $u_t = u_s \cdot \frac{w_{\text{fit}}}{W_s} + p_x,\ v_t = v_s \cdot \frac{h_{\text{fit}}}{H_s} + p_y$，在教师有效内容区采样对齐到学生尺度；
     - 对于从细网格（`50×50`）降采样至粗网格（如 `32×24` 或 `16×16`），风险值使用 **50% 平均 + 50% 最大风险敏感池化**：
       $$\tilde{r}^{\text{T}}_p = 0.5 \cdot \text{AvgPool}_{\text{ROI}}(R^{\text{T}})_p + 0.5 \cdot \text{MaxPool}_{\text{ROI}}(R^{\text{T}})_p$$
       严格防止细桌腿、线缆、台阶边缘的局部高危峰值在降采样中被安全路面平均稀释。瓶颈向量 $\mathbf{B}^{\text{T}}$ 则在有效内容框内使用双线性 `grid_sample` 对齐至 $(H_p, W_p)$。

---

### 3.3 六项协同蒸馏总损失函数与数学定义

Stage 1 离线多信号蒸馏与深度保留总损失由 6 项互补损失构成（基准权重 $\lambda_1=2.0, \lambda_2=1.0, \lambda_3=0.5, \lambda_4=0.5, \lambda_5=1.5, \lambda_6=0.5$，均仅在有效非补边掩码 $M_{\text{valid}}$ 内求均值）：
$$\mathcal{L}_{\text{Stage1}} = \lambda_1 \mathcal{L}_{\text{risk-cont}} + \lambda_2 \mathcal{L}_{\text{risk-cls}} + \lambda_3 \mathcal{L}_{\text{cka}} + \lambda_4 \mathcal{L}_{\text{ae-safe}} + \lambda_5 \mathcal{L}_{\text{depth}} + \lambda_6 \mathcal{L}_{\text{geom-hazard}}$$

1. **连续风险回归与相对排序损失（$\mathcal{L}_{\text{risk-cont}}$）**：
   $$\mathcal{L}_{\text{risk-cont}} = \frac{1}{|\Omega_v|}\sum_{p\in\Omega_v}\left[\text{SmoothL1}(r_p, \tilde{r}^{\text{T}}_p; \beta=0.05) + 0.5\,\text{BCEWithLogits}(\ell^{\text{risk}}_p, \tilde{r}^{\text{T}}_p)\right] + 0.5\,\mathcal{L}_{\text{pair-rank}}(r, \tilde{r}^{\text{T}})$$
   - **`--bf16` 数值安全铁律**：`train_dual_system.sh:49` 默认开启 `--bf16` 自动混合精度，严禁对 `sigmoid` 后的概率 `risk_cont` 直接调用 `F.binary_cross_entropy`（PyTorch autocast 会抛出 `RuntimeError: unsafe to autocast`，且 `bf16` 在 `logit >= 5.5` 时将 `sigmoid` 舍入为 `1.0` 导致 `log(0)=NaN`）。必须直接取 `WalkRiskOutput.risk_cont_logit`（$\ell^{\text{risk}}_p$）并在 `fp32` 下调用 `F.binary_cross_entropy_with_logits(risk_cont_logit.float(), r_tilde_T.float(), reduction="none")`。
   - 其中 $\mathcal{L}_{\text{pair-rank}}$ 对同一图内差异 $|\tilde{r}^{\text{T}}_i - \tilde{r}^{\text{T}}_j| > 0.1$ 的采样 patch 对计算 Logistic 排序损失 $\frac{1}{|\mathcal{P}|}\sum \log(1 + \exp(-5\cdot \text{sign}(\tilde{r}^{\text{T}}_i - \tilde{r}^{\text{T}}_j)(r_i - r_j)))$，锁定地形间单调风险序关系。
2. **离散四级风险分类损失（$\mathcal{L}_{\text{risk-cls}}$）**：
   对齐 `WalkRisk-RGB v1`（`0:void, 1:low, 2:mid, 3:high`），统一在 `valid_patch_mask == 1` 且仅取活跃 3 类槽位 `risk_logits[..., 1:4].float()`（$\mathbf{p}_{p,1:3} = \text{softmax}(\mathbf{l}_{p,1:3}) \in \Delta^2$，严格满足 $\sum_{c=1}^3 p_{p,c} = 1$，彻底杜绝 4 类 softmax 切片造成的未归一化 KL 与 `void` 概率泄漏）：
   - 对具语义/WalkRisk 标签样本：**严格屏蔽 `y_p == 0`**（遵守 `docs/walkrisk_rgb_v1_zh.md:46` 规范），在 `y_p ∈ {1, 2, 3}` 上以目标 `y_p - 1 ∈ {0, 1, 2}` 对 `risk_logits[..., 1:4].float()` 计算类别加权交叉熵（`w = [1.0, 1.5, 2.5]`，重点惩罚高危漏报）；
   - 对仅具 STEPP 教师信号样本：按阈值 $(\tau_{12}=0.33, \tau_{23}=0.67)$ 映射为温度平滑软分布 $\mathbf{q}^{\text{T}}_p \in \Delta^2$，计算 `F.kl_div(F.log_softmax(risk_logits[..., 1:4].float(), dim=-1), q_T.float(), reduction="none").sum(dim=-1)`。
3. **旋转不变瓶颈结构对齐损失（$\mathcal{L}_{\text{cka}}$）**：
   由于 $\mathcal{M}_{\text{DAv2}}$ 相对 $\mathcal{M}_{\text{DINOv2}}$ 可能存在正交旋转，不强制逐维相等，而在批次内采样的 $M$ 个有效 patch（要求 $M \ge 2$）上于 `fp32` 居中 $\tilde{\mathbf{X}} = \mathbf{B}^{\text{S}} - \frac{1}{M}\mathbf{1}\mathbf{1}^\top\mathbf{B}^{\text{S}} \in \mathbb{R}^{M\times 32}$、$\tilde{\mathbf{Y}} = \tilde{\mathbf{B}}^{\text{T}} - \frac{1}{M}\mathbf{1}\mathbf{1}^\top\tilde{\mathbf{B}}^{\text{T}} \in \mathbb{R}^{M\times 32}$，采用**等价特征协方差形式**（$O(Md^2)$，仅需 `32×32` 矩阵乘、峰值显存 `< 10 MB`，避免直接构造 $M\times M$ Gram 矩阵在 `M=40,000` 时产生 `~19.2 GB` OOM）：
   $$\mathcal{L}_{\text{cka}} = 1 - \frac{\|\tilde{\mathbf{X}}^\top \tilde{\mathbf{Y}}\|_F^2}{\|\tilde{\mathbf{X}}^\top \tilde{\mathbf{X}}\|_F \, \|\tilde{\mathbf{Y}}^\top \tilde{\mathbf{Y}}\|_F + 10^{-8}}$$
4. **安全流形自编码重构损失（$\mathcal{L}_{\text{ae-safe}}$）**：
   仅在安全正样本掩码 $m^{\text{safe}}_p = 1$（由未来轨迹足迹投影、可通行地面语义或 $\tilde{r}^{\text{T}}_p < 0.15$ 联合确定）上优化 $\frac{\sum_p m^{\text{safe}}_p \|\text{LN}(\mathbf{f}^{(11)}_p) - \hat{\mathbf{f}}_p\|_2^2}{\max(\sum_p m^{\text{safe}}_p, 1)}$，维持自编码器自身的异常检出机制。
5. **度量深度保留与边界梯度损失（$\mathcal{L}_{\text{depth}}$）**与 **几何危险强化损失（$\mathcal{L}_{\text{geom-hazard}}$）**：精确公式见第 4 章 §4.1 与 §4.2。

---

### 3.4 非开源 8 万张数据集的开源替代配方、域校准与两阶段课程

鉴于 STEPP 论文的 60,964 帧真实数据（Richmond Forest 55,580 + Indoor Lab 5,384）及 Unreal 合成数据未公开，本方案采用 **约 95,000–100,000 帧的多域开源混合替代数据集**，在超越原 8 万张体量的同时，系统性补强室内 VLN 与 RealSense 相机域：

| 数据源 | 采样比例与规模 | 传感器与视觉特性 | 提供的混合监督信号 | 工程角色与合规许可 |
|---|---:|---|---|---|
| **GrandTour** (`leggedrobotics/grand_tour_dataset`) | **35% (35k 帧)** | ANYmal-D 前向 **RealSense D435i** RGB-D + 3×LiDAR + 6DoF 位姿 | STEPP Teacher 伪标签 + **Pose-Projection 安全足迹掩码** + 接触/打滑本体感觉 | **核心主干**：最贴近 RealSense 视角与室内外混合行走（CC BY-SA 4.0 / MIT） |
| **ScanNet++ / MP3D / HM3D** | **30% (30k 帧)**<br>(12k + 18k) | 室内高精 RGB-D / Habitat 渲染（对齐 VLN 与 Hypersim 域） | STEPP Teacher 伪标签 + **真值度量深度 $D_{\text{GT}}$** + 楼梯/家具语义 | **室内深度与落差主力**：防 Hypersim 度量深度退化，学会判别室内台阶与家具（学术非商） |
| **RUGD + RELLIS-3D + TartanDrive 2.0** | **25% (25k 帧)**<br>(6k + 6k + 13k) | 户外林地/越野 RGB + LiDAR + BEV 高度图与粗糙度 | STEPP Teacher 伪标签 + 地形语义三分类映射 + **TartanDrive 轨迹投影** | **户外危险地形补全**：水洼、泥泞、灌木、碎石分级（CC BY-NC-SA / CC-BY-4.0） |
| **WalkRisk-RGB v1 + 仓库脚本扩展集** | **10% (10k 帧)**<br>(108 train + 扩展) | RealSense `640×480` 对齐（`fetch_sanpo_walks.py` + `prepare_sam_risk.py` + `walkrisk_qwen.py`） | 4 类区域级标签（`void/low/mid/high`）+ 人工复核修正（如白色落地花盆） | **RealSense 域与 4 级校准**：**现有 12 帧 `test` 严格留作测试锚点，绝不入训**（SANPO CC BY 4.0 / EgoWalk MIT） |

#### 关键数据加工与训练课程协议

1. **安全足迹投影（复现 STEPP `extract_future_poses.py` 与四足爬梯过滤）**：在 GrandTour 与 TartanDrive 上取未来 $\Delta t \in [0.2\text{ s}, 4.0\text{ s}]$ 内无打滑/急停的底盘轨迹中心，按底盘宽度 $W_{\text{base}}$（Bunker `0.6 m` / Go2 `0.4 m`）构造包络多边形，经相机内外参反投影并剔除深度遮挡后标记 $m^{\text{safe}}_p = 1$。**针对 `GrandTour` 四足 `ANYmal-D` 平台特性，必须施加机身姿态与台阶高度过滤：`|\text{pitch}| < 12^\circ`、`|\text{roll}| < 12^\circ` 且足迹邻域局部高程跳变 `|\Delta z| < 0.05\text{ m}`**，严防将四足可攀爬的楼梯、路缘石与陡峭岩石误标为轮式 `Bunker` 的安全可行走区。
2. **语义到 3 级 Risk 的统一映射**：`low (1)`: 平整铺装/地板/地毯/压实土路；`mid (2)`: 草地/碎石/浅泥/缓坡路缘；`high (3)`: 深水坑/灌木/树干/岩石/护栏/墙壁/楼梯跌落沿/行人；`void (0)`: 天空/未标注区/Letterbox 补边。
3. **分域 `cutoff` 校准**：按 $\mathcal{D}\in\{\text{indoor\_flat}, \text{outdoor\_paved}, \text{outdoor\_offroad}\}$ 分别统计纯安全区（$m^{\text{safe}}_p = 1$）教师重构误差的 95% 分位数 $c_{\mathcal{D}} = Q_{0.95}(\{e^{\text{T}}_p\})$，执行 $r^{\text{T}}_p = \text{clip}\!\left(e^{\text{T}}_p / (c_{\mathcal{D}} / 0.33),\, 0,\, 1\right)$（即分母为 $c_{\mathcal{D}} / 0.33 \approx 3.03\, c_{\mathcal{D}}$），确保 $e^{\text{T}}_p < c_{\mathcal{D}}$ 的 $Q_{0.95}$ 安全路面严格落于 `[0, 0.33)`（低于 $\tau_{12}=0.33$，$e^{\text{T}}_p = c_{\mathcal{D}}$ 恰好位于边界 `0.33`），高危障碍落于 `[0.67, 1.0]`。
4. **两阶段训练课程与 Stage 1 `risk_to_token` 隔离机制**：
   - **Stage 1（离线纯视觉风险蒸馏 + 深度保留预训练，不涉及 LLM/DiT）**：冻结 `rgb_model` 与 `depth_oracle_head`，仅训练 `WalkRiskAdapterMLP`（`419,174` 参数）；95k–100k 数据上训练 **10 epochs**，AdamW（`lr=5e-4`, `weight_decay=1e-4`, cosine 至 `1e-5`, 5% warmup）。
     - *Stage 1 `alpha_res = 0` 隔离说明*：在 Stage 1 中由于 `alpha_res = 0`，`z_out = f_vit + alpha_res * risk_delta` 在 Step 0 对 `risk_to_token` 的梯度严格为 `0`（仅 `I_GT==1` 样本上 `alpha_res` 会收到深度微调梯度而非风险梯度）。工程上明确两类等效处理：（a）保持 `alpha_res` 在 Stage 1 冻结为 `0`，将 `risk_to_token`/`alpha_res` 作为干净的残差脚手架在 **Stage 2 由 Path A1/A2 的流匹配损失 $\mathcal{L}_{\text{FM}}$ 激活**（同时 Path A2/A3 在 Stage 2 直接消费 `risk_delta`）；或（b）在 Stage 1 训练期对 `risk_delta` 挂载一个轻量一次性辅助线性探针 `0.1 * L_risk-cont(Linear(384,1)(risk_delta))` 预先赋予 `risk_to_token` 风险方向对齐（Stage 2 前丢弃该探针）。
     - **门禁**：通过 Tier-1 深度退化检验与 Tier-2 Spearman $\rho \ge 0.80$ 后进入 Stage 2。
   - **Stage 2（Dual VLN Sys1 流匹配联合微调）**：加载 `InternVLA-N1-DualVLN` 与 Stage 1 `WalkRiskAdapterMLP`；按 §1.2 修改 `internvla_n1_trainer.py` 冻结 `rgb_model` 与系统 2（`tune_mm_* = False`）；差异化学习率：`WalkRiskAdapterMLP` 设为 **`2e-5`**（防遗忘），`risk_summary_proj` / `risk_film` 与原生 Sys1 模块设为 **`1e-4`**；每步以 **80% InternData-N1 $\mathcal{L}_{\text{FM}}$ + 20% 蒸馏辅助批次 $0.2\,\mathcal{L}_{\text{Stage1}}$** 联合微调 **3 epochs**（DeepSpeed ZeRO-2 `bf16`）。

---

## 4. 深度信息保留机制、深度增强 Risk 判断与网络形态对比（R2）

### 4.1 冻结 ViT 下的三重深度信息防退化机制

`[Code-Verified]` 由 `dpt.py:164-185` 可知，`DepthAnythingV2('vits')` 的 `DPTHead` 读取 ViT 中间层 **`[2, 5, 8, 11]`**。当 `rgb_model` 完全冻结且 `WalkRiskAdapterMLP` 仅接在末层 Block 11 之后时，浅中层 `[2, 5, 8]` 张量物理恒定不变，唯一需守护的是输出向量 $\mathbf{z}^{\text{out}}_p = \mathbf{f}^{(11)}_p + \boldsymbol{\alpha}_{\text{res}} \odot \Delta \mathbf{z}^{\text{risk}}_p$ 的度量深度流形。为此构建三重互补约束：

1. **机制 1：冻结 `DPTHead` 多尺度深度一致性与真值损失（$\mathcal{L}_{\text{depth}}$）**：
   - 单次前向调用 `rgb_model.get_intermediate_layers(x, n=[2, 5, 8, 11], return_class_token=True, norm=True)`，将末层特征替换为 `z_out` 构造 `feats_adapt = [(f_2,c_2), (f_5,c_5), (f_8,c_8), (z_out,c_11)]`，在 **`fp32` 域**（关闭 `bf16` autocast：`with torch.amp.autocast('cuda', enabled=False):`，因 `blocks.py:55, 119` 含 `FloatFunctional.add` 且 `dpt.py:113, 146` 含 `Sigmoid()` 与 `align_corners=True`）送入**冻结的 `DPTHead`**（`requires_grad=False`，允许梯度回传至输入 `z_out`）：
     $$\hat{D}_{\text{adapt}} = 20.0 \cdot \text{DPTHead}(\text{feats\_adapt}, \text{patch\_h}, \text{patch\_w}).\text{squeeze}(1), \qquad \hat{D}_{\text{orig}} = 20.0 \cdot \text{DPTHead}(\text{feats\_orig}, \text{patch\_h}, \text{patch\_w}).\text{squeeze}(1)$$
   - 定义尺度不变对数误差 $\mathcal{L}_{\text{SI-Log}}$（取 $\lambda = 0.85 < 1.0$ 以保留 $1-\lambda = 0.15$ 的绝对对数尺度锚定项，令 $d_i = \log \max(D_1(i), 10^{-4}) - \log \max(D_2(i), 10^{-4})$）：
     $$\mathcal{L}_{\text{SI-Log}}(D_1, D_2) = \sqrt{\frac{1}{|\Omega|}\sum_{i\in\Omega} d_i^2 - \frac{0.85}{|\Omega|^2}\left(\sum_{i\in\Omega} d_i\right)^2 + 10^{-8}}$$
   - 严格过滤像素真值域 $D_{\text{GT}} \in [0.1, 20.0]\text{ m}$（剔除 `0.0` 空洞及超过 `DPTHead.max_depth=20.0` 的户外远距 LiDAR 饱和点），并联合有效像素掩码 $M_{\text{valid,pix}}$ 执行**掩码池化**构造 patch 基准深度 $D^{\downarrow}_{\text{orig}} = \frac{\text{AvgPool}_{14\times 14}(\hat{D}_{\text{orig}} \odot M_{\text{valid,pix}})}{\max(\text{AvgPool}_{14\times 14}(M_{\text{valid,pix}}), 10^{-4})}$（同理构造 $D^{\downarrow}_{\text{GT}}$，杜绝 Branch A1 骑缝行 `y_p=6,43` 混入黑边伪深度）：
     $$\mathcal{L}_{\text{depth}} = \mathcal{L}_{\text{SI-Log}}(\hat{D}_{\text{adapt}}, \hat{D}_{\text{orig}}) + 0.5\,\mathcal{L}_{\text{grad}}(\log \hat{D}_{\text{adapt}}, \log \hat{D}_{\text{orig}}) + 0.5\,\|\log \hat{d}_p - \log D^{\downarrow}_{\text{orig}}\|_1 + \mathbb{I}_{\text{GT}}\cdot \left[\mathcal{L}_{\text{SI-Log}}(\hat{D}_{\text{adapt}}, D_{\text{GT}}) + 0.5\,\mathcal{L}_{\text{SI-Log}}(\hat{d}_p, D^{\downarrow}_{\text{GT}})\right]$$
     其中 $\hat{d}_p$ 与 $D^{\downarrow}$ 仅在 `M_valid == 1` 区域计算损失，$\lambda=0.85$ 确保 $\mathbb{I}_{\text{GT}}$ 同时将 `DPTHead` 与 `DepthCueMLP` 锚定至真实米制尺度，而空间梯度项 $\mathcal{L}_{\text{grad}}$ 防止边缘深度台阶被平滑。
2. **机制 2：基于 `DPTHead.projects[3]` SVD 的精确子空间正交保护（$\mathcal{L}_{\text{ortho}}$）**：
   - `[Code-Verified]` 核查 `dpt.py:51-59, 128` 发现，`DPTHead` 读取 Block 11 的第一个算子 `self.projects[3]` 为 `nn.Conv2d(384, 384, kernel_size=1, stride=1, padding=0)`（默认含 `bias=True`），其权重等价于逐 patch 线性矩阵 $W_D \in \mathbb{R}^{384 \times 384}$；且在差分项 $\mathbf{z}^{\text{out}}_p - \mathbf{f}^{(11)}_p$ 中偏置项精确代数相消。
   - 因此，Block 11 输出中**所有能驱动 `DPTHead` 度量深度解码的分量，完全由 $W_D$ 的行空间决定**。离线对 $W_D = U \Sigma V^\top$ 做 SVD，在训练损失中追加软正交保护项（并可并入 $\mathcal{L}_{\text{depth}}$ 同阶权重 `0.5`）：
     $$\mathcal{L}_{\text{ortho}} = \frac{1}{N}\sum_{p=1}^N \|W_D(\mathbf{z}^{\text{out}}_p - \mathbf{f}^{(11)}_p)\|_2^2$$
     *(消融备选：硬正交投影 $\Delta \mathbf{z}^{\perp}_p = (\mathbf{I} - V_r V_r^\top)\Delta \mathbf{z}^{\text{risk}}_p$，截取累计奇异能量 95% 的前 $r$ 个方向实现代数绝对零干扰；工程默认采用软惩罚以允许适度深度-风险特征复用。)*
3. **机制 3：全局余弦与范数表征保持（$\mathcal{L}_{\text{pres}}$）**：
   $$\mathcal{L}_{\text{pres}} = \frac{1}{N}\sum_{p=1}^N \left[\left(1 - \cos(\mathbf{z}^{\text{out}}_p, \mathbf{f}^{(11)}_p)\right) + 0.1\,\|\mathbf{z}^{\text{out}}_p - \mathbf{f}^{(11)}_p\|_2^2\right]$$
   保证流向 `MemoryEncoder` 的通用帧间匹配语义方向不发生坍塌。

---

### 4.2 利用深度信息进一步强化 Risk 判断能力

1. **攻克纯 RGB STEPP 的四类典型盲区**：
   - **白色/同色低对比度近场障碍**：对应 `docs/walkrisk_rgb_v1_zh.md:116` 实测暴露的典型故障（`internnav-office-r1-0000` 白色地面上的白色落地花盆被纯 RGB 误判为 `low`）。`DepthCueMLP` 提取的局部逆深度 $1/(\hat{d}_p+0.1)$ 与邻域梯度 $\|\nabla \hat{d}_p\|_2$ 能即刻捕捉凸起几何不连续，经 `Depth-FiLM` 放大异常重构响应。
   - **同材质落差与向下台阶（Drop-offs）**：灰色水泥台阶向下连接灰色地面时 RGB 纹理连续性高，但纵向深度梯度 $\nabla_y \hat{d}_p$ 与 Laplacian 曲率 $\Delta \hat{d}_p$ 呈显著阶跃峰值。
   - **平坦地面强阴影/反光抑噪**：树影或反光大理石常使纯 RGB 自编码器重构误差升高（误报）；平滑共面的低阶深度导数帮助 `Depth-FiLM` 抑制虚假高危报警。
   - **RealSense D455 `< 0.52 m` 盲区冗余**：实机立体深度在近距与白墙/玻璃面失效置 `0` 时，`d_proxy` 自动无缝接管几何风险推理。
2. **几何危险边界强化损失（$\mathcal{L}_{\text{geom-hazard}}$）**：
   - 在含真值深度/3D 点云的数据集（GrandTour、ScanNet++、MP3D/HM3D、TartanDrive）上，反投影计算局部表面法向量 $\mathbf{n}_p$ 与相对地面高度 $h_p$，构建几何危险掩码 $y^{\text{geom}}_p = 1$（满足近场陡峭表面 $\arccos(\mathbf{n}_p \cdot \mathbf{e}_z) > 25^\circ$ 且 $d < 3.5\text{ m}$，或高度突变 $|\Delta h_p| > 0.12\text{ m}$）。
   - 施加单侧铰链损失，即使 RGB 外观近似安全、在几何危险边界处仍强制拉高连续风险：
     $$\mathcal{L}_{\text{geom-hazard}} = \frac{1}{\max(\sum_p y^{\text{geom}}_p, 1)} \sum_{p} y^{\text{geom}}_p \cdot \max\left(0, \; 0.70 - r_p\right)^2$$

---

### 4.3 ViT 后接其他形态网络的定量对比分析

在冻结 `DepthAnythingV2('vits')` 的前提下，若考虑放宽“仅限逐 patch 纯 MLP”约束而更换其他网络形态，下表以统一口径（`1 MAC = 2 FLOPs`）给出精确结构对比：

| 后接网络形态 | 核心结构描述 | 新增参数量 | 单帧算力 (`224×224`, $N=256$) | 单帧算力 (`700×700`, $N=2500$) | 空间感受野与局部几何能力 | 深度保留复杂度与约束合规性 | 综合评价 |
|---|---|---:|---:|---:|---|---|---|
| **基线：单隐层最小 MLP (`M-1Layer`)** | `LN(384) → Linear(384, H) → GELU → [384, 4, 1]`（取 $H=512$） | ~0.39M | `0.10 GMACs` (`0.20 GFLOPs`) | `0.98 GMACs` (`1.96 GFLOPs`) | 极弱（纯单点非线性映射，无邻域差分与瓶颈重构机制） | 易合规，但缺乏 STEPP 异常重构泛化性 | 仅作消融对照基线 |
| **形态 A：逐 Patch 纯 MLP (`WalkRiskAdapterMLP`，本文主方案)** | `DepthCueMLP`（MLP + 固定 3×3 Sobel）+ 7 隐层 STEPP 对称瓶颈 `[256..32..256]` + `Depth-FiLM` | **0.42M** | **0.11 GMACs** (`0.21 GFLOPs`) | **1.03 GMACs** (`2.06 GFLOPs`) | 中等（通过固定差分核感知深度坡度与台阶跳变，零空间混叠） | **严格合规**：零可学习空间卷积，SVD/DPTHead 逐 patch 一致性易收敛 | **★★★★★（主推方案）** |
| **形态 B：ConvNeXt / `DWConv3×3` 空间块** | 在瓶颈前端/输出端加入 2 层 `DWConv3×3(groups=384) + LN + 1×1 MLP` | ~0.44M (+15K) | `0.11 GMACs` (`0.22 GFLOPs`) | `1.12 GMACs` (`2.24 GFLOPs`) | **强局部边缘感知**：可自适应学习窄门柱、线缆、台阶边缘的 2D 纹理+深度耦合模式 | 引入少量可学习 3×3 空间卷积（偏离纯 MLP），仍易保持逐 patch 深度对齐 | **★★★★☆（后续扩展首选）** |
| **形态 C：`[2,5,8,11]` 跨层融合头** | `get_intermediate_layers([2,5,8,11])` 经 4× `Linear(384,96)` 压缩拼接为 `384` 后接 MLP | ~0.57M | `0.15 GMACs` (`0.30 GFLOPs`) | `1.43 GMACs` (`2.86 GFLOPs`) | **强细粒度细节**：浅层 `[2,5]` 找回 `14×14` patch 内高频小障碍轮廓 | ViT 前向零额外计算（仅缓存中间层），直接对齐 `DPTHead` 四层输入 | **★★★★☆（细小障碍场景优选）** |
| **形态 D：浅层 Transformer 风险头** | 2 层 `Self-Attention(d=384, heads=6)` 全局空间交互 | ~3.96M | `1.12 GMACs` (`2.24 GFLOPs`) | **`19.5 GMACs`** (`39.0 GFLOPs`) | **强长程拓扑推理**：可识别整条走廊封堵 | 高延时（`700×700` 下 $O(N^2)$ 暴增 18×）且全局注意力易过平滑模糊精细障碍边界 | **★★☆☆☆（仅适合在 `16×16` 低分特征上做摘要头）** |

---

## 5. RealSense D455 相机规格、700×700 Resize 设计与原生分辨率分支（R3）

### 5.1 RealSense D455 硬件模态与 `InternNav-RL` 实时部署链路

`[Code-Verified]` 依据 Intel RealSense D400 系列（OV9782 1MP 全局快门传感器，95 mm 基线）官方规格及仓库部署文件（`deploy/Readme_zh.md:45-48`, `deploy/go2/realsense_publisher.py:20-93`, `scripts/realworld/http_internvla_server.py:14-16`, `http_internvla_client.py:122,231`, `deploy/bunker/velocity_bridge.py:20`）：

| D455 工作模式 | 分辨率 `(W×H)` | 纵横比 | 最大帧率 | 标称视场角 `(H×V)` | 整除 `14`？ | 仓库现行映射与物理约束 |
|---|---:|---|---:|---|---|---|
| **Max RGB** | `1280 × 800` | `16:10` | 30 fps | `~90° × 65°` | ❌ (`1280%14=6, 800%14=2`) | 文档上限参考（`docs/walkrisk_rgb_v1_zh.md:16`） |
| **Max Depth** | `1280 × 720` | `16:9` | 30 fps | `~87° × 58°` | ❌ (`1280%14=6, 720%14=6`) | RGB+Depth 同幅上限 |
| **Optimal Stereo** | `848 × 480` | `16:9` | 90 fps | `~87° × 58°` | ❌ (`848%14=8, 480%14=4`) | 推荐高帧率双目深度模式 |
| **Default Deploy** | **`640 × 480`** | **`4:3`** | 90 fps（配 `30 fps`） | **`~79.2° × 63.7°`** | ❌ (`640%14=10, 480%14=4`) | **Go2 / Bunker / SDK 现网默认模式**；对应 `CAMERA_INTRINSIC`: `fx=fy=386.5, cx=328.9, cy=244.0` |
| **Compact 16:10** | `640 × 400` | `16:10` | 90 fps | `~90° × 65°` | ❌ (`640%14=10, 400%14=8`) | 16:10 轻量模式 |

**核心硬件与实时链路约束**：
1. **`rs.align(rs.stream.color)` 与 Min-Z 盲区**：对齐深度图继承彩色流 `(W, H)` 与 FOV，因此彩色与深度**必须配置同分辨率/同纵横比**（如双 `640×480` 或双 `848×480`），避免出现边缘 `depth == 0` 黑带。此外 D455 在 `< 0.40–0.52 m`（Min-Z）及强反光玻璃/纯白墙面存在天然立体深度丢帧（`z16 == 0`），**这也是风险模型必须以冻结 RGB `DepthAnythingV2` 为基础，仅将 D455 深度作为可选补强的原因**。
2. **内参断链风险**：`realsense_publisher.py:40` 发布了 `/camera/camera/color/camera_info`，但 `http_internvla_client.py:245-253` 未订阅同步。后续切换分辨率时必须通过 ROS2 `camera_info` 动态传递内参 $K$，再应用 $K' = S_{\text{edge}} K$。
3. **实时节拍预算**：客户端 `planning_thread` 目标周期 **`DESIRED_TIME = 0.3 s`（3.33 Hz）**，`bunker/velocity_bridge.py:20` 设置了 **`command_timeout = 0.5 s`** 底层硬件看门狗。需要精确区分两级保护机制（`http_internvla_client.py:76-114, 175-178, 382-399`）：`control_thread` 以 **10 Hz** 独立周期持续向 `/cmd_vel_bridge` 发送控制量，因此单纯服务端慢不会直接饿死 `velocity_bridge` 看门狗（除非 `control_thread` 自身卡死）；但若开启 `max_data_age > 0` 且 `planning_thread` 阻塞或收到 `< 5` 个路标点（`last_plan_at = None`），`control_data_is_fresh()` 将返回 `False` 并强制 `control_thread` 以 10 Hz 发布显式零速 `(0.0, 0.0)` 停机。由此反推：**服务端 Sys1 单步总推理耗时（含 ViT + Risk MLP + MemoryEncoder + QFormer + 10 步 DiT）必须严格控制在 P95 `<= 150 ms`（端到端 HTTP RTT `<= 250 ms`）**。

---

### 5.2 技术澄清：DINOv2 `518×518` 位置编码机制 vs STEPP 固定 `700×700`

`[Code-Verified]` 针对“STEPP 因 DINO 位置编码局限而固定为 `700×700`”的工程背景，经逐行核验 `internnav/model/encoder/depth_anything/depth_anything_v2/dinov2.py:180-211, 402-404` 与 `dinov2_layers/patch_embed.py:69-75`，明确如下事实：

1. **DINOv2 原生 `pos_embed` 并非固定在 `700×700`**：`DepthAnythingV2('vits').pretrained`（及 STEPP 的 `dinov2_vits14`）原生 `img_size = 518`（$37\times 37 = 1369$ patch + 1 `[CLS]` = `[1, 1370, 384]`）。其内置的 `interpolate_pos_encoding(x, w, h)` 会自动对 `37×37` 网格执行**双三次插值（`bicubic`, `interpolate_offset=0.1`）**以适配任意合法输入尺寸，唯一硬性约束是 **`H % 14 == 0` 且 `W % 14 == 0`**。
2. **STEPP 固定 `700×700` 的真正原因与双分支架构依据**：STEPP 选择 `700×700`（`50×50 = 2500` patches）是为了在 Jetson 算力与地面细粒度判别之间折中，并固化了其公开权重（`all_data.pth`）的分布基准。因此：**离线 Teacher 伪标签阶段必须固定在 `700×700` 运行以匹配原权重分布；而学生训练与实机部署阶段完全自由**——既可运行 `700×700`（**分支 A1**），也可运行 D455 原生纵横比整除-14 分辨率（**分支 B**），由实测性能与消融指标定量裁决。

---

### 5.3 分支 A：相机输入后 Resize 至 `700×700` 的设计与影响精算

#### 5.3.1 几何保真预处理与内参变换 $K' = S_{\text{edge}} K$

现有 `internvla_n1` 对 `640×480`（4:3）直接执行非等比压扁至 `224×224`（1:1）。若在 `700×700` 直接压扁（Direct Squash），`640×480`（4:3）或 `848×480`（16:9）将分别承受 **$1.33\times$** 与 **$1.77\times$** 水平压缩畸变，严重扭曲地面坡度与障碍物横向宽度；而中心裁切（Center-Crop）则会直接丢弃左右 `25% ~ 43.4%` 转弯侧向视野。

因此分支 A 严格采用 **等比补黑对齐（Isotropic Letterbox + `valid_patch_mask`）**（与仓库 `scripts/dataset_converters/walkrisk_sensor_views.py:62-85` 一致）：
- 对原生分辨率 $(W_0, H_0)$（无预先裁切时 $x_0=y_0=0, r_w=W_0, r_h=H_0$）映射至目标 $(W_t, H_t) = (700, 700)$：
  $$s = \min\!\left(\frac{W_t}{r_w},\ \frac{H_t}{r_h}\right), \quad w_{\text{fit}} = \text{round}(r_w \cdot s),\quad h_{\text{fit}} = \text{round}(r_h \cdot s), \quad p_x = \left\lfloor \frac{W_t - w_{\text{fit}}}{2} \right\rfloor,\quad p_y = \left\lfloor \frac{H_t - h_{\text{fit}}}{2} \right\rfloor$$
  取精确缩放比 $s_x = w_{\text{fit}} / r_w,\ s_y = h_{\text{fit}} / r_h$，依像素中心 `0.5` 偏移约定计算变换后内参：
  $$S_{\text{edge}} = \begin{bmatrix} s_x & 0 & p_x - s_x x_0 + 0.5(s_x - 1) \\ 0 & s_y & p_y - s_y y_0 + 0.5(s_y - 1) \\ 0 & 0 & 1 \end{bmatrix}, \quad K'_{3\times 3} = S_{\text{edge}} \cdot K_{3\times 3}$$
- **数值实例（现网 `640×480` -> `700×700` Letterbox）**：$s = 700/640 = 1.09375$，$w_{\text{fit}}=700,\ h_{\text{fit}}=525$，$p_x=0,\ p_y=87$；有效图像位于 $y\in[87, 612)$（占 75.0%），对应内部全有效 Patch 行 **`y_p ∈ [7, 42]`**（共 36 行；`y_p ∈ {6, 43}` 为跨边界骑缝行）。内参更新为：$f_x' = f_y' = 422.734\text{ px}$，$c_x' = 359.781\text{ px}$（精确值 `359.78125`），$c_y' = 353.922\text{ px}$（精确值 `353.921875`）。同步生成布尔掩码 `M_valid ∈ {0, 1}^{50×50}`（避免黑边在 `DepthCueMLP` 梯度差分与损失中被误判为高危悬崖）。

#### 5.3.2 对下游维度、显存与计算量的精确影响及 `MemoryEncoder` 崩溃分析

`[Analytical]` 下表基于仓库真实模块参数（ViT-S/14 `12层/384d/6头`, `MemoryEncoder` `3层/384d/max_len=512`）精算单次推理（`B'=1`）开销（`1 MAC = 2 FLOPs`）：

| 分辨率 `(W×H)` | Patch 网格 | 单帧 Token $N_p$ | 双帧 Token $N$ | ViT 单帧计算量 | ViT 双帧计算量 | ViT 注意力矩阵规模倍率 | `MemoryEncoder` 计算量 | `MemoryEncoder` 注意力 $O(N^2)$ 倍率 | `MemoryEncoder` 兼容性 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`224×224`（基线）** | `16 × 16` | `256` | `512` | `6.12 GMACs` (`12.25 GFLOPs`) | `12.25 GMACs` (`24.50 GFLOPs`) | `1.00×` | `3.93 GMACs` (`7.85 GFLOPs`) | `1.00×` | ✅ 原生匹配 `max_len=512` |
| **`336×252` (4:3)** | `24 × 18` | `432` | `864` | `11.02 GMACs` (`22.04 GFLOPs`) | `22.04 GMACs` (`44.08 GFLOPs`) | `2.84×` | `7.33 GMACs` (`14.66 GFLOPs`) | `2.85×` | ❌ 超 512 |
| **`448×336` (4:3)** | `32 × 24` | `768` | `1,536` | `21.95 GMACs` (`43.90 GFLOPs`) | `43.90 GMACs` (`87.80 GFLOPs`) | `8.95×` | `15.40 GMACs` (`30.80 GFLOPs`) | `9.00×` | ❌ 超 512 |
| **`644×476` (4:3)** | `46 × 34` | `1,564` | `3,128` | `56.16 GMACs` (`112.31 GFLOPs`) | `112.31 GMACs` (`224.62 GFLOPs`) | `37.08×` | `42.84 GMACs` (`85.68 GFLOPs`) | `37.32×` | ❌ 超 512 |
| **`700×700` (STEPP)** | `50 × 50` | `2,500` | `5,000` | **`111.32 GMACs`** (`222.63 GFLOPs`) | **`222.63 GMACs`** (`445.26 GFLOPs`) | **`94.70×`** | **`90.04 GMACs`** (`180.08 GFLOPs`) | **`95.37×`** | 💥 **直接崩溃！** |

**两大硬阻塞机理**：
1. **`MemoryEncoder(max_len=512)` 第 91–92 行直接崩溃**：`internvla_n1_arch.py:83, 91-92` 中 `pos = self.memory_pos[:N, :]` 在 $N=5000 > 512$ 时 Python 切片仍返回 `(1, 512, 384)`，随后 `memory + pos` 直接抛出 `RuntimeError: tensor a (5000) must match tensor b (512) at dim 1`。
2. **显存与吞吐爆炸**：训练期 `B'=2×12=24` 时，若未经池化将 `N=5000` 喂入 `MemoryEncoder`，标准 `TransformerEncoder` 注意力激活即占用约 **`21.6 GB`**（基线仅 `0.226 GB`，暴增 **`95.4×`**）；`QFormer` Cross-Attention 计算量亦暴增 **`9.77×`**（`1.9 -> 18.43 GMACs`）。

#### 5.3.3 分支 A 工程改造对比：方案 A1（推荐） vs 方案 A2（不推荐）

| 改造维度 | 方案 A1（推荐）：非对称双帧 + Masked Spatial Pooling | 方案 A2（不推荐）：全序列展开 + 2D 分帧插值 `memory_pos` |
|---|---|---|
| **双帧分辨率配置** | `pix_goal` 保持 `224×224`（`256` tokens，`6.12 GMACs`），仅 `cur` 走 `700×700`（`2500` tokens，`111.32 GMACs`）；推理期 `pix_goal` 按 `PLAN_STEP_GAP=4` 缓存复用，**单步均摊 ViT 算力降至 `111.32 GMACs`（较双帧 `700×700` 省 50%）**。 | 双帧或至少 `cur` 展平直接喂入 `MemoryEncoder`（`5000` 或 `2756` tokens）。 |
| **`MemoryEncoder` 兼容性** | 先裁剪有效内容 ROI（如 `y_p ∈ [6:44)`），再经 Masked Valid-ROI Spatial Pooling（`→ 16×16`）将 `z_out` 压缩回 `[B', 256, 384]`（杜绝黑边行占满上下两行并保持与 `f_goal` 的上下对齐），拼接为 `[B', 512, 384]`，**100% 复用 `MemoryEncoder(max_len=512)` 与 `QFormer` 拓扑**（`3.93 + 1.9 GMACs`）；注：Step-0 零误差兼容仅严格成立于 `224×224` 基线，分支 A1 须经 Stage 2 联合微调适配池化网格。 | 必须将 `memory_pos` 拆为两帧 `[16×16, 384]` 分别做 2D 插值后再拼接（禁止 1D 跨帧插值）；仅 `MemoryEncoder` 就耗 `35.38 ~ 90.04 GMACs`、训练显存暴增 `29× ~ 95×`，随后仍被 `QFormer` 压成 32 个向量，性价比极低。 |
| **高分辨率 Risk 利用率** | 全分辨率 `50×50` 风险图直通 Path A2 象限摘要与 Path B `K'` 反投影 MPC 滤波，精确保留像素级近场避障坐标。 | 全局自注意容易混合背景纹理，增加推理延迟却不提升 Path B 空间精度。 |

---

### 5.4 分支 B：保留 D455 原生纵横比分辨率的方案与定量判定依据

#### 5.4.1 硬性 Go / No-Go 判定规则（何时放弃 `700×700`、切换至分支 B）

工程落地时在目标硬件（服务端 RTX 4090/A100 或边缘端 Jetson AGX Orin）完成 200 帧压力基准与验证集评估后，按以下 **硬性判定门禁** 决策：

| 判定维度 | 触发切换至分支 B（放弃 `700×700` 分支 A1）的定量条件 | 对应的系统工程约束根因 |
|---|---|---|
| **1. 端到端实时性门禁（硬红线）** | 服务端单步 Sys1 推理时延 **`P95 > 150 ms`**，或含 JPEG/PNG 传输的端到端 HTTP RTT **`P95 > 250 ms`** | 导致 `http_internvla_client.py:122` 的 `DESIRED_TIME=0.3s`（3.33 Hz）丢帧，逼近 `velocity_bridge.py:20` 的 `0.5s` 看门狗停机阈值 |
| **2. 训练显存与吞吐门禁** | `train_dual_system.sh` 默认批次（`bs=2, T=12`）下发生 **OOM**，或训练吞吐较 `224×224` 下降 **`> 4×`** | `700×700` 单帧 ViT MACs 较 `224×224` 高出 **`18.18×`** |
| **3. 精度性价比消融门禁** | 若条件 1、2 均通过，但在同蒸馏配方下 `700×700` 相比 D455 原生纵横比分支 B（如 `448×336`）的 **`AUROC` 增益 `< +0.02` 且 `High-Risk Recall` 增益 `< +0.02`** | 表明 0.5–5 m 步行近场尺度下 `32×24` 网格已足够分辨台阶、门槛与花盆，`700×700` 属于算力过采样冗余 |

> **决策铁律**：满足条件 1 或条件 2 任一项，**无条件启用分支 B**；全部通过时按条件 3 择优固化。

#### 5.4.2 分支 B 候选分辨率矩阵、内参变换与离线 ROI `grid_sample` 对齐

针对 `PatchEmbed` 整除 `14` 的硬性要求，分支 B 通过 **最小尺度等比缩放 / 极微裁剪** 保持 D455 原生视野与纵横比（0% 畸变且无黑边），利用 `dinov2.py:180` 原生 `interpolate_pos_encoding` 无缝运行：

| D455 原生输入 | 分支 B 档位名称 | 学生 ViT 尺寸 `(W_s×H_s)` | 变换方式与几何畸变 | Patch 网格 | 单帧 Token $N_p$ | 单帧 ViT 解析算力 | 相对 `700×700` 算力节省 | 变换内参 $K'$ 示例（基于 `640×480` 默认内参） |
|---|---|---:|---|---|---:|---:|---:|---|
| `640×480` (4:3) | **B-High（近原生零损）** | **`644 × 476`** | 极微缩放/pad（误差 `< 1.5%`） | `46 × 34` | `1,564` | `56.16 GMACs` (`112.31 GFLOPs`) | **-49.5%** | $s_x=1.00625, s_y=0.99167$ |
| `640×480` (4:3) | **B-Balanced（推荐实机档）** | **`448 × 336`** | **精确 4:3 等比缩放**（$s=0.700$，**0% 畸变**） | `32 × 24` | `768` | **`21.95 GMACs`** (`43.90 GFLOPs`) | **-80.3%** | $f_x'=f_y'=270.55,\ c_x'=230.08,\ c_y'=170.65$ |
| `640×480` (4:3) | **B-Fast（高帧率轻量档）** | **`336 × 252`** | **精确 4:3 等比缩放**（$s=0.525$，**0% 畸变**） | `24 × 18` | `432` | `11.02 GMACs` (`22.04 GFLOPs`) | **-90.1%** | $f_x'=f_y'=202.91,\ c_x'=172.44,\ c_y'=127.863$（精确 `172.435, 127.8625`） |
| `640×480` (4:3) | **B-UltraFast（基线等价）** | **`224 × 224`** | 直接压扁（兼容旧基线） | `16 × 16` | `256` | `6.12 GMACs` (`12.25 GFLOPs`) | **-94.5%** | $s_x=0.35, s_y=0.4667$（含各向异性） |
| `848×480` (16:9) | **B-WideHigh** | **`840 × 476`** | 几乎原生（误差 `0.11%`） | `60 × 34` | `2,040` | `82.19 GMACs` (`164.38 GFLOPs`) | **-26.2%** | 针对 `848×480` 流实时标定 $K$ 缩放 |
| `848×480` (16:9) | **B-WideBalanced** | **`448 × 252`** | **精确 16:9 等比缩放**（$s=0.5283$，**0% 畸变**） | `32 × 18` | `576` | `15.45 GMACs` (`30.90 GFLOPs`) | **-86.1%** | 针对 `848×480` 流实时标定 $K$ 缩放 |

**离线 `700×700` Teacher → 分支 B 原生学生网格蒸馏与接口衔接**：
1. 离线阶段仍让 STEPP Teacher 在 `700×700`（`50×50`）运行并保存 $R^{\text{tea}}_{50\times 50}$ 及 Letterbox 有效框（如 `y∈[87,612)`）；
2. 训练学生时通过 **§3.2 的精确 ROI `grid_sample` + 50% Avg/Max 池化算子**从教师有效内容框采样对齐到学生网格（如 `32×24`），杜绝黑边混叠与 `25%` 地面空间错位；
3. 下游 Sys1 通过 `AdaptiveAvgPool2d((16, 16))` 将学生 `F_post` `[B', 24, 32, 384]` 压至 `[B', 256, 384]` 送入 `MemoryEncoder(max_len=512)`（同样须经 Stage 2 联合微调适配无畸变池化特征），同时保留全精度 `R_{24×32}` 供 Path A2/A3 与 Path B（使用表内对应 $K'$）消费。

---

## 6. 三层可执行评价指标、消融矩阵与工程实施核对清单（R4）

### 6.1 第一层：深度信息保留能力指标（Depth Preservation Metrics）

- **测试基准**：**ScanNet++ 验证集**（高精度室内激光深度）、**HM3D / Matterport3D 验证集**（VLN 同分布 RGB-D）、**实机 D455 对齐深度集**（强制屏蔽 `depth == 0` 盲区与 `< 0.52 m` Min-Z 像素，有效评估域 $\Omega = \{i : d_i^* \in [0.52, 10.0]\text{ m}\}$）。
- **固定探针协议**：将 `depth_anything_v2_metric_hypersim_vits.pth` 的冻结 `DPTHead`（`max_depth=20.0`）作为固定解码器，分别将原始冻结 ViT Block 11 输出 $\mathbf{f}^{(11)}$ 与适配模块输出 $\mathbf{z}^{\text{out}}$ 替换接入第 11 层输入，并与原始无改造基线严格比对。

| 指标名称 | 数学定义 | 优化方向 | 经验验收门禁 `[Empirical Target / Gate]`（相对原始冻结 ViT 基线） |
|---|---|---|---:|
| **`AbsRel`** | $\frac{1}{\lvert\Omega\rvert}\sum_{i\in\Omega}\frac{\lvert\hat{d}_i - d_i^*\rvert}{d_i^*}$ | ↓ | **$\Delta\text{AbsRel} \le +0.015$**（含零初始化残差，目标 $\le +0.005$） |
| **`SqRel`** | $\frac{1}{\lvert\Omega\rvert}\sum_{i\in\Omega}\frac{(\hat{d}_i - d_i^*)^2}{d_i^*}$ | ↓ | **$\Delta\text{SqRel} \le +0.025$** |
| **`RMSE` / `RMSE_log`** | $\sqrt{\frac{1}{\lvert\Omega\rvert}\sum(\hat{d}_i - d_i^*)^2}$ / $\sqrt{\frac{1}{\lvert\Omega\rvert}\sum(\log\hat{d}_i - \log d_i^*)^2}$ | ↓ | **$\Delta\text{RMSE} \le +0.08\text{ m}$，$\Delta\text{RMSE}_{\log} \le +0.020$** |
| **`δ1 / δ2 / δ3`** | $\frac{1}{\lvert\Omega\rvert}\sum \mathbb{I}(\max(\hat{d}_i/d_i^*, d_i^*/\hat{d}_i) < 1.25^k)$ | ↑ | **$\Delta\delta_1 \ge -1.5\%$**，$\Delta\delta_2 \ge -0.5\%$，$\Delta\delta_3 \ge -0.2\%$ |
| **线性 `CKA`** | $\text{CKA}(\mathbf{f}^{(11)}, \mathbf{z}^{\text{out}})$（线性核居中格拉姆相似度） | ↑ | **`CKA >= 0.92`** |
| **余弦相似度 `CosSim`** | $\frac{1}{N_p}\sum_{p}\langle \mathbf{f}^{(11)}_p, \mathbf{z}^{\text{out}}_p\rangle / (\|\mathbf{f}^{(11)}_p\|_2\|\mathbf{z}^{\text{out}}_p\|_2)$ | ↑ | **`CosSim >= 0.95`** |

---

### 6.2 第二层：STEPP 行走风险分级能力指标（Walking Risk Grading Metrics）

- **测试基准**：**`WalkRisk-RGB v1` 留出测试集**（12 帧 SANPO test + 依 `docs/walkrisk_rgb_v1_zh.md:118-127` 扩充的独立地点人工复核测试集，含室内花盆与台阶边界）、**GrandTour 留出任务**、**RUGD / RELLIS-3D 语义测试集**。
- **强制掩码协议（对齐 `docs/walkrisk_rgb_v1_zh.md:40, 46`）**：所有离散分类及排序指标**严格仅在 `mask = (y_gt != 0)` 的有效像素/Patch 上计算**，绝不允许将 `void=0` 计入低风险。

| 指标分组 | 核心指标与数学定义 | 经验验收门禁 `[Empirical Target / Gate]` |
|---|---|---|
| **教师连续一致性** | `Spearman ρ`（单调秩相关） / `Pearson r`（线性相关，对比 `700×700` STEPP Teacher） | **`ρ >= 0.85`**，**`r >= 0.80`** |
| **高危检出与校准** | `AUROC` & `AUPRC`（分报 `high vs rest` 与 `mid+high vs low`，`AUPRC` 重点防范仅 ~1.76% `high` 类不平衡虚高） / 15-bin `ECE` | **`AUROC >= 0.88`**，**`AUPRC >= 0.70`**，**`ECE <= 0.06`** |
| **离散三分类精度** | `{low, mid, high}` 宏平均 **`Macro-F1`** / **`mIoU`** / 高危召回率 **`R_high`** | **`Macro-F1 >= 0.72`**，**`mIoU >= 0.60`**，**`R_high >= 0.80`** |
| **安全红线指标** | **`FSR`（False-Safe Rate，实际高危被误判为安全低危）**：$\frac{N(\hat{c}=\text{low} \land c_{\text{gt}}=\text{high})}{N(c_{\text{gt}}=\text{high})}$ | **`FSR <= 0.08`（8%）**（且较纯 RGB 消融组下降 $\ge 35\%$） |

---

### 6.3 第三层：最终导航与避障能力指标（Navigation & Obstacle Avoidance Metrics）

`[Code-Verified]` 核验 `internnav/env/utils/internutopia_extension/metrics/vln_pe_metrics.py:87-118`、`internnav/evaluator/utils/result_logger.py:313-322` 与 `internnav/habitat_extensions/vln/habitat_vln_evaluator.py:102, 189-237` 可知，现有 `result.json` 仅导出 `SR, SPL, NE, OS, TL, FR, StR`，Habitat 虽配置了 `CollisionsMeasurementConfig` 却未写入 `progress.json`。工程上需在保留原有指标的基础上**强制补齐避障安全性与实机稳定性指标**：

| 指标分组 | 指标符号与数据来源 | 优化方向 | 经验验收门禁 `[Empirical Target / Gate]`（对比无 STEPP 的 DualVLN 基线） |
|---|---|---|---|
| **任务完成度**（复用 `VLNPEMetrics`） | **`SR`** ($\text{NE}<3.0\text{ m}$), **`SPL`**, **`NE`**, **`OS`**, **`TL`**, **`nDTW`** | `SR/SPL/OS↑`, `NE↓` | **`ΔSR >= 0`**（复杂障碍区 **`>= +3%`**）；`ΔSPL >= -0.02`；`ΔNE <= +0.10 m` |
| **动力学稳定性**（复用 `DoneChecker`） | **`FR`**（摔倒率：`pitch>35°/roll>15°/z<0.5`）& **`StR`**（卡死率：`0.2m/2500iter`） | ↓ | 物理仿真/实机 **`FR` 与 `StR` 下降 $\ge 20\%$** |
| **新增避障安全性（必需）** | **`CR_ep` & `CR_step`**：回合/步级碰撞率（来源：Habitat `info["collisions"]["count"]` 或 Isaac Sim `VlnMoveByFlashCollisionController` 拦截次数 / 物理接触盒） | ↓ | **`CR_ep` 较基线下降 $\ge 30\%$**（物理碰撞次数 $\downarrow \ge 35\%$） |
| **新增空间净空（必需）** | **`MinClearance`**：沿轨迹到真值障碍物点云最小欧氏距离的均值与第 5 百分位 $d_{\min, 5\%}$ | ↑ | **$d_{\min, 5\%}$ 较基线提升 $\ge +0.08\text{ m}$** |
| **新增风险暴露（必需）** | **`REI`（Risk-Exposure Integral）**：$\frac{1}{L}\int_0^T R_{\text{gt}}(\mathbf{p}(t))\,\|\dot{\mathbf{p}}(t)\|\,dt$ | ↓ | **`REI` 较基线下降 $\ge 25\%$** |
| **实机部署性能（Go2 / Bunker）** | **`IER`（人工接管/急停率）** & **`P95 RTT`**（`http_internvla_client.py:71` 端到端规划时延） | ↓ | **`P95 RTT <= 250 ms`**（服务端 `<= 150 ms`），**`0` 次 `0.5s` 看门狗急停**，`IER` 显著下降 |

---

### 6.4 消融实验矩阵与工程改造文件级清单

#### 消融实验设计矩阵（控制变量法逐一验证 R1–R4 核心假设）

| 编号 | 模型/分辨率配置 | 后接模块形态 | 深度保留与增强损失 | 下游接口 | 核心验证科学问题 |
|---|---|---|---|---|---|
| **E0** | DualVLN 基线 (`224×224`) | 无（原版 `rgb_model`） | 无（且默认微调 ViT） | 算术平均 32 轨迹 | 现网基准参照 |
| **E1** | 冻结 ViT + `M-1Layer` (`448×336`) | 单隐层 MLP (`384→512→384/4`) | $\mathcal{L}_{\text{risk}} + \mathcal{L}_{\text{depth}}$ | Path A1 + Path B | 验证 STEPP 7 层对称瓶颈相对单隐层 MLP 的异常检出增益 |
| **E2** | 冻结 ViT + `WalkRiskAdapterMLP` (无 DepthCue) | STEPP-AE 7 隐层（无 `DepthCueMLP`） | $\mathcal{L}_{\text{risk}} + \mathcal{L}_{\text{cka}} + \mathcal{L}_{\text{ae-safe}}$ | Path A1 + Path B | **验证 R2 深度保留损失失效后 `AbsRel/δ1` 退化幅度** |
| **E3** | 冻结 ViT + `WalkRiskAdapterMLP` (无 `L_geom`) | 含 `DepthCueMLP` 但无 $\mathcal{L}_{\text{geom-hazard}}$ | + $\mathcal{L}_{\text{depth}} + \mathcal{L}_{\text{ortho}} + \mathcal{L}_{\text{pres}}$ | Path A1 + Path B | 验证 $\mathcal{L}_{\text{depth}}$ 对深度指标的无损守护 |
| **E4** | **主方案 Branch B** (`448×336` 或 `644×476`) | **完整 `WalkRiskAdapterMLP`** | 完整 6 项 $\mathcal{L}_{\text{Stage1}}$（软正交） | Path A1+A2+A3 + Path B | **验证深度增强 Risk 对白色花盆/台阶 `FSR` 的压降收益** |
| **E5** | **主方案 Branch A1** (`700×700` Letterbox) | 完整 `WalkRiskAdapterMLP` | 完整 6 项 $\mathcal{L}_{\text{Stage1}}$ | Path A1+A2+A3 + Path B | 与 E4 对比完成 **R3 分支 A/B 定量门禁裁决** |
| **E6** | Branch B + **硬正交投影** ($\mathbf{I}-V_rV_r^\top$) | 完整 `WalkRiskAdapterMLP` | 替换 $\mathcal{L}_{\text{ortho}}$ 为硬代数正交投影 | Path A1+A2+A3 + Path B | 对比软/硬子空间隔离对深度零损失与风险精度的权衡 |
| **E7** | Branch B + **形态 B+C (`DWConv3×3 + [2,5,8,11]`)** | 轻量化扩展头 | 完整 6 项 $\mathcal{L}_{\text{Stage1}}$ | Path A1+A2+A3 + Path B | 验证放宽纯 MLP 后细小障碍 `AUPRC` 边际上限 |

#### 工程实施文件级改造路线图（仅供后续开发阶段按表实施，当前严格不触碰代码）

1. **`internnav/model/basemodel/internvla_n1/walk_risk_adapter.py`**（新增模块）：实现 `DepthCueMLP`、`STEPPStudentAutoencoderMLP`、`WalkRiskAdapterMLP`、`RiskSummaryProjector`、`RiskZeroFiLM` 与有效 ROI 掩码池化算子。
2. **`internnav/model/basemodel/internvla_n1/internvla_n1_arch.py`**：扩展 `build_depthanythingv2(keep_depth_head)`；在 `InternVLAN1MetaModel` 挂载新模块并重写 `.train()` 锁死 `rgb_model.eval()` 与 `depth_oracle_head.eval()`。
3. **`internnav/model/basemodel/internvla_n1/internvla_n1.py`**：`forward()` 内对 `rgb_model` 施加 `torch.no_grad()`；实现非对称双帧分支（A1/B）预处理与有效 ROI 掩码池化，接入 Path A1/A2/A3（含 CFG `delta_t_risk` 无条件半批置零与 `.repeat_interleave(32, dim=0)`），并暴露 `risk_map` 与 `depth_proxy` 给推理端。
4. **`internnav/model/basemodel/internvla_n1/{nextdit_crossattn_traj.py,nextdit_traj.py}`**：扩展 `NextDiTCrossAttn.forward(self, x, timestep, z_latents, delta_t_risk=None, **kwargs)`（`nextdit_crossattn_traj.py:86-95`）与 `LuminaNextDiT2DModel.forward(..., delta_t_risk=None, ...)`（`nextdit_traj.py:299-324`），在第 323 行后向 `temb` 加性注入 `delta_t_risk`。
5. **`internnav/trainer/internvla_n1_trainer.py`**：修改 `set_model()` 从 `modules` 移除 `'rgb_model'`，支持 Stage 1 仅训 `walk_risk_adapter` 与 Stage 2 差异化学习率联合训练。
6. **`internnav/utils/geometry_resize.py` & `internnav/model/utils/vln_utils.py`**：实现 `Isotropic Letterbox` / 整除-14 等比缩放、$K' = S_{\text{edge}} K$ 矩阵变换；在 `traj_to_actions()`（`vln_utils.py:129-131`）内基于集成后的 `[32, 33, 2]` `all_trajectory`、标定外参 ${}^{c}T_{b}$ 与局部法向底盘包络实现 Path B Best-of-32 轨迹反投影重排序及 `len == 33` 末点安全补齐。
7. **`internnav/agent/{internvla_n1_agent_realworld.py,internvla_n1_agent.py}`**：分别替换 `internvla_n1_agent_realworld.py:249-266` 与 `internvla_n1_agent.py:201-226` 中硬编码的 `.resize((224, 224))`，统一接入分支 A1（`700×700` Letterbox）或分支 B（`448×336`）预处理，并向 `step_s1` / `s1_step_latent` 传入 `K'` 与 `valid_patch_mask`。
8. **`deploy/go2/realsense_publisher.py` & `scripts/realworld/{http_internvla_client.py,http_internvla_server.py,controllers.py}`**：客户端增加 `/camera/camera/color/camera_info` 订阅并随请求上传实时 `K`；服务端同步 `K'` 与 `risk_speed_scale`；`Mpc_controller` 消费安全速度缩放。
9. **`internnav/env/utils/internutopia_extension/{metrics/vln_pe_metrics.py,controllers/vln_move_by_flash_with_collision_controller.py}` & `internnav/evaluator/utils/result_logger.py` & `internnav/habitat_extensions/vln/habitat_vln_evaluator.py`**：新增 `CR_ep`, `CR_step`, `MinClearance`, `REI` 统计与 JSON 聚合；并修复 `VlnMoveByFlashCollisionController`（`103, 148` 行 `get_map_info` 签名不匹配问题）且在 `get_obs()`（`181, 200-203` 行）新增碰撞计数回传字段以供 `VLNPEMetrics` 采集 `CR`。

---

## 7. Isaac Sim VLN-PE 仿真验证方案讨论（仅作方案讨论，不执行仿真）

> **环境约束边界声明**：由于 Apple Silicon / macOS 平台缺乏 NVIDIA Omniverse / RTX GPU 运行环境，**无法在本机部署或执行 NVIDIA Isaac Sim 仿真**。本节仅面向未来 Linux x86_64 + RTX 工作站上的实验验证提供可执行的仿真方案设计，不修改仓库任何文件，亦不执行仿真。

### 7.1 环境约束与仓库现有 Isaac Sim VLN-PE 挂接点

`[Code-Verified]` 基于 `scripts/eval/configs/h1_internvla_n1_async_cfg.py`、`internnav/configs/evaluator/vln_default_config.py`、`internnav/agent/internvla_n1_agent.py` 及 `README.md:3-13`，未来在 Linux 工作站复现与消融验证时可直接挂接以下已有组件：

1. **观测相机与预处理统一 Hook**：H1 仿真配置 `pano_camera_0`（`torso_link/h1_1_25_down_30`, `640×480`, `hfov=79`）与实机 D455 默认配置高度一致。在 `InternVLAN1Agent._step`（`internvla_n1_agent.py:200-226`）中将当前的 `224×224` 硬编码替换为与实机完全相同的分支 A1（`700×700` Letterbox）或分支 B（`448×336`）预处理，即可实现端到端一致性检验。
2. **双运动学控制器的互补评测角色**：
   - **Flash 碰撞拦截模式（`robot_flash=True, flash_collision=True`）**：启用 `VlnMoveByFlashCollisionController`（`internnav/env/utils/internutopia_extension/controllers/vln_move_by_flash_with_collision_controller.py:15-203`）。现行配置 `h1_internvla_n1_async_cfg.py:68` 默认将其设为 **`False`**（忽略碰撞）；评测避障能力时须设为 **`True`**，使控制器基于 `topdown_camera_500` 深度栅格在碰撞前触发 `check_collision` 拦截。**需注意的代码改造前置条件**：现行代码第 148 行调用 `get_map_info(..., dilation_iterations=2)` 存在签名不匹配（第 103 行未定义该参数），且第 181 行撞击拦截仅 `print` 日志而未在 `get_obs()`（200–203 行）返回碰撞计数；后续落地 `CR` 指标须同步在 `get_obs()` 暴露碰撞计数器并由 `VLNPEMetrics` 累加。
   - **物理全身控制模式（`robot_flash=False`）**：切换至 `VlnMoveBySpeedController`（加载 `h1_loco_jit_policy.pt`，`physics_dt=1/200`）驱动双足行走。该模式能真实暴露“踩踏低矮门槛/下楼梯失稳导致的摔倒（`FR`）”与“顶撞家具后的卡死（`StR`）”，是验证**深度+STEPP 风险协同防摔倒**的关键测试场。
3. **动态障碍物测试场扩展（对齐 `README.md:9` To-Do）**：针对仓库规划的 `Build new Isaac Sim playground, with moving obstacles`，在 Omniverse 场景中通过脚本注入沿走廊穿行的动态行人 / 移动小车，在每 5 步刷新一次的系统 2 异步间隙内，专门考验高频 Sys1（3–10 Hz）依靠 `cur_image` 风险输出及时偏航避让的能力。

---

### 7.2 面向 STEPP + 深度协同的五类合成危险场景设计

为清晰剥离“高分辨率特征”、“Depth Anything 深度保留”与“STEPP 语义异常判别”各自的净贡献，建议在 Isaac Sim VLN-PE 评测集内构造以下五类对照子场景：

| 场景编号与类别 | 场景视觉与几何特征 | 旧版 Sys1 (`224×224`) 或纯几何方案为何失效 | 本方案预期增益机理 |
|---|---|---|---|
| **S1. 低矮杂物与同色地面障碍** | 3–12 cm 高门槛、散落线缆、与地面同色之白色花盆/纸箱 | `224×224` 丢失细小目标；纯 RGB 难区分平面地毯花纹与凸起矮障碍 | 高分输入（`448×336` / `700×700`）+ `DepthCueMLP` 梯度响应显著降低 `FSR` 与 `CR` |
| **S2. 向下台阶与负障碍（Drop-off）** | 下行楼梯口、与下方路面同色的平台悬空边缘 | 纯前视 RGB 缺乏深度变化约束时易直接沿平坦视觉纹理踏空触发 `FR` | 保留 Hypersim 度量深度子空间后，纵向负梯度 $\nabla_y \hat{d}_p$ 与 $\mathcal{L}_{\text{geom-hazard}}$ 触发强抑制 |
| **S3. 视觉陷阱与湿滑/反光材质** | 高反光大理石镜面、深色绒毛垫、水洼贴图（零几何高度差） | 2D LiDAR 与纯深度图将其视作绝对平地，基于纯几何的碰撞检查彻底失效 | STEPP 语义异常重构误差 $e_p$ 独立将视觉异常区标定为 `mid/high` 风险，实现语义+几何互补 |
| **S4. 狭窄门框与双侧突出家具** | 宽 0.8–1.1 m 通道两侧摆放桌椅或半开柜门 | 非等比压缩破坏门框横向宽度比例；粗暴高阈值易导致频繁卡死 `StR` | 各向同性预处理（$K'$ 无畸变）+ Path B 连续风险积分重排序实现平滑居中穿行 |
| **S5. 动态障碍穿行（Playground）** | 行人或移动载具以 0.5–1.0 m/s 横穿前向走廊 | S2（Qwen2.5-VL）刷新延迟高，无法响应秒级突现障碍 | 轻量化分支 B 维持 `< 150 ms` Sys1 推演，由 Path A2/A3 + Path B 实时重规划避让 |

---

### 7.3 Sim-to-Real 迁移鸿沟与部署校准管控

在将 Linux 工作站的 Isaac Sim 验证结论外推至 Unitree Go2 与 AgileX Bunker 实机部署时，必须显式管控四类关键 Sim-to-Real 差异：
1. **相机安装高度与下倾俯仰角差异**：Isaac Sim H1 相机挂设于 `torso_link/h1_1_25_down_30`（约 `1.25 m` 高、下倾 `30°`），而 Go2 机载 D455 高度仅 `0.35–0.45 m`、Bunker 支架约 `0.5–1.0 m`，近场地面透视压缩与像素占比差异显著。因此 Stage 1 蒸馏必须混入低机位 `GrandTour`（四足）与实机 `WalkRisk-RGB` 样本，避免模型过拟合 H1 高机位透视。
2. **理想针孔深度 vs D455 Min-Z 盲区与立体噪声**：Isaac Sim 渲染深度近至 `0.01 m` 依然无噪，而实机 D455 在 `< 0.52 m` 出现 `depth == 0` 盲区。**严禁在任何实机风险判别路径中将“真值深度必须非零”设为前置依赖**——这正是本方案坚持以冻结 RGB `DepthAnythingV2` 隐含单目深度先验为主干、实机 D455 深度仅作有效掩码补强的根本工程意义。
3. **动态步态抖动与全局快门同步**：H1 双足震荡与 Go2 步态高频抖动依赖 D455 全局快门与 Go2 AI 稳态模式抗模糊，并在 `http_internvla_client.py` 维持 `ApproximateTimeSynchronizer(slop=0.1)` 与 `max_data_age` 时间戳门控。
4. **运动学执行差异校验**：Isaac Sim Flash 模式为离散瞬移（`0.25 m / 15°`），而实机 Bunker 运行连续轨线跟踪 `Mpc_controller`（`v_max=0.4 m/s, w_max=0.4 rad/s`）。因此在仿真评测 `traj_to_actions` 离散步的同时，建议离线提取每步原始 `[33, 2]` 连续输出轨迹，在仿真局部占用栅格中做一次前向 MPC 动力学可行性与净空复算，以无缝对齐实机闭环表现。
