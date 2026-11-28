# WalkRisk-RGB v1 室内外步行区域风险数据集

杭州持久盘上的数据集根目录为 `/root/rivermind-data/WalkRisk-RGB`。从 `rgb/` 找原图，从 `annotations.json` 找该图的区域和预测等级，从 `risk_maps/overlays/` 看预测落在哪些像素上。SAM ViT-B 负责分区，本地 Qwen3.5-9B 结合画面与底盘描述评级，颜色在评级完成后生成。所有预测均为伪标签，当前发布的底盘条件是在人行区域行驶的小型轮式机器人。Go2 提供相机输出规格，轮式底盘提供可通行性判据。若改为评价四足 Go2 跨台阶的能力，应另设底盘条件，并做独立人工验证。

## 数据与划分

| 来源 | 本次选用 | 划分 |
|---|---|---|
| InternNav 随附的实景办公室样例 | 同一地点的两条路线各 36 张前视 RGB，原文件为 JPEG。排除下视帧 | 72 张 train |
| Google SANPO-Real v0 | 四次真实步行的头戴相机左目，各 12 张 PNG，覆盖乡村、公园、郊区路口和城市路口 | 官方 train 中 36 张，官方 test 中 12 张 |

共 120 帧，108 张 train、12 张 test。test 只覆盖一个室外 session。目前缺少独立室内测试地点和验证集。RxR 导航回放单例继续独立留出。原始来源、文件名、SHA-256 和划分保存在 `sources/` 和 `bundle/frames.jsonl`。SANPO 的对象 generation、尺寸和 MD5 用于校验镜像，已发布批次经官方 GCS 取回并校验。项目中的 `fetch_sanpo_walks` 支持 `--mirror-base`。办公室素材的来源是项目随附的 `assets/realworld_sample_data.tar.gz`，对外再发布时应另行核对该素材的授权。[SANPO 数据与许可](https://google-research-datasets.github.io/sanpo_dataset/)

## 从原图到相机输入

项目推荐 D455，兼容 D435/D435i。D455 厂商列出的 RGB 上限为 1280×800、30 fps，标称彩色视野为 90°×65°。Go2 启动脚本沿用发布器默认参数，Bunker 也复用这个发布器，所以两个部署入口都采用 640×480。当前数据的 69°×42° 裁切是较窄的 D435 系列参考视野。正式对齐已安装 D455 时，应使用该设备在所选彩色流上发布的 `/camera/camera/color/camera_info` 内参。
[D455 产品规格](https://www.realsenseai.com/depth-camera-d455/)

1. **保留原图。** `rgb/<frame_id>.jpg` 或 `.png` 保存原始文件字节，`rgb-index.jsonl` 记录路径和 SHA-256。所有裁切、补边和编号均写入派生目录。
2. **选视野并做 SAM 分区。** 以 D435/D435i 彩色相机标称水平 69°、垂直 42° 为参考。SANPO 利用各路线的已矫正相机内参裁切，实测内容区域水平 68.981°–69.014°、垂直 41.978°–42.009°。办公室图缺少可靠内参，只能按画幅近似，`achieved_fov_deg` 留空。SAM 阶段在最长边 640 的等比例视图运行 32×32 点阵，解决掩码重叠并去除小碎片，生成 16 位互斥区域 ID 图。[RealSense D400 系列官方规格](https://www.realsenseai.com/wp-content/uploads/2025/09/Intel-RealSense-D400-Series-Datasheet-October-2025.pdf)
3. **按部署规格对齐。** 项目的 `deploy/go2/realsense_publisher.py` 将宽、高和帧率默认设为 640、480、30，`deploy/Readme_zh.md` 记录了相同配置。离线样本以原图重新裁切并等比例缩放到 640×480 画布，其中空白部分补黑。区域 ID 图使用同一变换和最近邻插值，补边值为 0。30 fps 是设备发布速率，本数据集为抽样静帧。相同分辨率并不能恢复缺失的相机内参、安装高度、畸变和真实深度。
4. **给模型看编号。** 每个非零区域保存帧内 ID 和几何标识 `mask_uid`。每次请求用一张 640×480 彩色图，带最多 8 个区域的中性编号与轮廓。局部分组可放大以保留细节，因此其有效视野还会小于整帧。图像从原图重绘。同一帧的指派可跨多个请求，以 `custom_id` 和区域 UID 映射回整帧。`realsense/frames.jsonl` 与 `jobs.jsonl` 保存各自的裁切、缩放和补边量。

SAM 已生成 4,323 个非零区域、595 个分组。室内 1,876 区，室外 2,447 区。原 SAM 内容图上的像素覆盖率分别为 87.48% 和 61.81%。`validation.json` 记录该阶段的 1,197 项文件摘要核验与区域几何检查。室外约 38.19% 的内容像素未获 SAM 区域，训练时和 640×480 新增的补边一起屏蔽。

## 模型实际输入、回复与 JSON

每组只有一张编号图。提示词中的 `{n1}` 是图中**本组要评价的区域数**。`{domain}` 分别填“室内”或“室外”，`{robot}` 填清单里的轮式底盘条件。`{region_index}` 和 `{region_risk}` 是给模型看的格式示意。默认提示词如下，实际使用的全文也存放在 `annotations.json` 的 `protocol.prompt_template` 中。

```text
本数据集用于评估室外自动导航任务的行走风险等级。本图来自{domain}步行场景，图中有{n1}个编号区域。请用red-yellow-blue分别代表high-mid-low risk。务必以"{region_index}:{region_risk}"的形式返回你对每块区域的风险评级。你的输出格式必须严格为"{region_index}:{region_risk}-{region_index}:{region_risk}-...-{region_index}:{region_risk}"，每一个标点都会用于正则化提取内容。按编号从1到{n1}依次输出，不加空格、解释或句号。底盘约束：{robot}
```

例如某一组有三个区域，合法的完整回复可以是 `1:red-2:blue-3:yellow`。每个本地编号恰好出现一次，使用 ASCII 冒号和连字符。vLLM 接收图像和提示词，默认温度 0、关闭 thinking，并用正则约束解码。客户端再用正则校验整段输出，检查是否重号、缺号或多号，按编号而非位置回填。每组完成后原子更新同一份 `annotations.json`，其中 `chunks[custom_id].raw` 保存原始回复。失败会留下原因和尝试次数，重启后跳过已成功组。

查询某张图时，用 `files["rgb/<frame_id>.jpg"].regions` 或对应的 PNG 路径。这里的键是**整帧区域号**，示例形如 `{"8":"high","13":"low","20":"mid"}`。整帧 ID 8 在某个请求中可能显示为 1，所以不可直接把回复中的编号当成整帧 ID。`files` 也写明原文件名、源数据集及 split、对齐图路径和摘要。

| 含义 | 回复颜色 | `regions` 值 | 类别 ID 图 | 精确风险色图 |
|---|---|---|---:|---|
| 未被分割的像素、补边 | 不请求 | 无区域键 | 0 | RGBA (0, 0, 0, 0) |
| 低风险 | blue | `low` | 1 | 蓝 #0000FF |
| 中风险 | yellow | `mid` | 2 | 黄 #FFFF00 |
| 高风险 | red | `high` | 3 | 红 #FF0000 |
| 已分割、仍待回答或失败 | 尚无有效回复 | `null` | 完整后才发布图 | 完整后才发布图 |

**0 代表未评估，不能用于监督“低风险”。** 底盘描述中把未实测的净空和危险属性记为未知，当前三色输出无法表达模型不确定度。即使格式完全正确，单目图也可能遗漏落差、反光地面、细小障碍或行人运动。抽样人工复核时应独立记录“画面证据不足”，按地点报告危险漏判和应复核比例。

## 目录和复现

| 根目录相对路径 | 用途 |
|---|---|
| `rgb/`、`rgb-index.jsonl`、`sources/` | 原图、逐图索引与来源清单 |
| `bundle/frames.jsonl`、`bundle/pending.jsonl`、`bundle/region_map/`、`bundle/masks/` | 初始 SAM 区域、几何来源和分组 |
| `realsense/{rgb,region_map,jobs}/`、`realsense/manifest.json` | 对齐到 640×480 的 RGB、整数区域图、实际送 Qwen 的编号图和摘要 |
| `annotations.json` | 单一进度文件。包括模型、协议、原图路径到区域等级的映射、原回复和重试信息 |
| `risk_maps/{class_ids,colors,overlays}/`、`risk_maps/legend.json`、`risk_maps/index.jsonl` | 训练用单通道类别 ID、精确 RGBA 色图、RGB 叠图、图例和逐帧索引 |
| `vllm/bin/uv`、`vllm/.venv/`、`vllm/models/Qwen3.5-9B/`、`vllm/start.sh`、`vllm/logs/` | uv、独立运行环境、模型权重、启动脚本和日志 |
| `scripts/`、`validation.json`、`preview.jpg`、`legacy/` | 已部署数据转换脚本、原 SAM 验收记录与预览、上一协议的请求和色卡归档 |

下面命令复用已部署环境和权重。先进入项目。对于当前已经准备好的数据，重新执行第一条 Python 命令会核对传感器视图的摘要。

```bash
cd /root/rivermind-data/InternNav-RL
data=/root/rivermind-data/WalkRisk-RGB
sensor_python=/root/rivermind-data/venvs/dualvln-memory/bin/python
label_python="$data/vllm/.venv/bin/python"
"$sensor_python" -m scripts.dataset_converters.walkrisk_sensor_views --root "$data"
```

服务仅绑定本机。如果 `/v1/models` 已列出 `Qwen3.5-9B`，可直接继续标注。服务未运行时，用下面的启动脚本在单独终端启动，等待健康检查通过。

```bash
bash /root/rivermind-data/WalkRisk-RGB/vllm/start.sh
```

回到上面定义了 `data`、`sensor_python` 和 `label_python` 的终端。首次可只处理一组，再执行完整批次。已完成的分组会跳过，`--limit 1` 的单位是一组。

```bash
curl --noproxy '*' --fail --silent http://127.0.0.1:8000/v1/models
revision=$(sha256sum "$data/vllm/models/Qwen3.5-9B/model.safetensors.index.json" | cut -d ' ' -f 1)
"$label_python" "$data/scripts/walkrisk_qwen.py" init --root "$data" --model-revision "$revision"
"$label_python" "$data/scripts/walkrisk_qwen.py" run --root "$data" --model-revision "$revision" --limit 1
"$label_python" "$data/scripts/walkrisk_qwen.py" run --root "$data" --model-revision "$revision" --workers 8
"$sensor_python" "$data/scripts/walkrisk_color_maps.py" --root "$data"
```

`revision` 是本地已核验权重分片索引的 SHA-256。恢复时要沿用原模型别名、相同摘要、提示词、endpoint 和输出协议。查看 `annotations.json` 的 `progress` 可区分已通过的分组、失败分组、已填区域、完整帧。完整色图只在所有分组有效后发布，已有结果若内容不同，渲染脚本会提示选另一个 `--output`。

### 重建 SAM

复用两份现有清单和 SAM ViT-B 权重。如需对照原始构建，在新目录运行，保留原实验的底盘描述和参数。

```bash
cd /root/rivermind-data/InternNav-RL
data=/root/rivermind-data/WalkRisk-RGB
sam_python=/root/rivermind-data/venvs/dualvln-memory/bin/python
robot=$("$sam_python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["robot"])' "$data/bundle/bundle.json")
"$sam_python" -m scripts.dataset_converters.prepare_sam_risk \
  --manifest "$data/sources/office-72/manifest.jsonl" --manifest "$data/sources/outdoor-input/manifest.jsonl" \
  --checkpoint /root/rivermind-data/models/sam-vit-base --output "$data/rebuild/bundle" \
  --target-hfov-deg 69 --target-vfov-deg 42 --max-side 640 --points-per-side 32 --robot "$robot"
```

仓库另有 `select_internnav_walks` 办公室取帧器、`fetch_sanpo_walks` 户外选样器。用 `--plan` 可看已锁定的 48 帧，`--expanded --plan` 可看 8 路线 96 帧的备选。新增地点时为新批次保存 `id,dataset,domain,group,split,rgb,source` 清单，按采集组划分后再取帧。涉及新数据下载时先确认批次与许可。

## 本批真实标注与抽检

本地 Qwen3.5-9B 实际完成 595 组请求，回填 120 帧的 4,323 个非零区域。每组仅请求一次。独立校验逐组重放原始回复，检查源文件摘要，并重算所有 36,864,000 个像素的分类和着色，结果与导出文件一致。扣除补边后，室内有效画面有 87.55% 的像素获得区域评分，室外为 61.81%，总体为 77.27%。复核记录见数据根目录的 `annotation-validation.json`。

| 场景 | 图像 | 低（蓝） | 中（黄） | 高（红） |
|---|---:|---:|---:|---:|
| 室内 | 72 | 1,137 | 692 | 47 |
| 室外 | 48 | 1,819 | 599 | 29 |
| 总计 | 120 | 2,956 | 1,291 | 76 |

在室内帧 `internnav-office-r1-0000`，第 3 组局部编号 7 对应整帧区域 25，画面中是白色落地花盆。模型回复 `7:blue`，同一帧 29 个区域均被评为低风险。花盆本体占据轮式底盘的通行空间，应列入人工复核。三选一输出没有“不确定”项，JSON 中的低风险也可能是误判。后续应在独立地点以人工标注统计实际障碍被评为 low 的比例，再将等级用于训练或部署决策。

## 建议的下一批样本

下面是扩充建议。本版实际纳入的素材以“数据与划分”表为准。建议优先增加独立地点与相机高度，先按地点分训练、验证、测试，再按时间或移动距离稀疏取帧。可从每条路线每 2–5 秒取一帧起步，删除近重复。在路口、台阶、门槛、狭窄通道前后补取不同距离的视角，并保留平坦地面作为对照。人工风险验收集应包含独立室内和室外地点。

| 数据源 | 适用场景与建议选法 | 发布条件与官方来源 |
|---|---|---|
| SANPO-Real | 扩展室外公园、城市路口和步道。补选未出现的 session。低机位可优先胸前左目。按 camera/session 记录内参，双目同一时刻只取一侧 | CC BY 4.0。保留署名、许可和裁切/标注修改记录。[官方数据说明](https://google-research-datasets.github.io/sanpo_dataset/) · [许可](https://creativecommons.org/licenses/by/4.0/) |
| EgoWalk | 补不同天气与地点的室内外胸前步行视角。优先已提取、模糊人脸的 `trajectories`，按轨迹分组并核对场所防止重复。原始 SVO 仅在确需另行提取时考虑 | 作者的 `trajectories` 数据卡列 MIT。保留随附版权和许可。原始录制另有访问与隐私条件。[官方轨迹数据](https://huggingface.co/datasets/EgoWalk/trajectories) · [原始录制条款](https://huggingface.co/datasets/EgoWalk/raw-recordings) |
| OpenLORIS-Scene | 优先本地相机域验证。机器人上约 1 m 高的 RealSense D435i 适合观察走廊、办公室、咖啡厅、市场等环境，选择彩色流及对应标定，按场所整组留出 | CC BY-ND 4.0。作者明确要求分发衍生数据集先联系授权，可先用于内部对照。官方有百度网盘入口。[相机与场景](https://lifelong-robotic-vision.github.io/dataset/scene) · [发布条款](https://github.com/lifelong-robotic-vision/OpenLORIS-Scene/blob/master/download.md) |
| ADVIO | 补充楼梯、扶梯、电梯、地铁口等较少见的危险边界。优先 iPhone 正常彩色视角并校正竖屏方向。按建筑/场所留出。Tango 鱼眼需要单独处理才适合作为前视输入 | CC BY-NC 4.0，保留署名，只用于非商业范围。单列来源和用途。官网按序列提供下载。[作者文档、场景表与许可](https://github.com/AaltoVision/ADVIO) |
