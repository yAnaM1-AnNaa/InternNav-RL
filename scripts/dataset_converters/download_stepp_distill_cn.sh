#!/usr/bin/env bash
# ==============================================================================
# Dual VLN Sys1 x STEPP 蒸馏数据集与教师权重一键下载脚本（Linux + 中国内地网络专版）
#
# 默认下载根目录: /root/rivermind-data/dataset
# 核心特性:
#   1. 全程走国内高速镜像:
#      - Hugging Face -> https://hf-mirror.com
#      - PyPI         -> 清华 TUNA / 阿里云镜像自动切换
#      - GitHub       -> 多路国内加速源 + 官方直连自动回退
#   2. 系统盘零占用保护:
#      强制将 HF_HOME / PIP_CACHE_DIR / TMPDIR 全部重定向到 /root/rivermind-data/dataset 下，
#      彻底杜绝趋动云 / AutoDL / 阿里云容器 20~30GB 系统盘爆满问题。
#   3. 严格控制体积（总计约 65~75 GB，免一切邮件审批）:
#      - [权重] STEPP 官方权重 (all_data.pth / richmond_forest.pth) + 原版 dinov2_vits14 (~95 MB)
#      - [源 1] GrandTour 精选 Mission 前视 RGB-D + 标定 + 位姿（自动过滤雷达/点云，上限默认 42 GB）
#      - [源 2] NYU-Depth V2 室内度量深度分片（默认前 8 个训练分片 + 验证集，约 24 GB / ~3.2万对）
#      - [源 3] RUGD 户外越野可通行性数据集（RGB + 像素级地形语义，约 5.7 GB）
#      - [本地复用] 自动探测并软链 /root/rivermind-data 下已有的 WalkRisk-RGB 与 InternData-N1
#   4. 原生支持断点续传: 中途断网或 Ctrl+C 后再次运行同一命令即可无缝续传。
#
# 用法:
#   bash download_stepp_distill_cn.sh
#   # 可选环境变量覆盖:
#   DATASET_ROOT=/root/rivermind-data/dataset GRANDTOUR_MAX_GB=42 NYU_TRAIN_SHARDS=8 bash download_stepp_distill_cn.sh
# ==============================================================================

set -Eeuo pipefail

# ----------------------------- 1. 路径与参数配置 -----------------------------
export DATASET_ROOT="${DATASET_ROOT:-/root/rivermind-data/dataset}"
export DATA_PARENT="$(dirname "${DATASET_ROOT}")"

# 容量控制参数（可按需通过环境变量调整）
export GRANDTOUR_MAX_GB="${GRANDTOUR_MAX_GB:-42}"          # GrandTour 前视相机+位姿下载体积上限 (GB)
export GRANDTOUR_MAX_MISSIONS="${GRANDTOUR_MAX_MISSIONS:-12}" # 最多挑选多少个 Mission
export NYU_TRAIN_SHARDS="${NYU_TRAIN_SHARDS:-8}"           # NYUv2 训练分片数 (共12片，8片约24GB/~3.2万帧，设12则下全量35GB)
export HF_WORKERS="${HF_WORKERS:-4}"                       # hf-mirror 并发线程数（4~6 最稳，过高易触发 CDN 限流）

# 国内镜像源配置
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HUB_DOWNLOAD_TIMEOUT=60
export HF_HUB_ETAG_TIMEOUT=30

# 将所有缓存与临时文件锁死在数据盘内，保护容器根分区 (/)
mkdir -p "${DATASET_ROOT}"/{.hf_cache,.pip_cache,.tmp,weights,grand_tour_subset,nyu_depth_v2,rugd,local_reused,logs}
export HF_HOME="${DATASET_ROOT}/.hf_cache"
export HUGGINGFACE_HUB_CACHE="${DATASET_ROOT}/.hf_cache/hub"
export PIP_CACHE_DIR="${DATASET_ROOT}/.pip_cache"
export TMPDIR="${DATASET_ROOT}/.tmp"

LOG_FILE="${DATASET_ROOT}/logs/download_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${LOG_FILE}") 2>&1

log_info()  { printf "\033[1;34m[INFO  %s]\033[0m %s\n" "$(date '+%H:%M:%S')" "$*"; }
log_ok()    { printf "\033[1;32m[OK    %s]\033[0m %s\n" "$(date '+%H:%M:%S')" "$*"; }
log_warn()  { printf "\033[1;33m[WARN  %s]\033[0m %s\n" "$(date '+%H:%M:%S')" "$*"; }
log_err()   { printf "\033[1;31m[ERROR %s]\033[0m %s\n" "$(date '+%H:%M:%S')" "$*"; }

log_info "============================================================"
log_info "目标下载根目录 : ${DATASET_ROOT}"
log_info "HuggingFace 源 : ${HF_ENDPOINT}"
log_info "GrandTour 上限 : ${GRANDTOUR_MAX_GB} GB (最多 ${GRANDTOUR_MAX_MISSIONS} 个 Mission)"
log_info "NYUv2 训练分片 : ${NYU_TRAIN_SHARDS} / 12 分片 (+ 全量 val 分片)"
log_info "运行日志文件   : ${LOG_FILE}"
log_info "============================================================"

# ----------------------------- 2. 磁盘空间预检 -------------------------------
if command -v df >/dev/null 2>&1; then
    AVAIL_GB=$(df -P -BG "${DATASET_ROOT}" 2>/dev/null | awk 'NR==2 {gsub("G","",$4); print $4}' || true)
    if [[ "${AVAIL_GB:-}" =~ ^[0-9]+$ ]]; then
        log_info "当前挂载盘可用空间: ${AVAIL_GB} GB"
        if [[ "${AVAIL_GB}" -lt 80 ]]; then
            log_warn "当前可用空间 (${AVAIL_GB} GB) 小于建议值 80 GB！建议调小 GRANDTOUR_MAX_GB 或 NYU_TRAIN_SHARDS。"
        fi
    fi
fi

# --------------------- 3. 准备独立下载器 Python 虚拟环境 ---------------------
VENV_DIR="${DATASET_ROOT}/.downloader_venv"
PYTHON_BIN=""

if [[ -x "${VENV_DIR}/bin/python" ]]; then
    PYTHON_BIN="${VENV_DIR}/bin/python"
    log_info "复用已有下载器虚拟环境: ${VENV_DIR}"
else
    log_info "创建独立轻量虚拟环境: ${VENV_DIR}（不污染全局/训练环境）..."
    if command -v uv >/dev/null 2>&1; then
        uv venv "${VENV_DIR}"
    elif python3 -m venv "${VENV_DIR}" 2>/dev/null; then
        true
    else
        log_warn "系统缺少 python3-venv，尝试使用 virtualenv..."
        if [[ -x "${DATA_PARENT}/venvs/dualvln-memory/bin/python" ]]; then
            "${DATA_PARENT}/venvs/dualvln-memory/bin/python" -m venv "${VENV_DIR}" || true
        fi
    fi

    if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
        log_err "无法创建虚拟环境 ${VENV_DIR}，请确认已安装 python3 (及 python3-venv)。"
        exit 1
    fi
    PYTHON_BIN="${VENV_DIR}/bin/python"
fi

log_info "检查并安装 huggingface_hub / requests / tqdm（走国内 PyPI 镜像）..."
if ! "${PYTHON_BIN}" -c "import huggingface_hub, requests, tqdm" >/dev/null 2>&1; then
    if command -v uv >/dev/null 2>&1; then
        uv pip install --python "${PYTHON_BIN}" \
            -i https://pypi.tuna.tsinghua.edu.cn/simple \
            --extra-index-url https://mirrors.aliyun.com/pypi/simple/ \
            "huggingface_hub>=0.24.0" requests tqdm
    else
        "${VENV_DIR}/bin/pip" install --upgrade pip \
            -i https://pypi.tuna.tsinghua.edu.cn/simple || true
        "${VENV_DIR}/bin/pip" install \
            -i https://pypi.tuna.tsinghua.edu.cn/simple \
            --extra-index-url https://mirrors.aliyun.com/pypi/simple/ \
            "huggingface_hub>=0.24.0" requests tqdm
    fi
fi
log_ok "Python 下载器环境就绪: $(${PYTHON_BIN} --version)"

# ---------------- 4. 自动探测并软链持久盘已有的本地数据集 -------------------
log_info "检查 ${DATA_PARENT} 下是否有可直接复用的本地数据集..."
for candidate in \
    "${DATA_PARENT}/WalkRisk-RGB:walkrisk_rgb_v1" \
    "${DATA_PARENT}/InternData-N1:interndata_n1" \
    "${DATA_PARENT}/data/InternData-N1:interndata_n1"; do
    src_path="${candidate%%:*}"
    link_name="${candidate##*:}"
    if [[ -d "${src_path}" && ! -e "${DATASET_ROOT}/local_reused/${link_name}" ]]; then
        ln -s "${src_path}" "${DATASET_ROOT}/local_reused/${link_name}"
        log_ok "已复用本地现成数据（0 流量软链）: ${src_path} -> local_reused/${link_name}"
    fi
done

# ---------------- 5. 下载 STEPP 官方代码与预训练 MLP 权重 --------------------
STEPP_DIR="${DATASET_ROOT}/weights/stepp_code"
mkdir -p "${STEPP_DIR}"

download_stepp_repo() {
    if [[ -f "${STEPP_DIR}/README.md" ]]; then
        log_info "STEPP-Code 仓库目录已存在，检查权重完整性..."
        return 0
    fi

    local zip_path="${TMPDIR}/stepp_code_main.zip"
    local urls=(
        "https://ghfast.top/https://github.com/RPL-CS-UCL/STEPP-Code/archive/refs/heads/main.zip"
        "https://gh-proxy.com/https://github.com/RPL-CS-UCL/STEPP-Code/archive/refs/heads/main.zip"
        "https://mirror.ghproxy.com/https://github.com/RPL-CS-UCL/STEPP-Code/archive/refs/heads/main.zip"
        "https://codeload.github.com/RPL-CS-UCL/STEPP-Code/zip/refs/heads/main"
    )

    for u in "${urls[@]}"; do
        log_info "尝试下载 STEPP-Code: ${u}"
        if curl -L --connect-timeout 15 --max-time 300 --retry 2 -f -o "${zip_path}" "${u}"; then
            if "${PYTHON_BIN}" -c "
import zipfile, shutil, pathlib
zp = pathlib.Path('${zip_path}')
dst = pathlib.Path('${STEPP_DIR}')
with zipfile.ZipFile(zp, 'r') as zf:
    zf.extractall('${TMPDIR}/stepp_unpack')
unpacked = next(pathlib.Path('${TMPDIR}/stepp_unpack').glob('STEPP-Code-*'))
for item in unpacked.iterdir():
    target = dst / item.name
    if target.exists():
        if target.is_dir(): shutil.rmtree(target)
        else: target.unlink()
    shutil.move(str(item), str(target))
shutil.rmtree('${TMPDIR}/stepp_unpack', ignore_errors=True)
zp.unlink(missing_ok=True)
"; then
                log_ok "STEPP-Code 源码包拉取并解压成功: ${STEPP_DIR}"
                return 0
            fi
        fi
    done

    log_warn "STEPP-Code 自动镜像拉取未成功，稍后可手动放入 ${STEPP_DIR}"
    return 1
}

download_stepp_repo || true

# 若 STEPP-Code 中的 .pth 是 Git LFS 指针文件 (< 2KB)，自动通过镜像补拉真实二进制权重
"${PYTHON_BIN}" - <<'PYEOF'
import os
import pathlib
import requests

stepp_dir = pathlib.Path(os.environ["DATASET_ROOT"]) / "weights" / "stepp_code"
pth_files = list(stepp_dir.rglob("*.pth"))

mirrors = [
    "https://ghfast.top/https://media.githubusercontent.com/media/RPL-CS-UCL/STEPP-Code/main/",
    "https://gh-proxy.com/https://media.githubusercontent.com/media/RPL-CS-UCL/STEPP-Code/main/",
    "https://ghfast.top/https://github.com/RPL-CS-UCL/STEPP-Code/raw/main/",
    "https://gh-proxy.com/https://github.com/RPL-CS-UCL/STEPP-Code/raw/main/",
    "https://media.githubusercontent.com/media/RPL-CS-UCL/STEPP-Code/main/",
    "https://github.com/RPL-CS-UCL/STEPP-Code/raw/main/",
]

for p in pth_files:
    size = p.stat().st_size
    head = p.read_bytes()[:64]
    if size < 2048 and b"git-lfs.github.com" in head:
        rel = p.relative_to(stepp_dir).as_posix()
        print(f"[INFO] 检测到 Git LFS 指针文件 {rel} ({size}B)，正在拉取真实权重...")
        fetched = False
        for base in mirrors:
            url = base + rel
            try:
                r = requests.get(url, timeout=60, stream=True)
                if r.status_code == 200:
                    data = r.content
                    if len(data) > 4096 and b"git-lfs.github.com" not in data[:64]:
                        p.write_bytes(data)
                        print(f"[OK] 成功拉取真实权重 {rel} ({len(data)/1024:.1f} KB)")
                        fetched = True
                        break
            except Exception as exc:
                print(f"[WARN] 镜像尝试失败 {url}: {exc}")
        if not fetched:
            print(f"[WARN] {rel} 仍为 LFS 指针，请确认网络或手动放置该 .pth 文件。")
    else:
        print(f"[OK] 校验 STEPP 权重文件有效: {p.relative_to(stepp_dir)} ({size/1024:.1f} KB)")
PYEOF

# -------- 6. 核心下载引擎（hf-mirror 多源数据集 + DINOv2 教师骨干权重）-------
log_info "启动 Hugging Face (hf-mirror) 核心数据集与教师骨干下载引擎..."

"${PYTHON_BIN}" - <<'PYEOF'
import fnmatch
import json
import os
import pathlib
import sys
import time
import urllib.request
from typing import List

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

DATASET_ROOT = pathlib.Path(os.environ["DATASET_ROOT"])
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
MAX_GT_GB = float(os.environ.get("GRANDTOUR_MAX_GB", "42"))
MAX_GT_MISSIONS = int(os.environ.get("GRANDTOUR_MAX_MISSIONS", "12"))
NYU_TRAIN_SHARDS = int(os.environ.get("NYU_TRAIN_SHARDS", "8"))
HF_WORKERS = int(os.environ.get("HF_WORKERS", "4"))

api = HfApi(endpoint=HF_ENDPOINT)
manifest = {
    "dataset_root": str(DATASET_ROOT),
    "hf_endpoint": HF_ENDPOINT,
    "components": {},
}


def retry_call(desc: str, fn, retries: int = 5, base_sleep: float = 5.0):
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            return fn()
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            last_err = exc
            wait = base_sleep * attempt
            print(
                f"[WARN] {desc} 第 {attempt}/{retries} 次尝试异常: {exc}；{wait:.0f}s 后自动断点重试...",
                flush=True,
            )
            time.sleep(wait)
    raise RuntimeError(f"{desc} 连续 {retries} 次失败: {last_err}") from last_err


def dir_size_gb(path: pathlib.Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file() and not f.is_symlink())
    return round(total / (1024 ** 3), 3)


def is_repo_file(entry) -> bool:
    return type(entry).__name__ == "RepoFile" or hasattr(entry, "size")


def entry_path(entry) -> str:
    return getattr(entry, "path", None) or getattr(entry, "rfilename", "")


# ============================================================================
# Step A: 原版 DINOv2 ViT-S/14 预训练权重（STEPP Teacher 骨干，约 88.3 MB）
# ============================================================================
print("\n[STEP 1/4] 下载原版 DINOv2 ViT-S/14 教师骨干权重...", flush=True)
dino_dir = DATASET_ROOT / "weights" / "dinov2_small"
dino_dir.mkdir(parents=True, exist_ok=True)
dino_pth = dino_dir / "dinov2_vits14_pretrain.pth"

if dino_pth.exists() and dino_pth.stat().st_size > 80 * 1024 * 1024:
    print(f"[OK] 已存在 dinov2_vits14_pretrain.pth ({dino_pth.stat().st_size / 1e6:.1f} MB)，跳过。")
else:
    downloaded_dino = False
    for repo_id, fname in [
        ("FoundationVision/unitok_external", "dinov2_vits14_pretrain.pth"),
    ]:
        try:
            retry_call(
                f"从 {repo_id} 下载 {fname}",
                lambda: hf_hub_download(
                    repo_id=repo_id,
                    filename=fname,
                    repo_type="model",
                    endpoint=HF_ENDPOINT,
                    local_dir=str(dino_dir),
                ),
                retries=3,
            )
            if dino_pth.exists() and dino_pth.stat().st_size > 80 * 1024 * 1024:
                downloaded_dino = True
                break
        except Exception as e:
            print(f"[WARN] HF 镜像拉取 dinov2_vits14_pretrain.pth 备选切换: {e}", flush=True)

    if not downloaded_dino:
        fb_url = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth"
        print(f"[INFO] 尝试从 Meta 官方 CDN 拉取: {fb_url}", flush=True)
        try:
            urllib.request.urlretrieve(fb_url, str(dino_pth))
            downloaded_dino = dino_pth.stat().st_size > 80 * 1024 * 1024
        except Exception as e:
            print(f"[WARN] Meta CDN 直连失败: {e}", flush=True)

    # 同时保存一份标准 HuggingFace facebook/dinov2-small 配置与权重作为双保险
    retry_call(
        "下载 facebook/dinov2-small",
        lambda: snapshot_download(
            repo_id="facebook/dinov2-small",
            repo_type="model",
            endpoint=HF_ENDPOINT,
            local_dir=str(dino_dir / "hf_facebook_dinov2_small"),
            ignore_patterns=["*.ot", "*.msgpack", "tf_model.h5", "flax_model.msgpack"],
            max_workers=HF_WORKERS,
        ),
    )

manifest["components"]["dinov2_weights"] = {
    "path": str(dino_dir),
    "size_gb": dir_size_gb(dino_dir),
}
print(f"[OK] DINOv2 教师权重就绪 ({manifest['components']['dinov2_weights']['size_gb']} GB)", flush=True)


# ============================================================================
# Step B: RUGD 户外非结构化地形数据集 (~5.7 GB，草地/泥地/碎石/水坑像素语义)
# ============================================================================
print("\n[STEP 2/4] 下载 RUGD 户外可通行性与语义数据集 (~5.7 GB)...", flush=True)
rugd_dir = DATASET_ROOT / "rugd"
rugd_dir.mkdir(parents=True, exist_ok=True)

rugd_repos = ["WilliamBonilla62/RUGD", "JasonTStanley/RUGD-vision"]
rugd_ok = False
for r_repo in rugd_repos:
    try:
        retry_call(
            f"下载 RUGD ({r_repo})",
            lambda repo=r_repo: snapshot_download(
                repo_id=repo,
                repo_type="dataset",
                endpoint=HF_ENDPOINT,
                local_dir=str(rugd_dir),
                max_workers=HF_WORKERS,
            ),
            retries=5,
        )
        rugd_ok = True
        manifest["components"]["rugd"] = {
            "repo_id": r_repo,
            "path": str(rugd_dir),
            "size_gb": dir_size_gb(rugd_dir),
        }
        print(f"[OK] RUGD 下载完成 ({manifest['components']['rugd']['size_gb']} GB)", flush=True)
        break
    except Exception as exc:
        print(f"[WARN] {r_repo} 下载失败，尝试备选源: {exc}", flush=True)

if not rugd_ok:
    raise RuntimeError("RUGD 所有镜像源均下载失败，请检查网络连接后重试（支持断点续传）。")


# ============================================================================
# Step C: NYU-Depth V2 室内度量深度数据集（防 DepthAnythingV2 室内深度退化）
# ============================================================================
print(
    f"\n[STEP 3/4] 下载 NYU-Depth V2 室内度量 RGB-D 数据集 (前 {NYU_TRAIN_SHARDS} 个训练分片 + 全量验证分片)...",
    flush=True,
)
nyu_dir = DATASET_ROOT / "nyu_depth_v2"
nyu_dir.mkdir(parents=True, exist_ok=True)

nyu_repo = "sayakpaul/nyu_depth_v2"
nyu_items = retry_call(
    f"读取 {nyu_repo} 文件列表",
    lambda: list(api.list_repo_tree(nyu_repo, repo_type="dataset", recursive=True)),
)
all_nyu_files = [entry_path(it) for it in nyu_items if is_repo_file(it) and entry_path(it)]
shard_exts = (".tar", ".parquet", ".zip", ".h5")
train_shards = sorted([f for f in all_nyu_files if "train" in f.lower() and f.lower().endswith(shard_exts)])
val_shards = sorted(
    [f for f in all_nyu_files if ("val" in f.lower() or "test" in f.lower()) and f.lower().endswith(shard_exts)]
)
meta_files = [f for f in all_nyu_files if not f.lower().endswith(shard_exts)]

selected_nyu = meta_files + val_shards + (train_shards[:NYU_TRAIN_SHARDS] if train_shards else all_nyu_files)
selected_nyu = sorted(set(selected_nyu))
print(
    f"[INFO] NYUv2 已选定 {len(selected_nyu)} 个文件（含 {len(train_shards[:NYU_TRAIN_SHARDS])} 个训练分片 + {len(val_shards)} 个验证分片）",
    flush=True,
)

retry_call(
    "下载 NYU-Depth V2 选定分片",
    lambda: snapshot_download(
        repo_id=nyu_repo,
        repo_type="dataset",
        endpoint=HF_ENDPOINT,
        local_dir=str(nyu_dir),
        allow_patterns=selected_nyu,
        max_workers=HF_WORKERS,
    ),
    retries=5,
)
manifest["components"]["nyu_depth_v2"] = {
    "repo_id": nyu_repo,
    "selected_train_shards": len(train_shards[:NYU_TRAIN_SHARDS]),
    "selected_val_shards": len(val_shards),
    "path": str(nyu_dir),
    "size_gb": dir_size_gb(nyu_dir),
}
print(f"[OK] NYU-Depth V2 下载完成 ({manifest['components']['nyu_depth_v2']['size_gb']} GB)", flush=True)


# ============================================================================
# Step D: GrandTour 四足机器人前视 RealSense/ZED2i RGB-D + 标定 + 位姿子集
#         动态扫描仓库树，严格剔除点云地图/高斯泼溅/激光雷达，严格卡死总容量上限
# ============================================================================
print(
    f"\n[STEP 4/4] 智能筛选并下载 GrandTour 前视相机 + 深度 + 位姿子集 (严格预算 <= {MAX_GT_GB} GB)...",
    flush=True,
)
gt_dir = DATASET_ROOT / "grand_tour_subset"
gt_dir.mkdir(parents=True, exist_ok=True)
gt_repo = "leggedrobotics/grand_tour_dataset"

root_entries = retry_call(
    f"获取 {gt_repo} 顶层目录",
    lambda: list(api.list_repo_tree(gt_repo, repo_type="dataset", recursive=False)),
)

# Mission 目录格式通常为 YYYY-MM-DD-HH-MM-SS
mission_dirs = sorted(
    [
        entry_path(e)
        for e in root_entries
        if not is_repo_file(e) and len(entry_path(e)) >= 10 and entry_path(e)[:4].isdigit()
    ]
)
# 同时保留根目录轻量说明文件
gt_selected_files: List[str] = [
    entry_path(e)
    for e in root_entries
    if is_repo_file(e) and entry_path(e) and (getattr(e, "size", 0) or 0) < 50 * 1024 * 1024
]

EXCLUDE_SUBSTRS = (
    "point_cloud",
    "splat",
    "hesai",
    "livox",
    "velodyne",
    "ouster",
    "lidar",
    "alphasense_left",
    "alphasense_right",
    "hdr_left",
    "hdr_right",
    "rear",
    ".bag",
    ".mcap",
    ".ply",
    ".pcd",
)

FRONT_VISION_KEYS = (
    "realsense",
    "depth_camera_front",
    "d435",
    "d455",
    "zed2i_left",
    "zed2i_depth",
    "hdr_front",
    "alphasense_front_center",
)

POSE_STATE_KEYS = (
    "pose",
    "odom",
    "state",
    "tf",
    "traj",
    "dlio",
    "imu",
    "anymal",
    "gnss",
)

max_bytes = int(MAX_GT_GB * (1024 ** 3))
accum_bytes = 0
chosen_missions = []

# 均匀跨时间段抽样不同室内外场景的 mission
if len(mission_dirs) > MAX_GT_MISSIONS * 2:
    step = max(1, len(mission_dirs) // (MAX_GT_MISSIONS * 2))
    candidate_missions = mission_dirs[::step]
else:
    candidate_missions = mission_dirs

for m in candidate_missions:
    if len(chosen_missions) >= MAX_GT_MISSIONS or accum_bytes >= int(max_bytes * 0.95):
        break

    try:
        m_tree = retry_call(
            f"扫描 Mission {m}",
            lambda mission=m: list(
                api.list_repo_tree(gt_repo, path_in_repo=mission, repo_type="dataset", recursive=True)
            ),
            retries=3,
        )
    except Exception as exc:
        print(f"[WARN] 跳过无法扫描的 Mission {m}: {exc}", flush=True)
        continue

    m_files = []
    m_bytes = 0
    has_front_vis = False

    for item in m_tree:
        if not is_repo_file(item):
            continue
        rf = entry_path(item)
        if not rf:
            continue
        low = rf.lower()
        fsize = getattr(item, "size", 0) or 0

        if any(bad in low for bad in EXCLUDE_SUBSTRS):
            continue

        # 1) 标定与元数据必选
        if "/metadata/" in low or low.endswith((".yaml", ".yml", ".json", ".txt", ".zgroup", ".zattrs", ".zmetadata")):
            if fsize < 200 * 1024 * 1024:
                m_files.append((rf, fsize))
                m_bytes += fsize
            continue

        # 2) 位姿/里程计/机身姿态状态（用于安全足迹反投影与四足爬坡过滤）
        if "/data/" in low and any(k in low for k in POSE_STATE_KEYS):
            if fsize < 1500 * 1024 * 1024:
                m_files.append((rf, fsize))
                m_bytes += fsize
            continue

        # 3) 前向 RGB 与深度相机流（优先 RealSense / depth_camera_front / ZED2i）
        if any(k in low for k in FRONT_VISION_KEYS):
            # 优先选取前视 RealSense / depth_camera_front；若过大则跳过单个 >8GB 的超长未压缩包
            if fsize < 8 * (1024 ** 3):
                m_files.append((rf, fsize))
                m_bytes += fsize
                has_front_vis = True

    if not has_front_vis or m_bytes == 0:
        continue

    # 若整包超过剩余额度，尝试仅保留其中体积适中的文件以贴合预算
    if accum_bytes + m_bytes > max_bytes:
        fitted = []
        fitted_bytes = 0
        has_vis_after_trim = False
        for rf, fsize in sorted(m_files, key=lambda x: x[1]):
            if accum_bytes + fitted_bytes + fsize <= max_bytes:
                fitted.append((rf, fsize))
                fitted_bytes += fsize
                if any(k in rf.lower() for k in FRONT_VISION_KEYS):
                    has_vis_after_trim = True
        if has_vis_after_trim and fitted_bytes > 200 * 1024 * 1024:
            m_files = fitted
            m_bytes = fitted_bytes
        else:
            continue

    chosen_missions.append(m)
    accum_bytes += m_bytes
    gt_selected_files.extend([rf for rf, _ in m_files])
    print(
        f"[INFO] 纳入 GrandTour Mission {m}: {len(m_files)} 个文件, "
        f"{m_bytes / (1024**3):.2f} GB (累计预计 {accum_bytes / (1024**3):.2f} / {MAX_GT_GB:.1f} GB)",
        flush=True,
    )

print(
    f"[INFO] GrandTour 共选定 {len(chosen_missions)} 个 Mission、{len(gt_selected_files)} 个文件，"
    f"预计下载体积 {accum_bytes / (1024**3):.2f} GB。开始分段断点下载...",
    flush=True,
)

# 按每个 Mission 分批调用 snapshot_download，避免超长 allow_patterns，且每完成一个立即可见
if gt_selected_files:
    root_only = [f for f in gt_selected_files if "/" not in f]
    if root_only:
        retry_call(
            "下载 GrandTour 根目录说明文件",
            lambda: snapshot_download(
                repo_id=gt_repo,
                repo_type="dataset",
                endpoint=HF_ENDPOINT,
                local_dir=str(gt_dir),
                allow_patterns=root_only,
                max_workers=HF_WORKERS,
            ),
        )

    for idx, m in enumerate(chosen_missions, 1):
        m_patterns = [f for f in gt_selected_files if f.startswith(f"{m}/")]
        print(f"[INFO] ({idx}/{len(chosen_missions)}) 正在下载 GrandTour Mission {m} ({len(m_patterns)} 个文件)...", flush=True)
        retry_call(
            f"下载 GrandTour Mission {m}",
            lambda pats=m_patterns: snapshot_download(
                repo_id=gt_repo,
                repo_type="dataset",
                endpoint=HF_ENDPOINT,
                local_dir=str(gt_dir),
                allow_patterns=pats,
                max_workers=HF_WORKERS,
            ),
            retries=5,
        )

manifest["components"]["grand_tour_subset"] = {
    "repo_id": gt_repo,
    "missions": chosen_missions,
    "file_count": len(gt_selected_files),
    "path": str(gt_dir),
    "size_gb": dir_size_gb(gt_dir),
}
print(f"[OK] GrandTour 子集下载完成 ({manifest['components']['grand_tour_subset']['size_gb']} GB)", flush=True)

# 写入全局下载清单
manifest["total_downloaded_gb"] = round(
    sum(v.get("size_gb", 0.0) for v in manifest["components"].values()), 3
)
manifest_path = DATASET_ROOT / "download_manifest.json"
manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\n[OK] 全部核心下载任务已完成！汇总清单已写入: {manifest_path}", flush=True)
PYEOF

# ---------- 7. 可选探测 SANPO-Real（仅当节点具备 GCS 连通性时自动补拉）---------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${SCRIPT_DIR}/fetch_sanpo_walks.py" ]]; then
    if curl -I -s --connect-timeout 4 --max-time 6 "https://storage.googleapis.com" >/dev/null 2>&1; then
        log_info "检测到当前节点可直连 Google Cloud Storage，正在自动补拉仓库自带 SANPO-Real 96 帧基准集..."
        "${PYTHON_BIN}" "${SCRIPT_DIR}/fetch_sanpo_walks.py" \
            --expanded --download --output "${DATASET_ROOT}/sanpo_walks_expanded" || \
            log_warn "SANPO-Real 可选补拉未完成（不影响主流程）。"
    else
        log_info "当前为中国内地纯直连环境（storage.googleapis.com 不可达），已自动跳过 SANPO-Real 可选拉取（主数据集已由 GrandTour + NYUv2 + RUGD 100% 覆盖）。"
    fi
fi

# ---------- 8. 清理临时缓存并打印落盘统计报告 ---------------------------------
rm -rf "${TMPDIR:?}"/* 2>/dev/null || true

log_ok "============================================================"
log_ok "一键下载全部执行完毕！目录占用汇总 (${DATASET_ROOT}):"
du -sh "${DATASET_ROOT}"/* 2>/dev/null || true
log_ok "下载清单校验文件: ${DATASET_ROOT}/download_manifest.json"
log_ok "============================================================"
