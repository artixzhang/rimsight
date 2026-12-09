# RimSight (`YOLO26-Pose`)

基于 **YOLO26-Pose** 的篮球篮板四角点与篮筐目标标记点检测工具包，面向投篮与机器人视觉瞄准任务设计。

- **跨平台自动加速**：自动选择 `NVIDIA CUDA`（Linux/Windows）、`Apple Silicon MPS`（macOS）或 `CPU`。
- **开箱即用**：已打包微调权重 [`weights/rimsight-yolo26s-pose.pt`](weights/rimsight-yolo26s-pose.pt)，通过 `uv` 一键同步依赖即可直接运行。
- **macOS 智能摄像头选择**：默认 `--source auto` 基于 AVFoundation / V4L2 自动识别并优先选择 MacBook 内置摄像头或外接 USB 物理摄像头，**自动跳过 iPhone 隔空连接（Continuity Camera）与 OBS 虚拟摄像头**；支持 `--list-cameras`、`--camera-name` 与运行中按 `c` 实时切换。
- **抗误检与时序稳像**：内置几何凸四边形校验、关键点置信度门控、多帧确认防闪烁（Hysteresis）、单角点跳变抑制及 **One-Euro 自适应滤波**，显著抑制非篮筐误检与角点抖动。
- **5 关键点输出**：同时输出篮板 4 角点 `[top_left, top_right, bottom_right, bottom_left]`、模型直接预测的篮筐点，以及基于 4 角点底部中心向上偏移推算的几何篮筐目标点。

---

## 快速开始（Linux / macOS 通用）

### 1. 安装 `uv`（如尚未安装）

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. 克隆仓库并安装依赖

```bash
git clone <your-repo-url>
cd rimsight

# 普通设备（MacBook / 普通单目 USB 摄像头，不安装 ZED 依赖）
uv sync

# 配备 ZED 2i 的 Linux x86_64 或 Jetson Orin（需先安装官方 ZED SDK 5.5）
uv sync --extra zed
```

> - `uv sync` 会自动配置 Python 3.12 环境并根据当前系统安装匹配版本的 PyTorch（macOS Apple Silicon 自动启用 MPS GPU 加速，Linux 自动支持 NVIDIA CUDA）。
> - `zed` 是标准可选依赖组（`[project.optional-dependencies]`），通过 `[tool.uv.sources]` 按平台自动拉取 Stereolabs 官方对应架构（`linux_x86_64` / `linux_aarch64`）与 Python 版本的 `pyzed` wheel，并完整锁进 `uv.lock`。安装后直接运行 `rimsight-live --backend zed`（激活 `.venv` 后）或 `uv run --extra zed rimsight-live --backend zed` 即可。

---

## 实时摄像头运行（Mac / Linux）

```bash
# 1. 查看当前系统所有摄像头（编号、名称与类型：builtin / external / continuity / virtual）
uv run rimsight-live --list-cameras

# 2. 默认自动选择内置物理摄像头（自动跳过 iPhone 隔空摄像头与 OBS 虚拟摄像头）
uv run rimsight-live

# 3. 按名称精准指定摄像头，或优先选择外接 USB 摄像头
uv run rimsight-live --camera-name "FaceTime"
uv run rimsight-live --prefer external

# 4. 常用选项：指定索引、镜像画面、录屏、调节置信度/偏移比例或关闭时序平滑对比
uv run rimsight-live --source 0 --mirror --conf 0.45 --offset-ratio 0.20
uv run rimsight-live --source /path/to/video.mp4 --save-video runs/demo_out.mp4
```

**实时窗口快捷键**：
- `q` / `ESC`：退出
- `+` / `-`：实时增减篮筐目标点向上偏移比例（步进 `0.02`）
- `[` / `]`：实时增减检测置信度阈值（步进 `0.05`）
- `t`：切换时序稳像滤波（`ON` / `RAW`）
- `c`：在可用物理摄像头之间循环切换
- `m`：切换画面水平镜像
- `s`：保存当前帧标注截图至 `snapshots/`
- `Space`：暂停 / 恢复

> **macOS 提示**：首次从终端运行 `uv run rimsight-live` 时，请在 **系统设置 → 隐私与安全性 → 摄像头** 中允许对应的终端应用（Terminal / iTerm2 / VS Code 等）访问摄像头。如需强制使用 iPhone 或 OBS，可通过 `--camera-name "iPhone"` 或 `--camera-name "OBS"` 显式指定。

---

## 批量图片预测与 JSON 导出

```bash
uv run rimsight-predict --source path/to/images --out-dir runs/pose/predictions --offset-ratio 0.20 --conf 0.45
```

会在输出目录生成标注后的图片及 `predictions.json`，每个检测框包含：
- `corners_xy`：篮板 4 角点像素坐标（`top_left`, `top_right`, `bottom_right`, `bottom_left`）
- `hoop_target_geom_xy`：由底部中心向上偏移 `offset_ratio` 推算的篮筐目标点（推荐用于投篮瞄准）
- `hoop_target_pred_xy`：模型关键点分支直接回归的篮筐目标点

---

## 作为 Python 库在其他项目中调用

支持直接通过 `uv add` 或 `uv pip install` 引入本仓库：

```python
import cv2
from rimsight import RimSightDetector, HoopTracker, draw_detections

detector = RimSightDetector(offset_ratio=0.20, conf=0.45)  # 自动加载打包权重并启用几何过滤
tracker = HoopTracker(min_hits=2, max_missed=5)            # 多帧确认 + One-Euro 角点稳像

frame = cv2.imread("court.jpg")
raw_dets = detector.detect(frame)
dets = tracker.update(raw_dets, offset_ratio=0.20)

for det in dets:
    hx, hy = det.hoop_target  # 篮筐目标像素坐标 (x, y)
    corners = det.corners_xy  # shape (4, 2): [TL, TR, BR, BL]
    print(f"id={det.track_id}, conf={det.conf:.2f}, hoop=({hx:.1f}, {hy:.1f})")
```

---

## 重新转换数据集与微调训练

本仓库默认不通过 Git 追踪数据集目录（已在 `.gitignore` 中排除）。如需重新准备数据或加入真实场地数据进行微调：

```bash
# 1. 将 Roboflow 篮板多边形标注转换为 YOLO26-Pose 5 关键点数据集
#    支持去重、16:9 多尺度增广、真实背景负样本 (--bg-dir) 与矩形干扰硬负样本 (--hard-negatives)
uv run rimsight-prepare \
  --src Backboard-Segmentation.v1i.yolo26 \
  --dst datasets/hoop_pose \
  --offset-ratio 0.20 \
  --bg-dir datasets/bg_train \
  --max-bg 65 \
  --hard-negatives 30

# 2. 基于 yolo26s-pose.pt 微调（已配置紧致 kpt_oks_sigmas 与无 corner erasing 增强）
uv run rimsight-train --model yolo26s-pose.pt --data datasets/hoop_pose/data.yaml --epochs 160 --batch 16
```

训练完成后将最优权重 **`best.pt`** 复制覆盖到 `weights/rimsight-yolo26s-pose.pt` 即可更新默认推理模型。

---

## 项目结构

```text
rimsight/
├── pyproject.toml                     # 包元数据、依赖与 CLI 入口定义
├── uv.lock                            # 跨平台锁定依赖文件
├── .python-version                    # 默认 Python 版本 (3.12)
├── weights/
│   └── rimsight-yolo26s-pose.pt       # 微调完成的默认权重（随包分发）
└── src/rimsight/
    ├── __init__.py                    # Python API 导出
    ├── camera.py                      # 跨平台摄像头枚举与智能选择（跳过 iPhone 隔空 / OBS）
    ├── detector.py                    # 核心检测器、几何校验、目标点计算、设备/权重自动定位
    ├── tracker.py                     # 多帧跟踪确认、单角点跳变抑制与 One-Euro 滤波
    ├── live.py                        # rimsight-live 实时摄像头/视频 CLI
    ├── predict.py                     # rimsight-predict 批量图片推理 CLI
    ├── prepare.py                     # rimsight-prepare 数据集格式转换与负样本构建 CLI
    └── train.py                       # rimsight-train 微调训练 CLI
```
