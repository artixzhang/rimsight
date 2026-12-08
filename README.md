# RimSight (`YOLO26-Pose`)

基于 **YOLO26-Pose** 的篮球篮板四角点与篮筐目标标记点检测工具包，面向投篮与机器人视觉瞄准任务设计。

- **跨平台自动加速**：自动选择 `NVIDIA CUDA`（Linux/Windows）、`Apple Silicon MPS`（macOS）或 `CPU`。
- **开箱即用**：已打包微调权重 [`weights/rimsight-yolo26s-pose.pt`](weights/rimsight-yolo26s-pose.pt)，通过 `uv` 一键同步依赖即可直接运行。
- **Mac / 摄像头实时检测**：内置 `rimsight-live` 命令，支持 macOS AVFoundation 摄像头实时推理、FPS 叠加、按键动态调节向上偏移比例（`+`/`-`）与截图。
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
uv sync
```

> `uv sync` 会自动配置 Python 3.12 环境并根据当前系统安装匹配版本的 PyTorch（macOS Apple Silicon 自动启用 MPS GPU 加速，Linux 自动支持 NVIDIA CUDA）。

---

## 实时摄像头运行（Mac / Linux）

```bash
# 默认打开 0 号摄像头（Mac 上使用内置摄像头，自动启用 MPS 加速）
uv run rimsight-live

# 常用选项：指定摄像头编号、镜像画面、录屏或调整向上偏移比例
uv run rimsight-live --source 0 --mirror --offset-ratio 0.20
uv run rimsight-live --source /path/to/video.mp4 --save-video runs/demo_out.mp4
```

**实时窗口快捷键**：
- `q` / `ESC`：退出
- `+` / `-`：实时增减篮筐目标点向上偏移比例（步进 `0.02`）
- `m`：切换画面水平镜像
- `s`：保存当前帧标注截图至 `snapshots/`
- `Space`：暂停 / 恢复

> **macOS 提示**：首次从终端运行 `uv run rimsight-live` 时，请在 **系统设置 → 隐私与安全性 → 摄像头** 中允许对应的终端应用（Terminal / iTerm2 / VS Code 等）访问摄像头；若连接了外接摄像头或 Continuity Camera，可尝试 `--source 1`。

---

## 批量图片预测与 JSON 导出

```bash
uv run rimsight-predict --source path/to/images --out-dir runs/pose/predictions --offset-ratio 0.20 --conf 0.50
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
from rimsight import RimSightDetector, draw_detections

detector = RimSightDetector(offset_ratio=0.20, conf=0.50)  # 自动加载打包权重并选择 CUDA / MPS / CPU
frame = cv2.imread("court.jpg")
detections = detector.detect(frame)

for det in detections:
    hx, hy = det.hoop_target  # 篮筐目标像素坐标 (x, y)
    corners = det.corners_xy  # shape (4, 2): [TL, TR, BR, BL]
    print(f"conf={det.conf:.2f}, hoop=({hx:.1f}, {hy:.1f})")
```

---

## 重新转换数据集与微调训练

本仓库默认不通过 Git 追踪数据集目录（已在 `.gitignore` 中排除）。如需重新准备数据或微调：

```bash
# 1. 将 Roboflow 篮板多边形标注转换为 YOLO26-Pose 5 关键点数据集
uv run rimsight-prepare --src Backboard-Segmentation.v1i.yolo26 --dst datasets/hoop_pose --offset-ratio 0.20

# 2. 基于 yolo26s-pose.pt 或 yolo26n-pose.pt 微调（自动下载官方预训练权重）
uv run rimsight-train --model yolo26s-pose.pt --data datasets/hoop_pose/data.yaml --epochs 150 --batch 16
```

训练完成后将最优权重复制覆盖到 `weights/rimsight-yolo26s-pose.pt` 即可更新默认推理模型。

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
    ├── detector.py                    # 核心检测器、几何目标点计算、设备/权重自动定位
    ├── live.py                        # rimsight-live 实时摄像头/视频 CLI
    ├── predict.py                     # rimsight-predict 批量图片推理 CLI
    ├── prepare.py                     # rimsight-prepare 数据集格式转换 CLI
    └── train.py                       # rimsight-train 微调训练 CLI
```
