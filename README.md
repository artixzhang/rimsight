# RimSight

基于 **YOLO26** 的双目标（**篮筐/篮板 6-DoF 刚体 + 篮球 3-DoF 标记点**）3D 视觉感知、后台实时数据广播与局域网 Web 可视化服务，面向投篮机器人（Unitree G1 / Jetson Orin、Linux CUDA PC）与跨平台单目开发测试（macOS MPS / CPU）设计。

- **双目标高精度检测与稳像**：
  - 篮板 / 篮筐：`weights/hoop-yolo26s-pose.pt`（4 角点 + 根部关键点、几何凸四边形校验、Hysteresis 防闪烁、One-Euro 稳像）；
  - 篮球：`weights/ball-yolo26n.pt`（`5.3 MB` 轻量模型，含遮挡整圆补全与可配置高动态自适应卡尔曼滤波）。
- **相机解耦与 3D 解算（`robot_z_up` 机器人系 `+X 前 / +Y 左 / +Z 上`，单位 `m`，四元数 `wxyz`）**：
  - 支持 **ZED 2i 深度相机**（`pyzed` 通过可选 extra 解耦，不绑死主包）、**单目 OpenCV**（macOS 自动跳过 iPhone 隔空摄像头与 OBS 虚拟摄像头）与 **离线 RGB-D 回放**；
  - 支持 `hybrid`（深度 + PnP 融合，含透明玻璃抗穿深保护）、`depth_only`（不依赖篮板物理尺寸配置）与 `pnp_only`（纯单目）三种 3D 解算模式。
- **后台发布、远程控制与异步录制（≥ 50 Hz）**：
  - 默认通过 **ZMQ `PUB` (`tcp://*:5560`)** 低延迟广播（原生兼容 `RoboJuDo`），可选开启 **UDP (`9000`)**；
  - 提供 **ZMQ `REP` (`5561`)** 远程 RPC 与 `rimsight-ctl` CLI，支持远程启停异步数据录制（`frames.jsonl` + `video.mp4` + 可选 `rgbd/*.npz`）；
  - 完整跨项目接口与数据协议见 [`docs/PROTOCOL.md`](docs/PROTOCOL.md)。
- **局域网 Headless Web 控制台（默认 `:8080`）**：
  - FastAPI + 同步二进制 WebSocket 推流（无浏览器接入时零编码开销）+ Retina `<canvas>` 高分矢量叠绘（淡蓝色篮板遮罩、真透视 3D 篮筐图形、橙色半透明完整圆篮球遮罩与 3D 坐标徽章）；
  - 支持 RGB / Depth / Split 视图切换、相机热切换、解算/滤波开关、实物尺寸在线编辑写回 YAML 与录制控制。

---

## 快速开始（Linux / Jetson Orin / macOS）

### 1. 安装依赖

```bash
# 如尚未安装 uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# 普通设备（macOS / 无 ZED 单目摄像头）
uv sync

# 配备 ZED 2i 的 Linux x86_64 / JetPack 6（ZED SDK 5.5.x）
uv sync --extra zed

# 配备 ZED 2i 的 Unitree G1 / JetPack 5.1.1（ZED SDK 5.0.x）
uv sync --extra zed50
```

> `zed`（SDK 5.5）与 `zed50`（SDK 5.0）是互斥可选依赖组，通过 `[tool.uv.sources]` 自动按架构（`x86_64` / `aarch64`）与 Python 版本拉取匹配 `pyzed` wheel 并锁定在 `uv.lock` 中，不影响非 ZED 设备同步。

---

## CLI 命令总览

本项目通过 `pyproject.toml` 注册了 **10 个 CLI 命令**（激活 `.venv` 后可直接运行，或使用 `uv run <命令>`）：

| 类别 | 命令 | 作用 | 常用示例 |
| --- | --- | --- | --- |
| **核心部署** | `rimsight-server` | 启动后台 3D 感知、ZMQ/UDP 广播、远程 RPC 与局域网 Web 控制台（推荐生产入口） | `rimsight-server --backend zed` |
| **核心部署** | `rimsight-export` | 导出静态 ONNX 并编译本机原生 TensorRT FP16 `.engine` 与 C-ABI 动态库 | `rimsight-export --format trt-native --target both` |
| **运维与观测** | `rimsight-ctl` | 通过 ZMQ `REP` 远程查询状态、启停录制、热更新配置或写回 YAML | `rimsight-ctl status` / `rimsight-ctl record-start` |
| **运维与观测** | `rimsight-listen` | 订阅并实时打印 ZMQ `PUB` 或 UDP 广播的 3D 刚体/标记点数据流 | `rimsight-listen --endpoint tcp://127.0.0.1:5560` |
| **本地调试** | `rimsight-live` | 启动本地 OpenCV 窗口实时预览与快捷键调参（支持列举摄像头 `--list-cameras`） | `rimsight-live --backend opencv --source auto` |
| **本地调试** | `rimsight-predict` | 对本地图片/目录批量执行双目标检测并导出标注图与 JSON | `rimsight-predict --source path/to/imgs --mode both` |
| **训练（篮筐）** | `rimsight-prepare-hoop` | 将篮板多边形分割数据集清洗转换为 YOLO26-Pose 5 关键点数据集 | `rimsight-prepare-hoop --src ... --dst datasets/hoop_pose` |
| **训练（篮筐）** | `rimsight-train-hoop` | 基于 PyTorch / Ultralytics 微调篮板 YOLO26s-Pose 模型 | `rimsight-train-hoop --data datasets/hoop_pose/data.yaml` |
| **训练（篮球）** | `rimsight-prepare-ball` | 融合、去重并构造带硬负样本的篮球检测数据集 | `rimsight-prepare-ball --src-dir datasets/basketball` |
| **训练（篮球）** | `rimsight-train-ball` | 基于 PyTorch / Ultralytics 微调轻量篮球 YOLO26n 模型 | `rimsight-train-ball --data datasets/ball_det/data.yaml` |

> 提示：所有命令均支持 `--help` 查看完整参数；在 ZED 主机使用 `uv run` 时，请带上对应的 `--extra zed`（SDK 5.5）或 `--extra zed50`（SDK 5.0 / Unitree G1），避免 `uv` 卸载已同步的 `pyzed`。

---

## 后台服务与局域网 Web 控制台（推荐部署方式）

```bash
# 1. 启动完整后台服务（ZMQ PUB :5560 + Control RPC :5561 + LAN Web UI :8080）
uv run --extra zed rimsight-server                      # ZED 主机
uv run rimsight-server --backend opencv --source auto   # macOS / 普通单目

# 启动后会打印局域网地址，例如：
#   [rimsight-server] web ui : http://192.168.1.100:8080
# 同一局域网任意设备浏览器打开即可查看实时画面、3D 坐标并在线调参/录制

# 2. 常用参数示例
uv run --extra zed rimsight-server --backend zed --solver-mode hybrid --web-port 8080
uv run rimsight-server --backend replay --source recordings/<session>/rgbd
uv run rimsight-server --udp --udp-host 192.168.1.255 --udp-port 9000   # 同时启用 UDP
uv run rimsight-server --no-web                                         # 纯 Headless 无 Web 端口
```

### 数据订阅监听与远程控制 CLI

```bash
# 实时监听并打印 ZMQ / UDP 3D 数据流
uv run rimsight-listen --endpoint tcp://127.0.0.1:5560
uv run rimsight-listen --udp --port 9000

# 远程查询状态、启停录制或热改配置（可从局域网另一台机器执行）
uv run rimsight-ctl --endpoint tcp://<SERVER_IP>:5561 status
uv run rimsight-ctl --endpoint tcp://<SERVER_IP>:5561 record-start --tag test1 --rgbd
uv run rimsight-ctl --endpoint tcp://<SERVER_IP>:5561 record-stop
uv run rimsight-ctl --endpoint tcp://<SERVER_IP>:5561 patch '{"solver":{"mode":"depth_only"}}'
uv run rimsight-ctl --endpoint tcp://<SERVER_IP>:5561 save-config
```

跨项目消费（Python / C++ / `RoboJuDo`）的字段定义、坐标系约定、RPC 指令与 Web API 详见 [`docs/PROTOCOL.md`](docs/PROTOCOL.md)。

---

## 本地调试窗口（`rimsight-live`）与 TensorRT 加速

```bash
# 查看可用物理摄像头
uv run rimsight-live --list-cameras

# 启动本地 OpenCV 实时调试窗口（支持 ZED / OpenCV / Replay）
uv run rimsight-live --backend opencv --source auto
uv run --extra zed rimsight-live --backend zed

# 导出并编译原生 TensorRT FP16 引擎（Unitree G1 JetPack 5.1.1 / Linux CUDA 通用，绕过 PyTorch CUDA 依赖）
uv run --extra zed50 rimsight-export --format trt-native --target both

# 编译生成 weights/hoop-yolo26s-pose.engine 与 weights/ball-yolo26n.engine 后，
# rimsight-server 会自动优先通过原生 TensorRT C-ABI 在 Orin GPU 上以 FP16 推理（无需 PyTorch CUDA）
uv run --extra zed50 rimsight-server --backend zed
```

**`rimsight-live` 快捷键**：`q`/`ESC` 退出 · `b` 切换检测目标（双目标/篮筐/篮球） · `p` 切换 3D 叠加 · `d` 切换深度画中画 · `k` 切换篮球卡尔曼滤波 · `t` 切换篮板稳像 · `c` 切换摄像头 · `m` 镜像 · `s` 截图 · `Space` 暂停。

---

## 配置文件（`configs/rimsight.yaml`）

实物尺寸、相机内参、3D 解算策略、跟踪滤波、网络端口与录制选项均集中维护在 [`configs/rimsight.yaml`](configs/rimsight.yaml)，支持手动编辑或在 Web 控制台修改后点击 **Save YAML** 持久化：

- `physical.backboard_width_m` / `backboard_height_m`：篮板宽高（米）
- `physical.rim_height_from_bottom_m`：篮圈安装平面距离篮板底边的高度（米，留空时回退 `hoop_offset_ratio`）
- `physical.rim_center_offset_m`：篮圈中心相对篮板平面的外伸距离（米）
- `physical.rim_radius_m` / `ball_radius_m`：篮圈半径与篮球半径（米）

---

## 批量推理与模型微调

```bash
# 批量图片推理与 JSON 导出
uv run rimsight-predict --source path/to/images --out-dir runs/pose/predictions --mode both

# 重新准备数据集与微调训练
uv run rimsight-prepare-hoop --src Backboard-Segmentation.v1i.yolo26 --dst datasets/hoop_pose
uv run rimsight-train-hoop --model yolo26s-pose.pt --data datasets/hoop_pose/data.yaml --epochs 160
uv run rimsight-prepare-ball --src-dir datasets/basketball --dst datasets/ball_det
uv run rimsight-train-ball --model yolo26n.pt --data datasets/ball_det/data.yaml --epochs 120
```

---

## 项目结构

```text
rimsight/
├── pyproject.toml                     # 包元数据、可选 zed extra、CLI 入口
├── uv.lock                            # 跨平台依赖锁定
├── configs/
│   ├── rimsight.yaml                  # 核心配置：通用相机选择、实物尺寸、3D 解算、跟踪、网络与录制
│   └── cameras/zed.yaml               # 独立的 ZED 2i 专属硬件配置文件（深度模型/精度/置信度/ISP）
├── docs/PROTOCOL.md                   # 跨项目通信协议、RPC、录制与 Web API 文档
├── weights/
│   ├── hoop-yolo26s-pose.pt           # 篮板 4 角点 + 根部关键点模型
│   └── ball-yolo26n.pt                # 轻量篮球检测模型
└── src/rimsight/
    ├── __init__.py                    # 顶层统一 Python API 导出
    ├── config.py                      # YAML 配置数据模型与热更新/原子写回
    ├── pipeline.py                    # 统一 Scene3DPipeline 流水线
    ├── perception/                    # 2D 检测与跟踪（篮筐/篮球对称，支持 PyTorch 与原生 TensorRT .engine）
    │   ├── hoop.py                    # 篮板检测、几何校验与 One-Euro 稳像
    │   └── ball.py                    # 篮球检测、遮挡整圆补全与高动态 2D 卡尔曼
    ├── inference/                     # 独立解耦的原生 TensorRT 部署模块（零 PyTorch CUDA 依赖）
    │   ├── native/trt_runner.cpp      # 兼容 TensorRT 8.x (JetPack 5) 与 10.x 的 C-ABI 封装
    │   ├── trt_runtime.py             # 自动编译 libtrt_runner.so / trtexec / ctypes 推理器
    │   └── yolo_post.py               # 纯 NumPy YOLO26 预处理与 Detect/Pose 解码
    ├── geometry/                      # 3D 解算与 3D 跟踪
    │   ├── pnp.py                     # robot_z_up 坐标转换、单目 PnP 与 3D 渲染
    │   ├── depth.py                   # 透明篮板 RANSAC、Hybrid 融合与篮球深度补偿
    │   └── tracker3d.py               # 3D 刚体 (One-Euro+SLERP) 与 3D 篮球卡尔曼
    ├── sources/                       # 解耦相机采集层
    │   ├── base.py                    # CameraProvider / RGBDFrame 抽象接口
    │   ├── discovery.py               # 跨平台摄像头枚举（自动跳过 iPhone / OBS）
    │   ├── opencv_source.py           # 单目 OpenCV 源
    │   ├── zed/                       # 解耦的 ZED 2i 子模块 (惰性 pyzed + 深度/ISP 硬件配置)
    │   └── replay_source.py           # 离线 RGB-D (.npz) / 视频回放源
    ├── runtime/                       # 后台服务、发布、录制与 Web
    │   ├── service.py                 # 多线程后台推理/发布/录制/热切换编排
    │   ├── publishers.py              # ZMQ PUB / UDP 广播发布器
    │   ├── recorder.py                # 异步 JSONL + MP4 + RGB-D 录制器
    │   ├── web.py                     # FastAPI + 同步二进制 WebSocket 后端
    │   └── web_static/                # 浅色极简 Canvas 前端 (index.html / style.css / app.js)
    ├── training/                      # 数据准备、模型微调与 TensorRT 导出
    │   ├── prepare_hoop.py / train_hoop.py
    │   ├── prepare_ball.py / train_ball.py
    │   └── export_trt.py              # TensorRT FP16 / ONNX 导出
    └── cli/                           # 命令行入口
        ├── server.py                  # rimsight-server
        ├── live.py                    # rimsight-live
        ├── listen.py                  # rimsight-listen
        ├── ctl.py                     # rimsight-ctl
        └── predict.py                 # rimsight-predict
```
