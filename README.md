# RimSight

基于 **YOLO26** 的双目标 3D 视觉定位与遥测服务，实时输出**篮板/篮筐（6-DoF 刚体）**与**篮球（3-DoF 标记点）**在相机坐标系下的三维状态，适用于 Linux CUDA、Jetson Orin（ZED 2i）与 macOS 单目平台。

## 功能概览

- **双目标检测与跟踪**：YOLO26s-Pose 检测篮板四角与篮圈根部，YOLO26n 检测篮球并支持遮挡整圆补全，配备 2D/3D 平滑与高动态卡尔曼滤波。
- **3D 位置与姿态解算**：支持双目稀疏极线匹配与 IMU 重力约束的 Stereo-PnP、RGB-D 深度融合与单目 PnP 多种解算模式，适配 ZED 2i、OpenCV 单目摄像头与离线会话回放。
- **实时广播与远程控制**：通过 ZMQ `PUB`（默认 `:5560`）与可选 UDP（`:9000`）发布 JSON 定位数据，支持多目标单选与防跳变过滤；提供 ZMQ `REP`（`:5561`）远程控制接口与异步数据录制。
- **Web 控制台**：局域网实时画面与 3D 矢量叠加、端到端链路延迟监控、在线调参及配置持久化（默认 `:8080`）。
- **TensorRT 推理**：支持导出静态 ONNX 并编译本机原生 TensorRT FP16 引擎，权重更新时自动检测并提示重编。

---

## 坐标系约定

所有三维输出均定义在相机自身的 **`robot_z_up`** 坐标系中：

- **坐标轴**：`+X` 前方、`+Y` 左侧、`+Z` 上方
- **位置单位**：米（`m`）
- **刚体姿态**：单位四元数 `[w, x, y, z]`
- **篮筐原点**：篮圈中心

数据协议、RPC 指令与 Web API 规范见 [`docs/PROTOCOL.md`](docs/PROTOCOL.md)。

---

## 安装

环境依赖通过 [`uv`](https://docs.astral.sh/uv/) 管理。如尚未安装 `uv`：

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

安装项目依赖：

```bash
# 通用安装（macOS / OpenCV 单目）
uv sync

# Linux x86_64 / JetPack 6（ZED SDK 5.5.x）
uv sync --extra zed-sdk-5-5

# Jetson Orin / JetPack 5.1.1（ZED SDK 5.0.x）
uv sync --extra zed-sdk-5-0
```

激活 `.venv` 后可直接运行 `rimsight` 命令；使用 `uv run` 时在 ZED 主机上附带对应 extra：

```bash
uv run --frozen --extra zed-sdk-5-0 rimsight server --backend zed
```

---

## 快速开始

### 启动服务

```bash
# ZED 2i 完整服务（ZMQ :5560 / RPC :5561 / Web UI :8080）
rimsight server --backend zed

# 无 Web 控制台的纯后台模式
rimsight server --backend zed --no-web

# 单目摄像头
rimsight server --backend opencv --source auto

# 回放已录制的会话目录
rimsight server --backend replay --source recordings/<session>
```

### TensorRT 加速（Jetson Orin / Linux CUDA）

```bash
# 在目标设备上导出 ONNX 并编译原生 TensorRT FP16 引擎
rimsight export --format trt-native --target all
```

编译生成的 `.engine` 文件位于 `weights/` 目录，`rimsight server` 启动时会自动加载。

### 订阅数据与远程控制

```bash
# 查看实时 ZMQ 定位流
rimsight listen --address tcp://127.0.0.1:5560

# 远程查询状态、启停录制与修改配置
rimsight ctl --address tcp://<SERVER_IP>:5561 status
rimsight ctl --address tcp://<SERVER_IP>:5561 record-start --tag exp1
rimsight ctl --address tcp://<SERVER_IP>:5561 record-stop
rimsight ctl --address tcp://<SERVER_IP>:5561 config-set network.broadcast_single_target=true
rimsight ctl --address tcp://<SERVER_IP>:5561 save-config
```

---

## 命令行参考

```bash
rimsight --help                # 命令总览
rimsight <command> --help      # 子命令参数说明
rimsight --version             # 版本信息
rimsight man                   # 手册页（支持 `man rimsight`）
```

| 命令 | 说明 |
| --- | --- |
| `rimsight server` | 启动后台感知、ZMQ/UDP 广播、RPC 控制、录制与 Web 控制台 |
| `rimsight live` | 启动本地 OpenCV 预览窗口或列举摄像头（`--list-cameras`） |
| `rimsight ctl` | 向运行中的服务发送 ZMQ RPC 控制命令 |
| `rimsight listen` | 订阅并打印 ZMQ `PUB` 或 UDP 定位数据流 |
| `rimsight predict` | 对图片或目录执行离线推理并导出标注结果与 JSON |
| `rimsight export` | 导出静态 ONNX 并编译本机 TensorRT FP16 引擎 |
| `rimsight annotate {hoop\|ball}` | 启动网页端手动标注工具（篮板四角 / 篮球圆框） |
| `rimsight prepare {hoop\|ball}` | 构建 YOLO26 训练数据集 |
| `rimsight train {hoop\|ball}` | 微调篮板（YOLO26s-Pose）或篮球（YOLO26n）模型 |
| `rimsight man [command]` | 显示手册页或指定子命令帮助 |

---

## 配置

- **[`configs/rimsight.yaml`](configs/rimsight.yaml)**：相机源、篮板与篮球物理尺寸（`physical`）、3D 解算模式（`solver`）、检测与跟踪参数（`detection` / `tracking`）、网络端口与广播单目标防跳变筛选（`network`）、录制选项（`recording`）。
- **[`configs/cameras/zed.yaml`](configs/cameras/zed.yaml)**：ZED 2i 硬件参数，包括分辨率、帧率、深度模式（`NONE` / `NEURAL_LIGHT` / `NEURAL` / `NEURAL_PLUS`）、精度、置信度阈值、双目右图采集、IMU 与图像 ISP 设置。

两份配置均可直接编辑，或在 Web 控制台中修改并保存。

---

## 标注与训练

```bash
# 网页标注
rimsight annotate hoop --dir datasets/backboard/SLAI_labeled --port 8090
rimsight annotate ball --dir datasets/basketball/ball_ee_labeled --port 8092

# 数据准备与微调
rimsight prepare hoop --multi-root datasets/backboard --dst datasets/hoop_pose
rimsight train hoop --model yolo26s-pose.pt --data datasets/hoop_pose/data.yaml

rimsight prepare ball --src-dir datasets/basketball --dst datasets/ball_det
rimsight train ball --model yolo26n.pt --data datasets/ball_det/data.yaml
```

---

## 目录结构

```text
rimsight/
├── pyproject.toml                   # 项目元数据与依赖配置
├── configs/
│   ├── rimsight.yaml                # 运行与物理尺寸配置
│   └── cameras/zed.yaml             # ZED 2i 硬件配置
├── docs/
│   ├── PROTOCOL.md                  # 通信协议、RPC、录制与 Web API 文档
│   └── man/rimsight.1               # man(1) 手册页
├── weights/
│   ├── hoop-yolo26s-pose.pt         # 篮板/篮筐模型权重
│   └── ball-yolo26n.pt              # 篮球模型权重
└── src/rimsight/
    ├── config.py                    # 配置模型与 YAML 读写
    ├── pipeline.py                  # 2D 检测与 3D 解算主流程
    ├── perception/                  # 篮板与篮球 2D 检测与跟踪
    ├── inference/                   # 原生 TensorRT C-ABI 运行时与后处理
    ├── geometry/                    # PnP、双目 Stereo-PnP、深度融合与 3D 滤波
    ├── sources/                     # 相机源抽象与实现（opencv / replay / zed）
    ├── runtime/                     # 后台服务、目标筛选、发布、录制与 Web 控制台
    ├── training/                    # 标注、数据准备、模型训练与 TensorRT 导出
    └── cli/                         # 命令行入口与各子命令实现
```
