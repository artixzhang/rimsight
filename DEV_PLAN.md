# RimSight 3D 视觉定位与数据发布服务 — 开发方案与阶段路线图（临时文档）

> 本文档用于对齐整体系统架构、数据协议、坐标系、性能目标（≥50 Hz）与分阶段交付计划，开发完成后可归档或删除。

---

## 1. 目标定位与运行环境

RimSight 将演进为一个**后台运行的 3D 视觉感知与数据发布服务**（Headless 友好），同时提供**局域网 Web 可视化与在线配置面板**，面向 Unitree G1（Jetson Orin）及独显 Linux 主机部署，并保留跨平台（macOS / Linux）单目开发与 PnP 测试能力。

| 维度 | 约定 |
| --- | --- |
| **检测目标** | 1) **篮筐 / 篮板**（6-DoF 刚体：位置 + 四元数）<br>2) **篮球**（3-DoF 标记点：仅位置，无旋转） |
| **世界坐标系** | 以**相机所在坐标系**为准，采用机器人右手系：**`+X` 向前、`+Y` 向左、`+Z` 向上**（`robot_z_up`，与 `RoboJuDo` 一致） |
| **物理单位** | **米 (`m`)**（与 `RoboJuDo` `position_unit: "m"` 一致） |
| **四元数顺序** | **`wxyz`**（单位四元数，默认 `[1, 0, 0, 0]`，与 `RoboJuDo` `quat_order: "wxyz"` 一致） |
| **性能目标** | 核心检测 + 3D 解算 + 数据发布链路 **≥ 50 Hz**（Jetson Orin / Linux CUDA，支持 TensorRT FP16） |
| **平台支持** | ZED 2i：Linux（Jetson Orin / 独显 PC）；单目相机 + PnP + Web UI：Linux / macOS 跨平台（不考虑 Windows） |

---

## 2. 总体解耦架构

```mermaid
flowchart LR
    subgraph Input["1. 采集层 (CameraProvider)"]
        ZED["ZED 2i (pyzed 惰性导入)"]
        MONO["单目相机 (OpenCV / AVFoundation / V4L2)"]
        REPLAY["离线录制回放 (.svo2 / 本地 RGB-D 包)"]
    end

    subgraph Detect["2. 2D 感知层"]
        HOOP["HoopDetector (YOLO26s-Pose 篮板4角+根部)"]
        BALL["BallDetector (YOLO26n/s 篮球检测+圆心)"]
    end

    subgraph Solve["3. 3D 解算与跟踪层"]
        HSOLVE["Backboard3DSolver\n(纯深度平面 / 纯PnP / 融合)"]
        BSOLVE["Ball3DSolver\n(深度射线补偿 / 单目PnP / 遮挡补全)"]
        TRK["HoopTracker (One-Euro)\nBallTracker (可配置 Kalman Filter)"]
    end

    subgraph Output["4. 服务与输出层"]
        ZMQ["ZMQ PUB 主发布器 (默认 ≥50Hz, 兼容 RoboJuDo)"]
        UDP["可选 UDP 广播/单播发布器"]
        REC["异步数据录制器 (JSONL + 视频/深度)"]
        WEB["局域网 Web 服务 (FastAPI + WebSocket + Canvas 前端)"]
    end

    Input --> Detect --> Solve
    HSOLVE --> TRK
    BSOLVE --> TRK
    TRK --> ZMQ
    TRK --> UDP
    TRK --> REC
    TRK --> WEB
```

### 2.1 50 Hz 异步流水线设计
为确保在 Jetson Orin / Linux PC 上稳定跑满 **≥ 50 Hz**：
1. **采集线程**：独立拉取最新 `RGBDFrame`（ZED 2i 使用 `HD720 @ 60fps` + `NEURAL`/`PERFORMANCE` 深度模式，单帧覆写最新槽位，绝不积压旧帧）。
2. **主推理与发布线程**：
   - 支持 **TensorRT FP16 (`.engine`)** 导出与自动加载（Orin 上 `YOLO26n` + `YOLO26s-pose` 合计可在 10–15 ms 内完成）。
   - **稀疏 ROI 反投影**：绝不对整幅深度图做全图点云转换，仅对篮板边框采样带与篮球内圈（几百个像素）做局部 3D 反投影（CPU 耗时 `< 0.3 ms`）。
   - 算完立刻通过 UDP 发出当前帧数据，不被 Web 编码或磁盘 I/O 阻塞。
3. **Web 推流线程（按需工作）**：仅当有浏览器接入时才以 20–30 Hz 推送 JPEG + 元数据；无客户端连接时零编码开销。
4. **异步录制线程**：通过有界队列将 3D 帧数据（JSONL）与可选视频/深度帧异步落盘，避免卡顿主循环。

---

## 3. 核心模块详细设计

### 3.1 相机抽象与 ZED SDK 解耦 (`src/rimsight/sources/`)
- 统一接口 `CameraProvider`，每帧返回 `RGBDFrame`：
  - `timestamp_ns: int`
  - `color_bgr: np.ndarray` `(H, W, 3)`
  - `depth_m: np.ndarray | None` `(H, W)` float32（与 RGB 对齐，无效值为 `NaN`）
  - `intrinsics: CameraIntrinsics` (`fx, fy, cx, cy, width, height, dist_coeffs`)
- 实现类：
  - `OpenCVSource`：支持 macOS（沿用现有智能选摄像头，自动跳过 iPhone 隔空 / OBS）与 Linux V4L2，加载配置文件中的单目内参（或默认估算内参），`depth_m = None`。
  - `ZedSource`：运行时惰性导入 `pyzed.sl`，主包不强依赖 ZED SDK；支持后续无缝接入 `RealSenseSource` / `OrbbecSource`。
  - `ReplaySource`：回放录制数据，用于离线复现与算法调参。

### 3.2 光学坐标系 → 机器人坐标系转换
OpenCV / ZED 图像光学坐标系为 $(x_o\text{ 右}, y_o\text{ 下}, z_o\text{ 前})$，转换到机器人相机坐标系 $(x_r\text{ 前}, y_r\text{ 左}, z_r\text{ 上})$：
$$x_r = z_o,\quad y_r = -x_o,\quad z_r = -y_o$$
旋转矩阵同步通过正交基变换 $\mathbf{R}_{\text{robot}} = \mathbf{T}_{\text{opt}\to\text{robot}}\,\mathbf{R}_{\text{opt}}$ 转换，并统一输出单位四元数 **`wxyz`**。

### 3.3 3D 解算策略与独立可编辑配置文件 (`configs/rimsight.yaml`)
提供一份人类可直接编辑、且前端可在线修改并保存的 YAML 配置文件，涵盖：
- 相机来源、分辨率、目标帧率、单目内参标定值；
- 开关项：`depth_enabled`、`pnp_enabled`、`use_physical_size_prior`、`occlusion_completion`；
- 实物尺寸配置（可随时按现场实测修改）：
  - `backboard_width_m` / `backboard_height_m`（如标准 `1.80 × 1.05`，或实验室小篮板实测值）
  - `rim_center_offset_m`（篮筐中心相对篮板平面的外伸距离，标准约 `0.375 m`）
  - `rim_radius_m`（篮筐半径，标准 `0.225 m`，用于前端 3D 篮筐渲染）
  - `ball_radius_m`（标准 7 号球 `0.123 m`）

#### (A) 篮筐 / 篮板 3D 解算（输出 6-DoF 刚体）
支持 3 种可切换模式：
1. **纯深度模式 (`depth_only`，不依赖篮板物理尺寸配置)**：
   - **针对透明玻璃/亚克力篮板的抗穿深采样**：优先沿 YOLO 检出的 4 条外边框窄带 + 底部边框/篮筐底座采样深度点云（避免在透明玻璃中心穿深到后墙），通过前景聚类 + RANSAC 拟合 3D 平面与指向相机侧的单位法向量 $\mathbf{n}$；
   - 将 `hoop` 根部点反投影到平面得到 $\mathbf{P}_{\text{root}}$，沿法向 $\mathbf{n}$ 偏移 `rim_center_offset_m`（或按配置比例）得到篮筐中心 $\mathbf{P}_{\text{rim}}$；
   - 由平面水平边、竖直向上轴与法向 $\mathbf{n}$ 正交化构造右手姿态四元数。
2. **纯单目 PnP 模式 (`pnp_only`，支持 macOS / 普通单目摄像头)**：
   - 利用配置文件中的 `backboard_width_m × backboard_height_m` 与 YOLO 4 角点执行 `cv2.solvePnP`（IPPE / SQPNP），直接解算篮板 6-DoF 位姿与篮筐 3D 中心。
3. **深度 + PnP 融合模式 (`hybrid`，默认推荐当深度与尺寸同时可用时)**：
   - 用 PnP 约束/稳健化透明玻璃上的平面法向与旋转，用深度锚定真实尺度与平移，并在深度穿深异常时自动回退保护。

#### (B) 篮球 3D 解算（输出 3-DoF 标记点，无旋转）
1. **深度模式**：在检测圆内圈 40%–50% 核心区域取稳健深度中位数得到表面点 $\mathbf{P}_{\text{surf}}$；沿单位视线方向 $\hat{\mathbf{u}}$ 补偿半径得到球心：
   $$\mathbf{P}_{\text{center}} = \mathbf{P}_{\text{surf}} + R \cdot \hat{\mathbf{u}}$$
   - 当未开启 `use_physical_size_prior` 时，由图像视半径 $r_{\text{px}}$ 与表面深度 $Z_s$ 自洽估计半径 $R \approx \frac{r_{\text{px}} Z_s}{f - r_{\text{px}}}$；
   - 当开启 `use_physical_size_prior` 时，使用配置的 `ball_radius_m`（如 `0.123 m`），可大幅提升遮挡与远距离稳定性。
2. **纯单目模式**：基于配置球半径 $R$ 与检测完整视半径 $r_{\text{px}}$ 推算 $Z \approx f \cdot R / r_{\text{px}}$ 并沿射线解算 3D 球心。
3. **遮挡完整圆补全**：当球被手/篮筐/网部分遮挡导致外接框残缺时，结合已知 $r_{\text{px}} = f \cdot R / Z$（或框长短边未截断轴 + 局部圆弧边缘拟合）重建完整圆形与真实圆心。
4. **可配置篮球卡尔曼滤波（`BallKalmanFilter`）**：
   - 在 `configs/rimsight.yaml` 与 Web 前端均支持一键开关与调参；
   - 支持 **2D 图像平面滤波**（状态 `[cx, cy, r, vx, vy, vr]`，无深度相机时直接生效）与 **3D 机器人坐标系滤波**（状态 `[x, y, z, vx, vy, vz]`，可选开启重力加速度先验 $a_z = -9.81\text{ m/s}^2$ 适配投篮抛物线轨迹）；
   - 同时输出平滑后的位置与瞬时三维速度，并在穿网/过手短暂遮挡（1–5 帧）时平滑预测外推，避免坐标断帧与跳变。

---

### 3.4 数据广播协议（ZMQ PUB 为主，可选 UDP，语义兼容 NOKOV / RoboJuDo）

- **主传输（推荐默认）**：**ZMQ `PUB`**（底层基于 TCP，如 `tcp://*:5560`，配置 `SNDHWM=1` 发送端丢弃积压旧帧 + 接收端 `CONFLATE=1` 只取最新帧）。
  - 与 `/home/artix/Projects/RoboJuDo/robojudo/transport/zmq_json.py` 完全一致，支持断线自动重连、多客户端同时订阅、天然消息分帧；在 Orin 本机或有线局域网下延迟 `< 0.3 ms`，可轻松跑满 ≥50 Hz 甚至更高频率。
- **可选轻量传输**：**原生 UDP**（单播/广播/组播，默认关闭，按需通过配置启用），适合极简无依赖（不装 `pyzmq`）或弱 Wi-Fi 下绝对零重传阻塞的场景。
- **统一 JSON 数据包格式（v1）**：同时包含通用的 `rigid_bodies` + `markers` 数组（对齐动捕习惯）以及顶层快捷字段（便于单目标消费）：

```json
{
  "schema_version": 1,
  "frame": "camera",
  "axes": "robot_z_up",
  "position_unit": "m",
  "quat_order": "wxyz",
  "seq": 1024,
  "timestamp": 1733720000.123456,
  "solver_mode": "hybrid",
  "rigid_bodies": [
    {
      "id": 1,
      "name": "basket",
      "valid": true,
      "position": [3.820, -0.120, 0.450],
      "orientation": [0.985, 0.010, -0.150, 0.020],
      "conf": 0.91,
      "last_update_time": 1733720000.123456
    }
  ],
  "markers": [
    {
      "id": 101,
      "name": "ball",
      "valid": true,
      "position": [2.650, 0.340, -0.100],
      "radius_m": 0.123,
      "conf": 0.88,
      "occluded": false,
      "last_update_time": 1733720000.123456
    }
  ],
  "basket_status": "valid",
  "basket": {
    "position": [3.820, -0.120, 0.450],
    "orientation": [0.985, 0.010, -0.150, 0.020],
    "valid": true,
    "last_update_time": 1733720000.123456
  },
  "ball_status": "valid",
  "ball": {
    "position": [2.650, 0.340, -0.100],
    "orientation": [1.0, 0.0, 0.0, 0.0],
    "valid": true,
    "last_update_time": 1733720000.123456
  }
}
```

> 说明：标记点 `markers` 仅包含三维 `position`（无旋转）；顶层 `ball` 兼容字段保留单位四元数 `[1, 0, 0, 0]` 以便直接复用 RoboJuDo 的监控脚本。

---

### 3.5 局域网 Web 可视化与在线配置面板（独立端口，如 `:8080`）

- **前后端分离**：后端 FastAPI + WebSocket 提供实时视频帧、结构化检测/3D 元数据与 REST 配置接口；前端为现代简洁的单页应用（HTML5 `<canvas>` 高分矢量渲染，无需重型编译链）。
- **画面视觉效果**：
  - **篮球**：半透明橙色完整圆形遮罩（遮挡时自动补全整圆，虚线提示遮挡补全状态）+ 中心十字 + 最终 3D 坐标 `(X, Y, Z) m`；
  - **篮板**：淡蓝色半透明四边形遮罩 + 4 角点标记；
  - **篮筐**：基于解算 3D 位姿与篮筐半径投影绘制的 **3D 透视篮筐圆环与支架图形** + 篮筐中心 3D 坐标 `(X, Y, Z) m`（可选叠加局部 RGB 三轴）；
  - **深度图层**：支持一键切换 RGB / 深度伪彩图 / 并排视图。
- **在线配置与录制控制**：
  - 摄像头选择（内置 / USB / ZED / 回放文件）、分辨率与镜像；
  - 实时开关：深度解算、PnP 解算、物理尺寸先验、遮挡补全、时序平滑；
  - 实物尺寸参数在线编辑与“保存到配置文件”；
  - UDP/ZMQ 发布状态与数据录制（开始 / 停止 / 文件列表）。

---

## 4. 分阶段开发计划（Roadmap）

### Phase 1：篮球识别与 2D 跟踪（✅ 已完成）
- [x] **1.1 融合清洗 `datasets/basketball` 三个已下载数据集**（[prepare_ball.py](src/rimsight/prepare_ball.py)）：
  - `Basketball.v1i.yolo26.zip` + `basketball.v2i.yolo26.zip`（还原至 `640×480` 圆形比例）+ `Basketball.v5i.yolo26.zip`（按前缀去重 + 球场空背景）；
  - 去重 402 张跨集重复防止泄漏，并加入 65 张 COCO 非球类真实背景图 + 45 张橙色安全帽/灯具硬负样本（最终 `train=3,247 / val=168 / test=452`）。
- [x] **1.2 训练轻量篮球模型 `weights/rimsight-ball-yolo26n.pt`**（[train_ball.py](src/rimsight/train_ball.py)，仅 `5.5 MB`）：
  - 452 张留出测试集：`P=95.9%`, `R=95.7%`, `mAP50=96.7%`, `mAP50-95=71.6%`；
  - 实验室实拍图 1（含两顶亮橙色安全帽）甚至在 `conf=0.15` 下仍 **0 误检**；室外实拍图 3 空中篮球 `conf=0.865`；
  - `1280×720` 双模型（篮板+篮球+双跟踪器）在 RTX 4090 上实测 **`161.2 FPS`（6.20 ms/帧）**。
- [x] **1.3 实现 `BallDetector` + 可配置 `BallKalmanTracker`（2D 卡尔曼滤波 + 遮挡整圆补全）与双目标实时集成**（[ball.py](src/rimsight/ball.py)、[live.py](src/rimsight/live.py)、[predict.py](src/rimsight/predict.py)）。

### Phase 2：配置系统、相机抽象层与单目 PnP（✅ 已完成）
- [x] **2.1 引入 `configs/rimsight.yaml` 可编辑配置系统**（[config.py](src/rimsight/config.py)、[configs/rimsight.yaml](configs/rimsight.yaml)）：涵盖实物尺寸、相机内参、解算开关、跟踪/高动态卡尔曼参数与网络端口，支持热更新与原子写回。
- [x] **2.2 抽象 `CameraProvider` 接口**（[sources/base.py](src/rimsight/sources/base.py)、[opencv_source.py](src/rimsight/sources/opencv_source.py)、[replay_source.py](src/rimsight/sources/replay_source.py)）：统一产出 `RGBDFrame`，为 Phase 3 惰性接入 `ZedSource` 留好工厂入口。
- [x] **2.3 实现独立单目 PnP 3D 解算器并集成实时渲染**（[geometry3d.py](src/rimsight/geometry3d.py)、[live.py](src/rimsight/live.py)）：IPPE 平面 4 角点 PnP + 篮球单目球径 3D 解算，严格输出机器人坐标系（`+X前/+Y左/+Z上`、`m`、`wxyz`），合成闭环误差 `< 0.001 mm / < 0.001°`，并在 `rimsight-live` 中实时叠加 3D 透视篮筐图形与三维坐标（按 `p` 可切换）。
- [x] **顺带修复 Phase 1 高动态篮球卡尔曼延迟**：将 `process_noise_pos` 修正为真实加速度方差量级（`2.0e6 (px/s²)²`）并加入自适应新息增益（NIS 突变抬升协方差），在 `30 FPS / 1400 px/s` 急抛+弹地压测中平均延迟降至 `0.10 px`、弹地帧延迟 `0.00 px`。

### Phase 3：ZED 2i 深度接入与透明篮板 3D 解算（✅ 已完成）
- [x] **3.1 实现惰性解耦的 `ZedSource`**（[zed_source.py](src/rimsight/sources/zed_source.py)）：运行时按需导入 `pyzed.sl`（兼容 ZED SDK 4.x/5.x，不强绑包依赖），支持实时 USB、`SN` 序列号、`.svo`/`.svo2` 离线回放与局域网流，自动输出左目 BGR + 米制对齐深度图（异常值归 `NaN`）+ 出厂校正内参。
- [x] **3.2 实现深度 RANSAC 与 Hybrid 3D 解算器**（[depth_solver.py](src/rimsight/depth_solver.py)）：
  - **透明篮板抗穿深**：仅沿外边框窄带与篮筐底座采样前景点云，经确定性 RANSAC + SVD 平面拟合与射线求交，**纯深度模式（不依赖任何篮板尺寸配置）**在 11.5m 透视背景墙压测下误差 `2.37 cm / 0.11°`；`hybrid` 融合模式内置玻璃穿深保护（`hybrid_pnp_guard`）；
  - **篮球深度射线补偿**：取球内圈 45% 核心第 30 百分位深度并沿单位视线补偿球半径（支持配置尺寸先验与无尺寸纯深度双模式），误差 `0.14 cm`，遮挡时反算真实像素半径补全整圆。
- [x] **3.3 实现 3D 跟踪器、统一 `Scene3DPipeline` 与 TensorRT 导出**（[tracker3d.py](src/rimsight/tracker3d.py)、[pipeline.py](src/rimsight/pipeline.py)、[export_trt.py](src/rimsight/export_trt.py)、[live.py](src/rimsight/live.py)）：含 `RigidBody3DTracker`（One-Euro + 四元数 SLERP）、高动态 `Ball3DKalmanTracker`（60Hz 抛物线噪声压半至 `2.54 cm`）、`rimsight-live` 深度画中画（`d` 键）与 `rimsight-export` TensorRT FP16 导出工具。

### Phase 4：后台数据发布服务与数据录制（✅ 已完成）
- [x] **4.1 实现 `ZmqPublisher`（默认主发布器，原生兼容 RoboJuDo）与可选 `UdpPublisher`**（[publishers.py](src/rimsight/publishers.py)、[service.py](src/rimsight/service.py)、[server.py](src/rimsight/server.py)、[listen.py](src/rimsight/listen.py)），新增 ZMQ `REP` 远程控制 RPC（`5561` 端口）与 `rimsight-ctl` 命令行工具（[ctl.py](src/rimsight/ctl.py)）。
- [x] **4.2 实现异步数据录制器（`AsyncRecorder`）**（[recorder.py](src/rimsight/recorder.py)）：后台独立写线程零阻塞录制 `frames.jsonl` + `video.mp4` + 可选 `rgbd/*.npz`（可直接由 `ReplaySource` 离线回放），并在广播帧中嵌入轻量 `recording` 状态块。
- [x] **4.3 编写跨项目网络协议与调用规范文档**：[docs/PROTOCOL.md](docs/PROTOCOL.md)（完整覆盖坐标系/单位/四元数、数据包字段、远程控制 RPC、录制目录结构及 Python/C++ 客户端示例），并直接用 `RoboJuDo` 的 `ZmqJsonClient` 通过端到端联调测试。

### Phase 5：局域网 Headless Web 可视化与配置前端（✅ 已完成）
- [x] **5.1 后端 FastAPI + WebSocket 服务**（[web.py](src/rimsight/web.py)、[pipeline.py](src/rimsight/pipeline.py)、[service.py](src/rimsight/service.py)、[server.py](src/rimsight/server.py)）：独立端口（默认 `0.0.0.0:8080`），同步二进制帧协议 `[4B len][JSON][JPEG]`，无浏览器连接时零 JPEG 编码开销，支持相机源在线热切换、参数实时热更新与 YAML 原子写回、录制启停与会话查询，并同步补充至 [docs/PROTOCOL.md](docs/PROTOCOL.md)。
- [x] **5.2 前端 Canvas 可视化界面**（[index.html](src/rimsight/web_static/index.html)、[style.css](src/rimsight/web_static/style.css)、[app.js](src/rimsight/web_static/app.js)）：暗色极简现代布局，高分 `<canvas>` 实时矢量渲染——篮板淡蓝色半透明遮罩与角点、3D 透视篮筐圆环/网兜/支架/三轴与坐标徽章、篮球橙色半透明完整圆遮罩（遮挡补全/卡尔曼预测自动虚线提示）与坐标徽章；支持 RGB / Depth / Split 视图切换、3D 刚体/标记点遥测、录制控制、物理尺寸与解算开关在线调参及一键复制 ZMQ/UDP/RPC 端点。

---

## 5. Phase 1 篮球数据集需求说明（便于自行搜集或筛选）

如果你打算从 Roboflow Universe / Kaggle 等平台挑一批篮球数据集，按以下标准筛选效果最好：

1. **标注格式**：YOLO 检测格式（`class xc yc w h`，单类 `basketball` 或可过滤出篮球类别的多类数据集，如含 `ball` / `basketball` / `rim`）。
2. **数据规模**：**1,500–4,000 张独立图片**即可训练出极强模型（不必贪大，避免同一视频连续抽帧高度重复）。
3. **场景多样性（关键）**：
   - 兼顾**室内场馆/实验室**与**室外球场**；
   - 包含**空中高速飞行（带运动模糊）**、**人手运球/持球（半遮挡）**、**过网/近篮筐（被网线或篮圈遮挡）**、**近大远小多尺度（画面占比 2%–35%）**；
   - 尽量包含多种外观篮球（经典橙棕皮球、深色/红白蓝花球、旧球），不要全都是白底电商图。
4. **负样本（我这边可以直接自动补充）**：
   - 会自动混入 COCO 非球类真实背景图 + 橙色圆状干扰物（安全帽、橘子、圆灯、人头等），专门避免把你实验室桌子上的橙色安全帽误检成篮球。
5. **Roboflow 导出小提示**：
   - 导出时**不要勾选** `Resize (Stretch)` 强行拉伸成正方形，也**不要勾选** 90° 旋转增广（直接导出原始未增广版本即可，由 `rimsight` 训练管道统一做高质量增广）。

> 确认完这份方案后，我们可以立即开始 **Phase 1（篮球检测）**：既可以先由我用预训练模型测基线 + 搜寻可用开源篮球数据集，也可以直接等你放好挑选的数据集 zip 后立刻开训。
