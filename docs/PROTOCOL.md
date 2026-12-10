# RimSight 网络数据协议与跨项目调用接口规范 (`schema_version: 1`)

本文档定义 `rimsight-server` 对外广播的 3D 视觉定位数据协议、远程控制 RPC 接口及离线录制文件格式，供下游机器人控制项目（如 `RoboJuDo`、ROS2 节点、C++ 控制器、MATLAB/Python 分析脚本）直接集成。

---

## 1. 坐标系、单位与四元数约定

所有三维数据均以**当前相机所在位置为坐标原点**，完全对齐 `RoboJuDo` 的 `robot_z_up` 约定：

| 项 | 约定 | 说明 |
| --- | --- | --- |
| **参考系 (`frame`)** | `camera` | 原点为相机左目（单目即主镜头）光心 |
| **坐标轴 (`axes`)** | `robot_z_up`（右手系） | **`+X` 向前（镜头光轴方向）、`+Y` 向左、`+Z` 向上** |
| **位置单位 (`position_unit`)** | `m`（米） | `float`，保留 5 位小数 |
| **四元数顺序 (`quat_order`)** | `wxyz` | 单位四元数 `[w, x, y, z]`，规范半球 `w >= 0`，单位旋转 `[1, 0, 0, 0]` |

### 篮筐刚体 (`basket`) 局部坐标系定义
- 刚体原点：**篮筐圆心**（位于篮板平面法向正前方 `rim_center_offset_m` 处，高度位于篮板底边上方 `rim_height_from_bottom_m` 处）；
- 局部 `+X_b`：篮板正面外法线（指向球场/投篮者方向）；
- 局部 `+Y_b`：篮板水平方向（从观察者视角的左上 `TL` 指向右上 `TR`）；
- 局部 `+Z_b`：篮板竖直向上方向（`BL → TL`）。

---

## 2. 端口与传输协议总览

| 通道 | 协议 | 默认端口 | 默认启用 | 用途 |
| --- | --- | --- | --- | --- |
| **实时数据流（主）** | **ZMQ `PUB`** (`tcp://*:5560`) | `5560` | **开启** | 高频单向广播每帧 3D 刚体与标记点，与 `RoboJuDo` `ZmqJsonClient` 原生兼容 |
| **远程控制 RPC** | **ZMQ `REP`** (`tcp://*:5561`) | `5561` | **开启** | 请求-响应接口：启停录制、查询状态、热更新配置、重置跟踪器 |
| **实时数据流（可选）** | **原生 UDP** (`udp://<host>:9000`) | `9000` | 关闭 | 极简无 ZMQ 依赖或广播/组播场景，发送与 ZMQ 完全相同的 UTF-8 JSON |
| **局域网 Web 前端** | HTTP / WebSocket (`0.0.0.0:8080`) | `8080` | **开启** | 局域网浏览器画面查看（Canvas 遮罩 + 3D 篮筐）、在线配置与一键录制 |

> **防积压机制**：ZMQ 服务端设置 `SNDHWM=1` + `NOBLOCK`；建议订阅端设置 `zmq.CONFLATE = 1`（或循环非阻塞读空缓冲区只保留最新一帧），确保闭环控制永远拿到最新一帧。

---

## 3. 实时数据帧格式（ZMQ PUB / UDP）

每条消息为一帧紧凑 UTF-8 JSON（单帧消息，无 Topic 前缀，订阅端设 `SUBSCRIBE ""`）：

```json
{
  "schema_version": 1,
  "frame": "camera",
  "axes": "robot_z_up",
  "position_unit": "m",
  "quat_order": "wxyz",
  "seq": 1024,
  "frame_id": 1025,
  "timestamp": 1733720000.123456,
  "timestamp_ns": 1733720000123456789,
  "has_depth": true,
  "solver_mode": "hybrid",
  "recording": {
    "active": true,
    "session": "20261209_171000_lab_test",
    "frames": 420
  },
  "rigid_bodies": [
    {
      "id": 1,
      "name": "basket",
      "valid": true,
      "position": [3.82012, -0.12045, 0.45120],
      "orientation": [0.199141, 0.079718, 0.001095, 0.976722],
      "conf": 0.9125,
      "solver_used": "hybrid",
      "reproj_error_px": 2.41
    }
  ],
  "markers": [
    {
      "id": 101,
      "name": "ball",
      "valid": true,
      "position": [2.65120, 0.34010, -0.10230],
      "radius_m": 0.123,
      "conf": 0.884,
      "occluded": false,
      "solver_used": "depth_ray+kf3d"
    }
  ],
  "basket_status": "valid",
  "basket": {
    "position": [3.82012, -0.12045, 0.45120],
    "orientation": [0.199141, 0.079718, 0.001095, 0.976722],
    "valid": true,
    "last_update_time": 1733720000.123456
  },
  "ball_status": "valid",
  "ball": {
    "position": [2.65120, 0.34010, -0.10230],
    "orientation": [1.0, 0.0, 0.0, 0.0],
    "valid": true,
    "last_update_time": 1733720000.123456
  }
}
```

### 字段说明

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `schema_version` | `int` | 协议版本号，当前固定为 `1` |
| `seq` | `int` | 服务端发布序号（单调递增，从 `0` 开始） |
| `frame_id` | `int` | 相机采集帧号 |
| `timestamp` / `timestamp_ns` | `float` / `int` | Unix 时间戳（秒 / 纳秒） |
| `has_depth` / `has_stereo` / `has_gravity` | `bool` | 当前帧是否具备深度图、右目校正图像与 IMU 重力向量 |
| `solver_mode` | `string` | 当前生效解算方式（如 `stereo_pnp_gravity`、`pnp_gravity`、`stereo_pnp`、`pnp`、`depth_ransac`、`hybrid`、`stereo_ray+kf3d`、`depth_ray+kf3d`） |
| `sensors` | `object`（可选） | 当相机提供 IMU 或双目基线时输出：`gravity_opt[3]`（光学系单位重力向下向量）与 `stereo_baseline_m`（双目基线，单位米），随 `frames.jsonl` 逐帧落盘供离线回放 100% 复现 |
| `recording` | `object` | 轻量录制状态：`active`、`session`（当前会话名或 `null`）、`frames`（已落盘帧数） |
| `rigid_bodies` | `list<object>` | **6-DoF 刚体列表**（多篮筐时按置信度排序）。每项含 `id`, `name`, `valid`, `position[3]`, `orientation[4]`, `conf`, `solver_used` |
| `markers` | `list<object>` | **3-DoF 标记点列表**（仅位置、无旋转；多球时按置信度排序）。每项含 `id`, `name`, `valid`, `position[3]`, `radius_m`, `conf`, `occluded`, `solver_used` |
| `basket_status` / `basket` | `string` / `object` | 主篮筐顶层快捷字段（状态为 `"valid"` 或 `"missing"`），与 `RoboJuDo` 兼容 |
| `ball_status` / `ball` | `string` / `object` | 主篮球顶层快捷字段（`orientation` 固定为单位四元数 `[1,0,0,0]`），与 `RoboJuDo` 兼容 |

---

## 4. 远程控制 RPC 协议（ZMQ `REQ` → `REP`，默认端口 `5561`）

客户端使用 `zmq.REQ` 向 `tcp://<host>:5561` 发送 JSON 请求，服务端返回 JSON 响应（所有响应均含 `"ok": true | false`）。

### 4.1 支持的命令列表

| `cmd` | 请求示例 | 响应示例 |
| --- | --- | --- |
| `ping` | `{"cmd": "ping"}` | `{"ok": true, "pong": true, "timestamp": 1733720000.1}` |
| `status` | `{"cmd": "status"}` | `{"ok": true, "running": true, "fps": 60.2, "seq": 512, "camera": "...", "endpoints": [...], "recording": {...}, "basket_status": "valid", "ball_status": "missing"}` |
| `record_start` | `{"cmd": "record_start", "tag": "shot1", "record_video": true, "record_annotated": false, "record_rgbd": true, "rgbd_stride": 2}` | `{"ok": true, "already_active": false, "session": "20261209_171000_shot1", "session_dir": "recordings/20261209_171000_shot1"}` |
| `record_stop` | `{"cmd": "record_stop"}` | `{"ok": true, "was_active": true, "session": "...", "frames_written": 300, "dropped_frames": 0, "duration_s": 5.01, "avg_fps": 59.88}` |
| `get_config` | `{"cmd": "get_config"}` | `{"ok": true, "config": { ...完整 RimSightConfig... }}` |
| `patch_config` | `{"cmd": "patch_config", "patch": {"physical": {"backboard_width_m": 1.15}, "tracking": {"ball_kalman_enabled": false}}}` | `{"ok": true, "config": { ...更新后配置... }}` |
| `save_config` | `{"cmd": "save_config"}`（可选 `"path": "..."`） | `{"ok": true, "path": "configs/rimsight.yaml"}` |
| `reset_trackers` | `{"cmd": "reset_trackers"}` | `{"ok": true}` |

> 内置命令行工具：`rimsight-ctl --address tcp://<host>:5561 status`、`rimsight-ctl record start --tag test --rgbd`、`rimsight-ctl record stop`、`rimsight-ctl config set physical.rim_height_from_bottom_m=0.12`。

---

## 5. 局域网 Web HTTP / WebSocket 接口（默认端口 `8080`）

| 接口 | 方法 / 类型 | 说明 |
| --- | --- | --- |
| `/` | `GET` | 现代化单页 Web 控制台（Canvas 同步矢量渲染 + 在线配置面板） |
| `/ws/live?view=rgb\|depth\|split&fps=30` | `WebSocket` | 帧同步二进制流：`[4字节大端 uint32 JSON长度][UTF-8 几何与3D元数据][JPEG字节]`；无客户端连接时零编码开销 |
| `/api/status` | `GET` | 查询实时 FPS、序号、相机、设备、广播端点与录制状态 |
| `/api/cameras` | `GET` | 枚举当前宿主机可用摄像头及 ZED 可用状态 |
| `/api/config` | `GET` / `PATCH` | 读取或热更新运行配置（物理尺寸、深度/PnP 开关、置信度、卡尔曼开关等） |
| `/api/config/save` | `POST` | 将当前运行配置原子写回 `configs/rimsight.yaml` |
| `/api/camera/switch` | `POST` | 运行中热切换相机后端（`opencv` / `zed` / `replay`）与数据源 |
| `/api/camera/settings` | `GET` / `PATCH` | 获取或热更新当前相机后端专属子模块配置（如 ZED 2i 深度模型/精度/感知距离/置信度/ISP 亮度对比度曝光白平衡） |
| `/api/camera/settings/save` | `POST` | 将当前相机专属配置写回独立 YAML 文件（如 `configs/cameras/zed.yaml`） |
| `/api/camera/settings/reset` | `POST` | 重置相机子模块参数至默认值（可按 `section` 仅重置图像 ISP 参数） |
| `/api/record/start` / `/api/record/stop` | `POST` | 一键启停异步录制 |
| `/api/recordings` | `GET` | 列出最近录制会话元数据 |

---

## 6. 离线录制文件目录结构

每次调用 `record_start` 会在 `recording.output_dir`（默认 `recordings/`）下生成独立会话目录：

```text
recordings/20261209_171000_shot1/
├── session_meta.json      # 起止时间、相机信息、配置快照、总帧数、丢帧数、平均 FPS
├── frames.jsonl           # 每行一帧完整 JSON 数据包（与第 3 节广播格式完全一致）
├── video.mp4              # 可选：同步录制的原始或标注 RGB 视频
└── rgbd/                  # 可选（record_rgbd=true 时生成，可直接被 ReplaySource 回放）
    ├── intrinsics.json    # 相机内参
    ├── frame_000001.npz   # color_bgr (uint8), depth_m (float32, 如有), K (3x3), timestamp_ns
    └── ...
```

---

## 7. 跨项目接入示例

### 6.1 Python 客户端（ZMQ 订阅，推荐，直接兼容 RoboJuDo）

```python
import json, zmq

ctx = zmq.Context()
sock = ctx.socket(zmq.SUB)
sock.setsockopt(zmq.CONFLATE, 1)       # 始终只保留最新一帧，绝不积压延迟
sock.setsockopt_string(zmq.SUBSCRIBE, "")
sock.connect("tcp://<RIMSIGHT_IP>:5560")

while True:
    frame = json.loads(sock.recv().decode("utf-8"))
    if frame["basket"]["valid"]:
        bx, by, bz = frame["basket"]["position"]       # meters, +X fwd, +Y left, +Z up
        qw, qx, qy, qz = frame["basket"]["orientation"]  # wxyz
        print(f"Basket: ({bx:.3f}, {by:.3f}, {bz:.3f}) m")
    if frame["ball"]["valid"]:
        x, y, z = frame["ball"]["position"]
        print(f"Ball  : ({x:.3f}, {y:.3f}, {z:.3f}) m")
```

### 6.2 Python 客户端（远程触发录制）

```python
import json, zmq

ctx = zmq.Context()
req = ctx.socket(zmq.REQ)
req.connect("tcp://<RIMSIGHT_IP>:5561")

req.send_json({"cmd": "record_start", "tag": "trial_01", "record_rgbd": True})
print("Start:", req.recv_json())
# ... 执行投篮动作 ...
req.send_json({"cmd": "record_stop"})
print("Stop :", req.recv_json())
```

### 6.3 Python 客户端（可选原生 UDP，零第三方依赖）

```python
import json, socket

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", 9000))
while True:
    data, _ = sock.recvfrom(65535)
    frame = json.loads(data.decode("utf-8"))
    print(frame["seq"], frame["basket_status"], frame["ball_status"])
```

### 6.4 C++ 客户端（`cppzmq` + `nlohmann/json` 极简示例）

```cpp
#include <zmq.hpp>
#include <nlohmann/json.hpp>
#include <iostream>

int main() {
    zmq::context_t ctx(1);
    zmq::socket_t sub(ctx, zmq::socket_type::sub);
    sub.set(zmq::sockopt::conflate, 1);
    sub.set(zmq::sockopt::subscribe, "");
    sub.connect("tcp://127.0.0.1:5560");

    zmq::message_t msg;
    while (sub.recv(msg, zmq::recv_flags::none)) {
        auto frame = nlohmann::json::parse(msg.to_string_view());
        if (frame["ball"]["valid"].get<bool>()) {
            auto p = frame["ball"]["position"];
            std::cout << "ball=(" << p[0] << ", " << p[1] << ", " << p[2] << ") m\n";
        }
    }
}
```
