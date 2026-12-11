"""Editable YAML configuration system for RimSight physical dimensions, camera, solvers, and runtime."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_RELPATH = Path("configs/rimsight.yaml")


@dataclass
class CameraIntrinsicsConfig:
    """Optional calibrated monocular intrinsics; if fx/fy <= 0, estimated from hfov_deg."""

    fx: float = 0.0
    fy: float = 0.0
    cx: float = 0.0
    cy: float = 0.0
    hfov_deg: float = 68.0  # Typical MacBook FaceTime / USB webcam horizontal FOV
    dist_coeffs: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0])


@dataclass
class CameraConfig:
    backend: str = "opencv"  # "opencv" | "zed" | "replay"
    source: str = "auto"  # "auto" | index | video/replay path
    camera_name: str | None = None
    prefer: str = "builtin"  # "builtin" | "external"
    width: int = 1280
    height: int = 720
    fps: int = 60
    mirror: bool = False
    settings_file: str | None = None  # optional standalone camera profile YAML (defaults to configs/cameras/<backend>.yaml)
    intrinsics: CameraIntrinsicsConfig = field(default_factory=CameraIntrinsicsConfig)


@dataclass
class PhysicalConfig:
    """Real-world physical dimensions in meters (editable on-site for PnP & occlusion prior)."""

    backboard_width_m: float = 1.80  # FIBA/NBA standard 1.80 m (edit for lab/mini backboards)
    backboard_height_m: float = 1.05  # FIBA/NBA standard 1.05 m
    rim_height_from_bottom_m: float | None = 0.15  # Vertical distance from backboard bottom edge to rim plane (m); null -> use hoop_offset_ratio
    hoop_offset_ratio: float = 0.143  # Fallback vertical fraction (bottom -> top) when rim_height_from_bottom_m is null or in size-free 2D/depth mode
    rim_center_offset_m: float = 0.375  # Outward protrusion distance from backboard front face to rim center (0.15 + 0.225 m)
    rim_radius_m: float = 0.225  # Standard 45 cm diameter rim
    ball_radius_m: float = 0.123  # Standard size-7 basketball (~24.6 cm diameter)

    @property
    def effective_rim_height_m(self) -> float:
        """Vertical distance (m) from backboard bottom edge to the rim plane."""
        if self.rim_height_from_bottom_m is not None:
            return float(self.rim_height_from_bottom_m)
        return float(self.hoop_offset_ratio) * float(self.backboard_height_m)

    @property
    def effective_hoop_offset_ratio(self) -> float:
        """Vertical fraction (0..1) from backboard bottom edge to the rim plane."""
        if self.rim_height_from_bottom_m is not None and self.backboard_height_m > 1e-6:
            return float(self.rim_height_from_bottom_m) / float(self.backboard_height_m)
        return float(self.hoop_offset_ratio)


@dataclass
class SolverConfig:
    """3D estimation switches (robot Z-up camera frame: +X forward, +Y left, +Z up, meters, wxyz)."""

    mode: str = "auto"  # "auto" | "stereo_pnp" | "pnp_only" | "depth_only" | "hybrid"
    depth_enabled: bool = True
    pnp_enabled: bool = True
    use_imu_gravity: bool = True  # Constrain backboard vertical axis (+Z_b) to camera IMU gravity
    use_stereo_matching: bool = True  # Fuse rectified right-eye epipolar matching (Stereo PnP + stereo ball)
    use_physical_size_prior: bool = True
    occlusion_completion: bool = True
    min_depth_m: float = 0.35
    max_depth_m: float = 15.0
    depth_colormap: str = "gray"  # "gray" | "gray_inv" | "bone" | "inferno" | "turbo"


@dataclass
class DetectionConfig:
    mode: str = "both"  # "both" | "hoop" | "ball"
    hoop_weights: str | None = None
    ball_weights: str | None = None
    device: str = "auto"
    imgsz: int = 640
    hoop_conf: float = 0.45
    hoop_min_kpt_conf: float = 0.40
    ball_conf: float = 0.35
    hoop_stride: int = 1  # Run hoop detector every N frames (1=every frame, 2=30Hz hoop + 60Hz ball)


@dataclass
class TrackingConfig:
    hoop_smooth_enabled: bool = True
    hoop_3d_smooth_enabled: bool = True
    hoop_min_hits: int = 2
    hoop_max_missed: int = 5
    ball_kalman_enabled: bool = True
    ball_3d_kalman_enabled: bool = True
    ball_min_hits: int = 1
    ball_max_missed: int = 3
    ball_process_noise_pos: float = 2.0e6
    ball_measurement_noise_pos: float = 4.0
    ball_gravity_px_s2: float = 0.0
    ball_3d_gravity_z_m_s2: float = 0.0  # set -9.81 for free-flight shooting trajectory prior
    ball_adaptive_accel_boost: bool = True


@dataclass
class NetworkConfig:
    zmq_enabled: bool = True
    zmq_bind: str = "*"
    zmq_port: int = 5560
    control_enabled: bool = True
    control_bind: str = "*"
    control_port: int = 5561
    udp_enabled: bool = False
    udp_host: str = "255.255.255.255"
    udp_port: int = 9000
    web_enabled: bool = True
    web_host: str = "0.0.0.0"
    web_port: int = 8080
    broadcast_single_target: bool = True  # Filter ZMQ/UDP payload to at most 1 basket and 1 ball
    target_select_mode: str = "continuity_conf"  # "continuity_conf" (anti-jump + conf) | "confidence" (top conf only)
    basket_max_jump_m: float = 0.80  # Max 3D step (m) accepted without jump confirmation for basket
    ball_max_jump_m: float = 1.50  # Max 3D step (m) accepted without jump confirmation for ball
    jump_confirm_frames: int = 4  # Consecutive frames required to confirm switching to a jumped target
    target_lock_timeout_s: float = 1.0  # Seconds before releasing target lock when target disappears


@dataclass
class RecordingConfig:
    output_dir: str = "recordings"
    auto_start: bool = False
    record_video: bool = True
    record_stereo: bool = True  # Save rectified right.mp4 alongside video.mp4 when stereo is active
    record_annotated: bool = False
    record_rgbd: bool = False
    rgbd_stride: int = 1
    max_queue_size: int = 128


@dataclass
class RimSightConfig:
    """Root RimSight configuration persisted to YAML and editable at runtime."""

    camera: CameraConfig = field(default_factory=CameraConfig)
    physical: PhysicalConfig = field(default_factory=PhysicalConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    recording: RecordingConfig = field(default_factory=RecordingConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "RimSightConfig":
        if not data:
            return cls()
        cam_raw = dict(data.get("camera") or {})
        intr_raw = dict(cam_raw.pop("intrinsics", None) or {})
        intr = _construct_dataclass(CameraIntrinsicsConfig, intr_raw)
        cam = _construct_dataclass(CameraConfig, cam_raw)
        cam.intrinsics = intr
        return cls(
            camera=cam,
            physical=_construct_dataclass(PhysicalConfig, data.get("physical")),
            solver=_construct_dataclass(SolverConfig, data.get("solver")),
            detection=_construct_dataclass(DetectionConfig, data.get("detection")),
            tracking=_construct_dataclass(TrackingConfig, data.get("tracking")),
            network=_construct_dataclass(NetworkConfig, data.get("network")),
            recording=_construct_dataclass(RecordingConfig, data.get("recording")),
        )

    def apply_patch(self, patch: dict[str, Any]) -> "RimSightConfig":
        """Deep-merge a partial dict update (e.g. from Web UI or CLI overrides) into this config."""
        merged = _deep_merge(self.to_dict(), patch)
        updated = RimSightConfig.from_dict(merged)
        self.camera = updated.camera
        self.physical = updated.physical
        self.solver = updated.solver
        self.detection = updated.detection
        self.tracking = updated.tracking
        self.network = updated.network
        self.recording = updated.recording
        return self


def _construct_dataclass(dc_cls: type, raw: dict[str, Any] | None) -> Any:
    if not isinstance(raw, dict):
        return dc_cls()
    valid_keys = set(dc_cls.__dataclass_fields__.keys())  # type: ignore[attr-defined]
    filtered = {k: v for k, v in raw.items() if k in valid_keys}
    return dc_cls(**filtered)


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def resolve_default_config_path(explicit: str | Path | None = None) -> Path | None:
    if explicit is not None:
        return Path(explicit).expanduser()
    candidates = [
        Path.cwd() / DEFAULT_CONFIG_RELPATH,
        Path(__file__).resolve().parent.parent.parent / DEFAULT_CONFIG_RELPATH,
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def load_config(path: str | Path | None = None) -> RimSightConfig:
    """Load RimSightConfig from a YAML file (returns defaults if path is None or missing)."""
    resolved = resolve_default_config_path(path)
    if resolved is None or not resolved.exists():
        if path is not None:
            raise FileNotFoundError(f"Config file not found: {path}")
        return RimSightConfig()
    with resolved.open("r", encoding="utf-8") as fp:
        raw = yaml.safe_load(fp)
    if raw is None:
        return RimSightConfig()
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {resolved}, got {type(raw).__name__}")
    return RimSightConfig.from_dict(raw)


def save_config(cfg: RimSightConfig, path: str | Path) -> Path:
    """Atomically persist RimSightConfig to a human-editable YAML file."""
    out_path = Path(path).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# RimSight runtime & physical dimension configuration.\n"
        "# World frame: camera robot_z_up (+X forward, +Y left, +Z up), units: meters (m), quat: wxyz.\n\n"
    )
    body = yaml.safe_dump(cfg.to_dict(), sort_keys=False, allow_unicode=True)
    tmp = out_path.with_name(f".{out_path.name}.tmp.{time.time_ns()}")
    tmp.write_text(header + body, encoding="utf-8")
    tmp.replace(out_path)
    return out_path
