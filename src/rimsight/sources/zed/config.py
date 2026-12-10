"""Decoupled configuration schema & declarative UI descriptor for Stereolabs ZED cameras."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_ZED_CONFIG_RELPATH = Path("configs/cameras/zed.yaml")

# Valid ZED 2i frame rates per resolution (Stereolabs official camera matrix)
ZED_RESOLUTION_FPS: dict[str, tuple[int, ...]] = {
    "VGA": (15, 30, 60, 100),
    "HD720": (15, 30, 60),
    "HD1080": (15, 30),
    "HD2K": (15,),
}


def clamp_zed_fps(resolution: str, fps: int) -> int:
    """Snap requested FPS to the closest valid FPS supported by the selected ZED resolution."""
    valid = ZED_RESOLUTION_FPS.get(resolution.upper(), (15, 30, 60))
    if fps in valid:
        return fps
    # Prefer highest supported FPS <= requested; otherwise minimum supported
    le = [v for v in valid if v <= fps]
    return max(le) if le else valid[0]


# Fields that require re-opening the ZED camera (InitParameters)
ZED_INIT_FIELDS = frozenset(
    {
        "resolution",
        "fps",
        "depth_mode",
        "depth_precision",
        "depth_min_m",
        "depth_max_m",
        "depth_stabilization",
    }
)

# Fields applied per-frame with zero latency (RuntimeParameters)
ZED_RUNTIME_FIELDS = frozenset(
    {
        "capture_right",
        "imu_enabled",
        "confidence_threshold",
        "texture_confidence_threshold",
        "remove_saturated_areas",
        "enable_fill_mode",
    }
)

# Fields applied live to the camera ISP (sl.VIDEO_SETTINGS)
ZED_IMAGE_FIELDS = frozenset(
    {
        "brightness",
        "contrast",
        "hue",
        "saturation",
        "sharpness",
        "gamma",
        "aec_agc",
        "exposure",
        "gain",
        "whitebalance_auto",
        "whitebalance_temperature",
    }
)


@dataclass
class ZedSettingsConfig:
    """Self-contained ZED 2i capture, depth initialisation, runtime filtering, and ISP camera settings."""

    # --- Capture & Depth Initialisation (requires Apply & Reopen) ---
    resolution: str = "HD720"  # VGA | HD720 | HD1080 | HD2K
    fps: int = 60  # Valid per resolution: HD2K(15), HD1080(15/30), HD720(15/30/60), VGA(15/30/60/100)
    depth_mode: str = "NEURAL"  # NONE | PERFORMANCE | NEURAL_LIGHT | NEURAL | NEURAL_PLUS
    depth_precision: str = "FP16"  # FP16 | INT8 (ZED SDK 5.x)
    depth_min_m: float = 0.20
    depth_max_m: float = 15.0
    depth_stabilization: int = 30  # 0..100 (%)

    # --- Stereo & Sensors Runtime (live, zero reopen) ---
    capture_right: bool = True  # Retrieve rectified VIEW.RIGHT for Stereo PnP & sparse stereo ball ranging
    imu_enabled: bool = True  # Read onboard IMU gravity vector for Gravity-Constrained PnP
    confidence_threshold: int = 100  # 1..100 (higher retains more pixels; 100 = keep all)
    texture_confidence_threshold: int = 100  # 1..100
    remove_saturated_areas: bool = False  # OFF avoids black cutouts on bright/glossy areas
    enable_fill_mode: bool = False

    # --- Camera Video / ISP (live, zero reopen) ---
    brightness: int = 4  # 0..8
    contrast: int = 4  # 0..8
    hue: int = 0  # 0..11
    saturation: int = 4  # 0..8
    sharpness: int = 4  # 0..8
    gamma: int = 8  # 1..9
    aec_agc: bool = True  # Auto Exposure & Gain
    exposure: int = 50  # 0..100 (manual when aec_agc=False)
    gain: int = 50  # 0..100 (manual when aec_agc=False)
    whitebalance_auto: bool = True
    whitebalance_temperature: int = 4600  # 2800..6500 K (step 100, manual when whitebalance_auto=False)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "ZedSettingsConfig":
        if not isinstance(raw, dict):
            return cls()
        valid = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in raw.items() if k in valid}
        return cls(**filtered)

    def update_from_patch(self, patch: dict[str, Any]) -> tuple[set[str], bool]:
        """Update matching fields in place; returns (changed_keys, requires_reopen)."""
        changed: set[str] = set()
        valid = self.__dataclass_fields__
        for k, v in patch.items():
            if k not in valid or v is None:
                continue
            cur = getattr(self, k)
            if isinstance(cur, bool):
                val: Any = bool(v)
            elif isinstance(cur, int):
                val = int(round(float(v)))
            elif isinstance(cur, float):
                val = float(v)
            else:
                val = str(v).strip().upper()
            if val != cur:
                setattr(self, k, val)
                changed.add(k)
        # Clamp ranges defensively
        if self.resolution not in ZED_RESOLUTION_FPS:
            self.resolution = "HD720"
        clamped_fps = clamp_zed_fps(self.resolution, int(self.fps))
        if clamped_fps != self.fps:
            self.fps = clamped_fps
            changed.add("fps")
        self.depth_min_m = max(0.01, min(5.0, float(self.depth_min_m)))
        self.depth_max_m = max(max(self.depth_min_m + 0.5, 1.0), min(40.0, float(self.depth_max_m)))
        self.depth_stabilization = max(0, min(100, int(self.depth_stabilization)))
        self.confidence_threshold = max(1, min(100, int(self.confidence_threshold)))
        self.texture_confidence_threshold = max(1, min(100, int(self.texture_confidence_threshold)))
        self.brightness = max(0, min(8, int(self.brightness)))
        self.contrast = max(0, min(8, int(self.contrast)))
        self.hue = max(0, min(11, int(self.hue)))
        self.saturation = max(0, min(8, int(self.saturation)))
        self.sharpness = max(0, min(8, int(self.sharpness)))
        self.gamma = max(1, min(9, int(self.gamma)))
        self.exposure = max(0, min(100, int(self.exposure)))
        self.gain = max(0, min(100, int(self.gain)))
        self.whitebalance_temperature = max(
            2800, min(6500, int(round(self.whitebalance_temperature / 100.0) * 100))
        )
        return changed, bool(changed & ZED_INIT_FIELDS)


def resolve_zed_config_path(explicit: str | Path | None = None) -> Path:
    """Resolve the standalone ZED YAML profile path (explicit > cwd > repo root)."""
    if explicit:
        return Path(explicit).expanduser()
    cwd_cand = Path.cwd() / DEFAULT_ZED_CONFIG_RELPATH
    if cwd_cand.exists():
        return cwd_cand
    repo_cand = Path(__file__).resolve().parents[4] / DEFAULT_ZED_CONFIG_RELPATH
    if repo_cand.exists():
        return repo_cand
    return cwd_cand


def load_zed_config(path: str | Path | None = None) -> tuple[ZedSettingsConfig, Path]:
    """Load standalone ZED hardware settings YAML (falls back to defaults if file does not exist yet)."""
    target = resolve_zed_config_path(path)
    if not target.exists():
        return ZedSettingsConfig(), target
    raw = yaml.safe_load(target.read_text(encoding="utf-8"))
    cfg = ZedSettingsConfig.from_dict(raw if isinstance(raw, dict) else {})
    # Normalize ranges via update_from_patch no-op
    cfg.update_from_patch({})
    return cfg, target


def save_zed_config(cfg: ZedSettingsConfig, path: str | Path | None = None) -> Path:
    """Atomically save standalone ZED hardware settings to YAML."""
    target = resolve_zed_config_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Stereolabs ZED 2i standalone hardware & depth profile.\n"
        "# Automatically loaded when camera.backend is 'zed' (or via camera.settings_file).\n\n"
    )
    body = yaml.safe_dump(cfg.to_dict(), sort_keys=False, allow_unicode=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(header + body, encoding="utf-8")
    tmp.replace(target)
    return target


def build_zed_settings_schema(
    cfg: ZedSettingsConfig, *, settings_path: Path | None = None
) -> dict[str, Any]:
    """Declarative UI/API schema so Web frontend renders ZED controls without hardcoding ZED SDK details."""
    return {
        "backend": "zed",
        "title": "ZED 2i",
        "settings_path": str(settings_path) if settings_path is not None else str(DEFAULT_ZED_CONFIG_RELPATH),
        "values": cfg.to_dict(),
        "sections": [
            {
                "id": "depth_init",
                "title": "Capture & Depth · Init",
                "requires_reopen": True,
                "controls": [
                    {
                        "key": "resolution",
                        "label": "Resolution",
                        "type": "segmented",
                        "options": [
                            {"value": "VGA", "label": "VGA"},
                            {"value": "HD720", "label": "720p"},
                            {"value": "HD1080", "label": "1080p"},
                            {"value": "HD2K", "label": "2K"},
                        ],
                    },
                    {
                        "key": "fps",
                        "label": "Frame Rate",
                        "type": "segmented",
                        "value_type": "int",
                        "options": [
                            {"value": 15, "label": "15"},
                            {"value": 30, "label": "30"},
                            {"value": 60, "label": "60"},
                            {"value": 100, "label": "100"},
                        ],
                        "allowed_by": {
                            "key": "resolution",
                            "map": {k: list(v) for k, v in ZED_RESOLUTION_FPS.items()},
                        },
                    },
                    {
                        "key": "depth_mode",
                        "label": "Depth Model",
                        "type": "segmented",
                        "options": [
                            {"value": "NONE", "label": "OFF"},
                            {"value": "PERFORMANCE", "label": "PERF"},
                            {"value": "NEURAL_LIGHT", "label": "LIGHT"},
                            {"value": "NEURAL", "label": "NEURAL"},
                            {"value": "NEURAL_PLUS", "label": "PLUS"},
                        ],
                    },
                    {
                        "key": "depth_precision",
                        "label": "Precision",
                        "type": "segmented",
                        "options": [
                            {"value": "FP16", "label": "FP16"},
                            {"value": "INT8", "label": "INT8"},
                        ],
                    },
                    {
                        "key": "depth_min_m",
                        "label": "Depth Min",
                        "type": "slider",
                        "min": 0.05,
                        "max": 3.0,
                        "step": 0.05,
                        "unit": "m",
                    },
                    {
                        "key": "depth_max_m",
                        "label": "Depth Max",
                        "type": "slider",
                        "min": 1.0,
                        "max": 25.0,
                        "step": 0.5,
                        "unit": "m",
                    },
                    {
                        "key": "depth_stabilization",
                        "label": "Depth Stabilization",
                        "type": "slider",
                        "min": 0,
                        "max": 100,
                        "step": 1,
                        "unit": "%",
                    },
                ],
            },
            {
                "id": "depth_runtime",
                "title": "Stereo, IMU & Depth · Runtime (Live)",
                "requires_reopen": False,
                "controls": [
                    {
                        "key": "capture_right",
                        "label": "Capture Right Eye (Stereo PnP)",
                        "type": "toggle",
                    },
                    {
                        "key": "imu_enabled",
                        "label": "Read Onboard IMU Gravity",
                        "type": "toggle",
                    },
                    {
                        "key": "confidence_threshold",
                        "label": "Confidence",
                        "type": "slider",
                        "min": 1,
                        "max": 100,
                        "step": 1,
                        "unit": "%",
                    },
                    {
                        "key": "texture_confidence_threshold",
                        "label": "Texture Confidence",
                        "type": "slider",
                        "min": 1,
                        "max": 100,
                        "step": 1,
                        "unit": "%",
                    },
                    {
                        "key": "remove_saturated_areas",
                        "label": "Remove Saturated Areas",
                        "type": "toggle",
                    },
                    {
                        "key": "enable_fill_mode",
                        "label": "Fill Mode (Dense Preview)",
                        "type": "toggle",
                    },
                ],
            },
            {
                "id": "camera_image",
                "title": "Camera · Image (Live)",
                "requires_reopen": False,
                "resettable": True,
                "controls": [
                    {"key": "brightness", "label": "Brightness", "type": "slider", "min": 0, "max": 8, "step": 1},
                    {"key": "contrast", "label": "Contrast", "type": "slider", "min": 0, "max": 8, "step": 1},
                    {"key": "saturation", "label": "Saturation", "type": "slider", "min": 0, "max": 8, "step": 1},
                    {"key": "sharpness", "label": "Sharpness", "type": "slider", "min": 0, "max": 8, "step": 1},
                    {"key": "gamma", "label": "Gamma", "type": "slider", "min": 1, "max": 9, "step": 1},
                    {"key": "hue", "label": "Hue", "type": "slider", "min": 0, "max": 11, "step": 1},
                    {"key": "aec_agc", "label": "Auto Exposure & Gain", "type": "toggle"},
                    {
                        "key": "exposure",
                        "label": "Exposure",
                        "type": "slider",
                        "min": 0,
                        "max": 100,
                        "step": 1,
                        "unit": "%",
                        "disabled_when": {"key": "aec_agc", "equals": True},
                    },
                    {
                        "key": "gain",
                        "label": "Gain",
                        "type": "slider",
                        "min": 0,
                        "max": 100,
                        "step": 1,
                        "unit": "%",
                        "disabled_when": {"key": "aec_agc", "equals": True},
                    },
                    {"key": "whitebalance_auto", "label": "Auto White Balance", "type": "toggle"},
                    {
                        "key": "whitebalance_temperature",
                        "label": "WB Temperature",
                        "type": "slider",
                        "min": 2800,
                        "max": 6500,
                        "step": 100,
                        "unit": "K",
                        "disabled_when": {"key": "whitebalance_auto", "equals": True},
                    },
                ],
            },
        ],
    }
