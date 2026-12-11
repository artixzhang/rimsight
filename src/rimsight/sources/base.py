"""Abstract camera & RGB-D data provider interfaces (decoupled from any specific depth SDK)."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

if TYPE_CHECKING:
    from ..config import CameraIntrinsicsConfig


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera intrinsics for 3D projection / unprojection."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    dist_coeffs: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)
    estimated: bool = False

    @property
    def K(self) -> np.ndarray:
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    @property
    def dist_array(self) -> np.ndarray:
        return np.asarray(self.dist_coeffs, dtype=np.float64)

    @classmethod
    def from_fov_deg(
        cls,
        width: int,
        height: int,
        hfov_deg: float = 68.0,
        dist_coeffs: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0),
    ) -> "CameraIntrinsics":
        """Estimate square-pixel intrinsics from horizontal FOV when camera is uncalibrated."""
        w = max(int(width), 1)
        h = max(int(height), 1)
        fov_rad = math.radians(max(10.0, min(160.0, float(hfov_deg))))
        f = 0.5 * w / math.tan(0.5 * fov_rad)
        return cls(
            fx=f,
            fy=f,
            cx=0.5 * w,
            cy=0.5 * h,
            width=w,
            height=h,
            dist_coeffs=tuple(float(v) for v in dist_coeffs),
            estimated=True,
        )

    @classmethod
    def from_config(
        cls,
        cfg: CameraIntrinsicsConfig,
        width: int,
        height: int,
    ) -> "CameraIntrinsics":
        dist = tuple(float(v) for v in (cfg.dist_coeffs or (0.0, 0.0, 0.0, 0.0, 0.0)))
        if cfg.fx > 0.0 and cfg.fy > 0.0:
            cx = cfg.cx if cfg.cx > 0.0 else 0.5 * width
            cy = cfg.cy if cfg.cy > 0.0 else 0.5 * height
            return cls(
                fx=float(cfg.fx),
                fy=float(cfg.fy),
                cx=float(cx),
                cy=float(cy),
                width=int(width),
                height=int(height),
                dist_coeffs=dist,
                estimated=False,
            )
        return cls.from_fov_deg(width, height, hfov_deg=cfg.hfov_deg, dist_coeffs=dist)

    def project_optical(self, pts_opt: np.ndarray) -> np.ndarray:
        """Project 3D points (N, 3) in OpenCV optical frame (+X right, +Y down, +Z fwd) to 2D pixels (N, 2)."""
        pts = np.asarray(pts_opt, dtype=np.float64).reshape(-1, 3)
        if len(pts) == 0:
            return np.zeros((0, 2), dtype=np.float64)
        rvec = np.zeros((3, 1), dtype=np.float64)
        tvec = np.zeros((3, 1), dtype=np.float64)
        proj, _ = cv2.projectPoints(pts, rvec, tvec, self.K, self.dist_array)
        return proj.reshape(-1, 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "fx": round(float(self.fx), 3),
            "fy": round(float(self.fy), 3),
            "cx": round(float(self.cx), 3),
            "cy": round(float(self.cy), 3),
            "width": int(self.width),
            "height": int(self.height),
            "dist_coeffs": [float(v) for v in self.dist_coeffs],
            "estimated": bool(self.estimated),
        }


@dataclass
class RGBDFrame:
    """Standardized frame produced by every CameraProvider backend."""

    frame_id: int
    timestamp_ns: int
    color_bgr: np.ndarray  # (H, W, 3) uint8 (left eye for stereo cameras)
    intrinsics: CameraIntrinsics
    depth_m: np.ndarray | None = None  # (H, W) float32 in meters, aligned to color_bgr; NaN/<=0 = invalid
    right_bgr: np.ndarray | None = None  # (H, W, 3) uint8 rectified right-eye stereo image (optional)
    stereo_baseline_m: float | None = None  # Positive stereo baseline in meters (e.g. 0.12 for ZED 2i)
    gravity_opt: np.ndarray | None = None  # (3,) float64 unit gravity-down vector in optical frame (+X right, +Y down, +Z fwd)
    hw_timestamp: bool = False  # True when timestamp_ns comes from hardware capture clock (e.g. ZED TIME_REFERENCE.IMAGE)
    captured_mono_s: float = 0.0  # Host perf_counter() stamped right when provider.read() returns
    capture_ms: float = 0.0  # Duration of provider.read() call in ms
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def timestamp_s(self) -> float:
        return self.timestamp_ns * 1e-9

    @property
    def has_depth(self) -> bool:
        return self.depth_m is not None

    @property
    def has_stereo(self) -> bool:
        return self.right_bgr is not None and self.stereo_baseline_m is not None and self.stereo_baseline_m > 1e-4

    @property
    def has_gravity(self) -> bool:
        return self.gravity_opt is not None and np.asarray(self.gravity_opt).shape == (3,)


class CameraProvider(ABC):
    """Abstract RGB / RGB-D source decoupling detection & 3D solvers from hardware SDKs."""

    @abstractmethod
    def open(self) -> None:
        """Initialize the underlying capture device or recording."""

    @abstractmethod
    def read(self) -> RGBDFrame | None:
        """Return the next RGBDFrame, or None on end-of-stream / temporary read miss."""

    @abstractmethod
    def close(self) -> None:
        """Release all capture resources."""

    @property
    @abstractmethod
    def is_live(self) -> bool:
        """True for live camera streams; False for finite video/recorded replays."""

    @property
    @abstractmethod
    def label(self) -> str:
        """Human-readable active source description."""

    @property
    def ascii_label(self) -> str:
        """ASCII-safe short label for OpenCV HUD rendering."""
        cleaned = "".join(ch for ch in self.label if 32 <= ord(ch) < 127).strip()
        return (" ".join(cleaned.split()) or "camera")[:20]

    @property
    def fps(self) -> float:
        return 30.0

    @property
    def backend_name(self) -> str:
        """Short identifier of this camera backend (e.g. 'opencv', 'zed', 'replay')."""
        return self.__class__.__name__.lower()

    def get_settings_schema(self) -> dict[str, Any] | None:
        """Optional declarative schema & current values for backend-specific hardware settings."""
        return None

    def apply_settings(self, patch: dict[str, Any]) -> dict[str, Any]:
        """Apply backend-specific settings live; reports whether a camera reopen is required."""
        return {"applied": False, "requires_reopen": False}

    def reset_settings(self, section: str | None = None) -> dict[str, Any]:
        """Reset backend-specific settings (optionally scoped to a section) to factory defaults."""
        return {"applied": False, "requires_reopen": False}

    def save_settings(self, path: str | None = None) -> str | None:
        """Persist backend-specific settings to its standalone YAML profile; returns saved path or None."""
        return None

    def depth_preview_range(self) -> tuple[float, float] | None:
        """Optional (min_m, max_m) depth visualization range preferred by this backend."""
        return None

    def __enter__(self) -> "CameraProvider":
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
