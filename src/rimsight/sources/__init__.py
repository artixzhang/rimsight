"""CameraProvider implementations and backend factory (decoupled from depth SDKs)."""

from __future__ import annotations

from ..config import CameraConfig
from .base import CameraIntrinsics, CameraProvider, RGBDFrame
from .opencv_source import OpenCVSource
from .replay_source import ReplaySource


def create_camera_source(cfg: CameraConfig) -> CameraProvider:
    """Instantiate a CameraProvider from configuration without hard-requiring depth SDKs."""
    backend = (cfg.backend or "opencv").strip().lower()
    if backend == "opencv":
        return OpenCVSource(cfg)
    if backend == "replay":
        return ReplaySource(cfg)
    if backend == "zed":
        try:
            from .zed_source import ZedSource  # type: ignore[import-not-found]
        except ImportError as exc:
            raise NotImplementedError(
                "ZED 2i source (ZedSource) is planned for Phase 3 and requires the ZED SDK (pyzed)."
            ) from exc
        return ZedSource(cfg)
    raise ValueError(f"Unsupported camera backend '{cfg.backend}'. Expected: opencv | zed | replay.")


__all__ = [
    "CameraIntrinsics",
    "CameraProvider",
    "OpenCVSource",
    "RGBDFrame",
    "ReplaySource",
    "create_camera_source",
]
