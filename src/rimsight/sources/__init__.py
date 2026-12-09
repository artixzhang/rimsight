"""CameraProvider implementations and backend factory (decoupled from depth SDKs)."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..config import CameraConfig
from .base import CameraIntrinsics, CameraProvider, RGBDFrame
from .discovery import (
    CameraInfo,
    classify_camera,
    format_camera_list,
    list_cameras,
    open_video_capture,
    rank_cameras,
    resolve_camera_source,
)
from .opencv_source import OpenCVSource
from .replay_source import ReplaySource
from .zed import ZedSettingsConfig, ZedSource


def create_camera_source(
    cfg: CameraConfig,
    *,
    replay_loop: bool = False,
    replay_realtime: bool = False,
) -> CameraProvider:
    """Instantiate a CameraProvider from configuration without hard-requiring depth SDKs."""
    backend = (cfg.backend or "opencv").strip().lower()
    if backend == "opencv":
        return OpenCVSource(cfg)
    if backend == "replay":
        return ReplaySource(cfg, loop=replay_loop, realtime=replay_realtime)
    if backend == "zed":
        return ZedSource(cfg)
    raise ValueError(f"Unsupported camera backend '{cfg.backend}'. Expected: opencv | zed | replay.")


__all__ = [
    "CameraInfo",
    "CameraIntrinsics",
    "CameraProvider",
    "OpenCVSource",
    "RGBDFrame",
    "ReplaySource",
    "ZedSettingsConfig",
    "ZedSource",
    "classify_camera",
    "create_camera_source",
    "format_camera_list",
    "list_cameras",
    "open_video_capture",
    "rank_cameras",
    "resolve_camera_source",
]
