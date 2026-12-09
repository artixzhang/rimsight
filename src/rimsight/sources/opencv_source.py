"""Cross-platform OpenCV monocular webcam / video file CameraProvider (macOS / Linux)."""

from __future__ import annotations

import platform
import time
from typing import TYPE_CHECKING

import cv2

from .base import CameraIntrinsics, CameraProvider, RGBDFrame
from .discovery import (
    CameraInfo,
    open_video_capture,
    rank_cameras,
    resolve_camera_source,
)

if TYPE_CHECKING:
    from ..config import CameraConfig


class OpenCVSource(CameraProvider):
    """Monocular RGB provider backed by OpenCV with smart macOS/Linux camera selection."""

    def __init__(self, cfg: CameraConfig | None = None) -> None:
        if cfg is None:
            from ..config import CameraConfig as _CameraConfig

            cfg = _CameraConfig()
        self.cfg = cfg
        self._cap: cv2.VideoCapture | None = None
        self._resolved_source: int | str = self.cfg.source
        self._cam_info: CameraInfo | None = None
        self._all_cameras: list[CameraInfo] = []
        self._cycle_cameras: list[CameraInfo] = []
        self._intrinsics: CameraIntrinsics | None = None
        self._frame_id: int = 0
        self._is_camera: bool = True

    @property
    def cam_info(self) -> CameraInfo | None:
        return self._cam_info

    @property
    def all_cameras(self) -> list[CameraInfo]:
        return list(self._all_cameras)

    @property
    def cycle_cameras(self) -> list[CameraInfo]:
        return list(self._cycle_cameras)

    @property
    def is_live(self) -> bool:
        return self._is_camera

    @property
    def label(self) -> str:
        if self._cam_info is not None:
            return self._cam_info.label()
        return str(self._resolved_source)

    @property
    def ascii_label(self) -> str:
        if self._cam_info is None:
            raw = str(self._resolved_source)
            cleaned = "".join(ch for ch in raw if 32 <= ord(ch) < 127).strip()
            return (cleaned or "video")[:18]
        cleaned = "".join(ch for ch in self._cam_info.name if 32 <= ord(ch) < 127).strip()
        cleaned = " ".join(cleaned.split())
        if cleaned:
            return f"{cleaned[:14]} #{self._cam_info.index}"
        return f"{self._cam_info.kind} #{self._cam_info.index}"

    @property
    def fps(self) -> float:
        if self._cap is not None and self._cap.isOpened():
            v = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if v > 1.0:
                return v
        return float(self.cfg.fps or 30.0)

    def _build_intrinsics(self, width: int, height: int) -> CameraIntrinsics:
        from ..config import CameraIntrinsicsConfig

        intr_cfg = self.cfg.intrinsics if self.cfg.intrinsics is not None else CameraIntrinsicsConfig()
        return CameraIntrinsics.from_config(intr_cfg, width, height)

    def open(self) -> None:
        self._resolved_source, self._cam_info, self._all_cameras = resolve_camera_source(
            self.cfg.source,
            camera_name=self.cfg.camera_name,
            prefer=self.cfg.prefer,
        )
        self._is_camera = isinstance(self._resolved_source, int)
        self._cap = open_video_capture(self._resolved_source, self.cfg.width, self.cfg.height)
        if not self._cap.isOpened():
            hint = ""
            if platform.system() == "Darwin" and self._is_camera:
                hint = (
                    "\nmacOS tip: Ensure Camera permission is enabled for Terminal / iTerm / IDE in "
                    "System Settings -> Privacy & Security -> Camera.\n"
                    "Run `uv run rimsight-live --list-cameras` to inspect available devices."
                )
            raise RuntimeError(f"Failed to open video source '{self.label}'.{hint}")

        if self._is_camera and self.cfg.fps > 0:
            self._cap.set(cv2.CAP_PROP_FPS, self.cfg.fps)

        self._cycle_cameras = rank_cameras(self._all_cameras, prefer=self.cfg.prefer)
        if not self._cycle_cameras and self._all_cameras:
            self._cycle_cameras = list(self._all_cameras)

        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or self.cfg.width or 1280
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or self.cfg.height or 720
        self._intrinsics = self._build_intrinsics(w, h)
        self._frame_id = 0

    def switch_next_camera(self) -> CameraInfo | None:
        """Cycle to the next ranked physical camera at runtime (live webcam mode only)."""
        if not self._is_camera or len(self._cycle_cameras) <= 1:
            return None
        cur_idx = next(
            (i for i, c in enumerate(self._cycle_cameras) if c.index == self._resolved_source),
            -1,
        )
        next_cam = self._cycle_cameras[(cur_idx + 1) % len(self._cycle_cameras)]
        new_cap = open_video_capture(next_cam.index, self.cfg.width, self.cfg.height)
        if not new_cap.isOpened():
            new_cap.release()
            return None
        if self._cap is not None:
            self._cap.release()
        self._cap = new_cap
        self._resolved_source = next_cam.index
        self._cam_info = next_cam
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or self.cfg.width or 1280
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or self.cfg.height or 720
        self._intrinsics = self._build_intrinsics(w, h)
        return next_cam

    def read(self) -> RGBDFrame | None:
        if self._cap is None or not self._cap.isOpened():
            return None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        if self.cfg.mirror:
            frame = cv2.flip(frame, 1)

        h, w = frame.shape[:2]
        if self._intrinsics is None or self._intrinsics.width != w or self._intrinsics.height != h:
            self._intrinsics = self._build_intrinsics(w, h)

        self._frame_id += 1
        return RGBDFrame(
            frame_id=self._frame_id,
            timestamp_ns=time.time_ns(),
            color_bgr=frame,
            intrinsics=self._intrinsics,
            depth_m=None,
            metadata={"backend": "opencv", "source": self.label},
        )

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
