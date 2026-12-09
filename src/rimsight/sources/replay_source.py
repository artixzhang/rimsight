"""Offline RGB-D replay CameraProvider (supports recorded .npz directories or image/video files)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from .base import CameraIntrinsics, CameraProvider, RGBDFrame

if TYPE_CHECKING:
    from ..config import CameraConfig


class ReplaySource(CameraProvider):
    """Deterministic offline replay of recorded RGB-D (.npz) frames or video files."""

    def __init__(self, cfg: CameraConfig, *, loop: bool = False, realtime: bool = False) -> None:
        self.cfg = cfg
        self.path = Path(cfg.source).expanduser()
        self.loop = bool(loop)
        self.realtime = bool(realtime)
        self._npz_files: list[Path] = []
        self._cap: cv2.VideoCapture | None = None
        self._idx: int = 0
        self._frame_id: int = 0
        self._intrinsics: CameraIntrinsics | None = None
        self._last_read_t: float = 0.0

    @property
    def is_live(self) -> bool:
        return False

    @property
    def label(self) -> str:
        return f"replay:{self.path.name}"

    @property
    def fps(self) -> float:
        if self._cap is not None and self._cap.isOpened():
            v = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if v > 1.0:
                return v
        return float(self.cfg.fps or 30.0)

    def open(self) -> None:
        if not self.path.exists():
            raise FileNotFoundError(f"Replay source not found: {self.path}")

        if self.path.is_dir():
            self._npz_files = sorted(self.path.glob("*.npz"))
            if not self._npz_files:
                raise RuntimeError(f"No .npz RGB-D frames found in replay directory: {self.path}")
            meta_path = self.path / "intrinsics.json"
            if meta_path.exists():
                raw = json.loads(meta_path.read_text(encoding="utf-8"))
                self._intrinsics = CameraIntrinsics(
                    fx=float(raw["fx"]),
                    fy=float(raw["fy"]),
                    cx=float(raw["cx"]),
                    cy=float(raw["cy"]),
                    width=int(raw["width"]),
                    height=int(raw["height"]),
                    dist_coeffs=tuple(float(v) for v in raw.get("dist_coeffs", [0, 0, 0, 0, 0])),
                    estimated=bool(raw.get("estimated", False)),
                )
        elif self.path.suffix.lower() == ".npz":
            self._npz_files = [self.path]
        else:
            self._cap = cv2.VideoCapture(str(self.path))
            if not self._cap.isOpened():
                raise RuntimeError(f"Failed to open replay video: {self.path}")

        self._idx = 0
        self._frame_id = 0
        self._last_read_t = 0.0

    def _pace(self) -> None:
        if not self.realtime:
            return
        period = 1.0 / max(self.fps, 1.0)
        now = time.perf_counter()
        if self._last_read_t > 0.0:
            rem = period - (now - self._last_read_t)
            if rem > 0.0:
                time.sleep(rem)
        self._last_read_t = time.perf_counter()

    def read(self) -> RGBDFrame | None:
        self._pace()

        if self._npz_files:
            if self._idx >= len(self._npz_files):
                if not self.loop:
                    return None
                self._idx = 0
            npz_path = self._npz_files[self._idx]
            self._idx += 1
            with np.load(npz_path, allow_pickle=False) as data:
                color = np.asarray(data["color_bgr"], dtype=np.uint8)
                depth = (
                    np.asarray(data["depth_m"], dtype=np.float32)
                    if "depth_m" in data.files
                    else None
                )
                if self.cfg.mirror:
                    color = cv2.flip(color, 1)
                    if depth is not None:
                        depth = cv2.flip(depth, 1)
                ts_ns = int(data["timestamp_ns"]) if "timestamp_ns" in data.files else time.time_ns()
                h, w = color.shape[:2]
                if "K" in data.files:
                    K = np.asarray(data["K"], dtype=np.float64).reshape(3, 3)
                    intr = CameraIntrinsics(
                        fx=float(K[0, 0]),
                        fy=float(K[1, 1]),
                        cx=float(K[0, 2]),
                        cy=float(K[1, 2]),
                        width=w,
                        height=h,
                        estimated=False,
                    )
                elif self._intrinsics is not None:
                    intr = self._intrinsics
                else:
                    from ..config import CameraIntrinsicsConfig

                    intr = CameraIntrinsics.from_config(self.cfg.intrinsics or CameraIntrinsicsConfig(), w, h)
            self._frame_id += 1
            return RGBDFrame(
                frame_id=self._frame_id,
                timestamp_ns=ts_ns,
                color_bgr=color,
                depth_m=depth,
                intrinsics=intr,
                metadata={"backend": "replay", "file": str(npz_path)},
            )

        if self._cap is not None and self._cap.isOpened():
            ok, frame = self._cap.read()
            if not ok or frame is None:
                if self.loop:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = self._cap.read()
                if not ok or frame is None:
                    return None
            if self.cfg.mirror:
                frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            if self._intrinsics is None or self._intrinsics.width != w or self._intrinsics.height != h:
                from ..config import CameraIntrinsicsConfig

                self._intrinsics = CameraIntrinsics.from_config(
                    self.cfg.intrinsics or CameraIntrinsicsConfig(), w, h
                )
            self._frame_id += 1
            return RGBDFrame(
                frame_id=self._frame_id,
                timestamp_ns=time.time_ns(),
                color_bgr=frame,
                depth_m=None,
                intrinsics=self._intrinsics,
                metadata={"backend": "replay", "file": str(self.path)},
            )

        return None

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
