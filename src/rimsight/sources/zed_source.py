"""Decoupled Stereolabs ZED 2i CameraProvider (lazy-imports pyzed.sl only when selected).

Works on Linux x86_64 and NVIDIA Jetson Orin (Unitree G1) with ZED SDK 4.x / 5.x,
without adding any hard dependency on pyzed for macOS or non-ZED deployments.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..config import CameraConfig
from .base import CameraIntrinsics, CameraProvider, RGBDFrame


def _import_pyzed() -> Any:
    try:
        import pyzed.sl as sl  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "ZED SDK Python API ('pyzed') is not installed in the current environment.\n"
            "On Linux x86_64 / Jetson Orin (with ZED SDK installed), enable the optional 'zed' extra:\n"
            "  uv sync --extra zed\n"
            "  uv run --extra zed rimsight-live --backend zed\n"
            "Or switch camera.backend to 'opencv' or 'replay' in configs/rimsight.yaml."
        ) from exc
    return sl


def _select_zed_resolution(sl: Any, width: int, height: int) -> Any:
    if width >= 2200 or height >= 1200:
        return getattr(sl.RESOLUTION, "HD2K", sl.RESOLUTION.HD1080)
    if width >= 1900 or height >= 1000:
        return getattr(sl.RESOLUTION, "HD1080", sl.RESOLUTION.HD720)
    if width <= 700 or height <= 420:
        return getattr(sl.RESOLUTION, "VGA", sl.RESOLUTION.HD720)
    return getattr(sl.RESOLUTION, "HD720", sl.RESOLUTION.AUTO)


def _select_zed_depth_mode(sl: Any, mode_name: str) -> Any:
    key = (mode_name or "NEURAL").strip().upper()
    if hasattr(sl.DEPTH_MODE, key):
        return getattr(sl.DEPTH_MODE, key)
    # Cross-version fallback between ZED SDK 4.x and 5.x
    for fallback in ("NEURAL", "NEURAL_LIGHT", "PERFORMANCE", "ULTRA", "QUALITY"):
        if hasattr(sl.DEPTH_MODE, fallback):
            return getattr(sl.DEPTH_MODE, fallback)
    return sl.DEPTH_MODE.NONE


class ZedSource(CameraProvider):
    """Stereolabs ZED 2i RGB-D CameraProvider supporting live USB, SVO/SVO2 replay, and network stream."""

    def __init__(
        self,
        cfg: CameraConfig | None = None,
        *,
        confidence_threshold: int = 95,
        texture_confidence_threshold: int = 100,
        sl_module: Any | None = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else CameraConfig(backend="zed")
        self.confidence_threshold = int(confidence_threshold)
        self.texture_confidence_threshold = int(texture_confidence_threshold)
        self._sl = sl_module
        self._cam: Any | None = None
        self._runtime_params: Any | None = None
        self._image_mat: Any | None = None
        self._depth_mat: Any | None = None
        self._intrinsics: CameraIntrinsics | None = None
        self._is_live: bool = True
        self._label: str = "ZED 2i"
        self._fps: float = float(self.cfg.fps or 60.0)
        self._frame_id: int = 0

    @property
    def is_live(self) -> bool:
        return self._is_live

    @property
    def label(self) -> str:
        return self._label

    @property
    def ascii_label(self) -> str:
        return self._label[:18]

    @property
    def fps(self) -> float:
        return self._fps

    def open(self) -> None:
        sl = self._sl if self._sl is not None else _import_pyzed()
        self._sl = sl

        init_params = sl.InitParameters()
        init_params.camera_resolution = _select_zed_resolution(sl, self.cfg.width, self.cfg.height)
        init_params.camera_fps = int(self.cfg.fps or 60)
        init_params.depth_mode = _select_zed_depth_mode(sl, self.cfg.zed_depth_mode)
        init_params.coordinate_units = sl.UNIT.METER
        init_params.coordinate_system = sl.COORDINATE_SYSTEM.IMAGE
        init_params.depth_minimum_distance = 0.30
        init_params.depth_maximum_distance = 16.0

        src = (self.cfg.source or "auto").strip()
        self._is_live = True
        if src and src.lower() != "auto":
            src_path = Path(src).expanduser()
            if src_path.suffix.lower() in (".svo", ".svo2") or src_path.exists():
                init_params.set_from_svo_file(str(src_path))
                init_params.svo_real_time_mode = False
                self._is_live = False
                self._label = f"ZED SVO:{src_path.name}"
            elif ":" in src:
                host, _, port_str = src.rpartition(":")
                init_params.set_from_stream(host, int(port_str))
                self._label = f"ZED Stream {src}"
            elif src.isdigit():
                val = int(src)
                if val >= 10000:
                    init_params.set_from_serial_number(val)
                    self._label = f"ZED SN:{val}"
                elif hasattr(init_params, "set_from_camera_id"):
                    init_params.set_from_camera_id(val)
                    self._label = f"ZED #{val}"

        cam = sl.Camera()
        status = cam.open(init_params)
        if status != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"Failed to open ZED camera ({self._label}): {status}")

        self._cam = cam
        self._runtime_params = sl.RuntimeParameters()
        if hasattr(self._runtime_params, "confidence_threshold"):
            self._runtime_params.confidence_threshold = self.confidence_threshold
        if hasattr(self._runtime_params, "texture_confidence_threshold"):
            self._runtime_params.texture_confidence_threshold = self.texture_confidence_threshold

        self._image_mat = sl.Mat()
        self._depth_mat = sl.Mat()

        info = cam.get_camera_information()
        cfg_info = info.camera_configuration
        left_cam = cfg_info.calibration_parameters.left_cam
        res = cfg_info.resolution
        self._intrinsics = CameraIntrinsics(
            fx=float(left_cam.fx),
            fy=float(left_cam.fy),
            cx=float(left_cam.cx),
            cy=float(left_cam.cy),
            width=int(res.width),
            height=int(res.height),
            # ZED VIEW.LEFT is already rectified
            dist_coeffs=(0.0, 0.0, 0.0, 0.0, 0.0),
            estimated=False,
        )
        if getattr(cfg_info, "fps", 0) > 0:
            self._fps = float(cfg_info.fps)
        model_name = str(getattr(info, "camera_model", "ZED"))
        serial = getattr(info, "serial_number", 0)
        if self._is_live and self._label == "ZED 2i":
            self._label = f"{model_name} ({serial})" if serial else model_name
        self._frame_id = 0

    def read(self) -> RGBDFrame | None:
        if self._cam is None or self._sl is None:
            return None
        sl = self._sl
        err = self._cam.grab(self._runtime_params)
        if err != sl.ERROR_CODE.SUCCESS:
            return None

        self._cam.retrieve_image(self._image_mat, sl.VIEW.LEFT)
        self._cam.retrieve_measure(self._depth_mat, sl.MEASURE.DEPTH)

        raw_img = np.asarray(self._image_mat.get_data())
        if raw_img.ndim == 3 and raw_img.shape[2] == 4:
            color_bgr = np.ascontiguousarray(raw_img[:, :, :3], dtype=np.uint8)
        else:
            color_bgr = np.ascontiguousarray(raw_img, dtype=np.uint8)

        depth_m = np.array(self._depth_mat.get_data(), dtype=np.float32, copy=True)
        # Normalize invalid stereo values (inf, -inf, <= 0) to NaN
        invalid = (~np.isfinite(depth_m)) | (depth_m <= 0.0)
        if np.any(invalid):
            depth_m[invalid] = np.nan

        if self.cfg.mirror:
            color_bgr = cv2.flip(color_bgr, 1)
            depth_m = cv2.flip(depth_m, 1)

        try:
            ts_ns = int(self._cam.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds())
        except Exception:
            ts_ns = time.time_ns()

        h, w = color_bgr.shape[:2]
        intr = self._intrinsics
        if intr is None or intr.width != w or intr.height != h:
            intr = CameraIntrinsics.from_config(self.cfg.intrinsics, w, h)
            self._intrinsics = intr

        self._frame_id += 1
        return RGBDFrame(
            frame_id=self._frame_id,
            timestamp_ns=ts_ns,
            color_bgr=color_bgr,
            depth_m=depth_m,
            intrinsics=intr,
            metadata={"backend": "zed", "source": self._label, "depth_mode": self.cfg.zed_depth_mode},
        )

    def close(self) -> None:
        if self._cam is not None:
            try:
                self._cam.close()
            except Exception:
                pass
            self._cam = None
