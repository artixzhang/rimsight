"""Decoupled Stereolabs ZED 2i CameraProvider (lazy-imports pyzed.sl only when selected).

Supports ZED SDK 4.x / 5.x on Linux x86_64 and NVIDIA Jetson Orin (Unitree G1),
including full live runtime depth filtering, ISP video controls, and init-time model/precision setup.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from ..base import CameraIntrinsics, CameraProvider, RGBDFrame

if TYPE_CHECKING:
    from ...config import CameraConfig
from .config import (
    ZED_IMAGE_FIELDS,
    ZED_INIT_FIELDS,
    ZED_RUNTIME_FIELDS,
    ZedSettingsConfig,
    build_zed_settings_schema,
    load_zed_config,
    save_zed_config,
)


def _import_pyzed() -> Any:
    try:
        import pyzed.sl as sl  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "ZED SDK Python API ('pyzed') is not installed in the current environment.\n"
            "Install the extra matching your local /usr/local/zed SDK version:\n"
            "  - ZED SDK 5.5.x : uv sync --extra zed    && uv run --extra zed rimsight-server --backend zed\n"
            "  - ZED SDK 5.0.x : uv sync --extra zed50  && uv run --extra zed50 rimsight-server --backend zed\n"
            "Or switch camera.backend to 'opencv' or 'replay' in configs/rimsight.yaml."
        ) from exc
    except ImportError as exc:
        raise RuntimeError(
            f"Failed to load installed 'pyzed' shared library ({exc}).\n"
            "This almost always means the installed 'pyzed' wheel does not match your local /usr/local/zed SDK version.\n"
            "Check your SDK version with: grep ZED_SDK_ /usr/local/zed/include/sl/Camera.hpp\n"
            "Then sync the matching extra:\n"
            "  - ZED SDK 5.5.x : uv sync --extra zed\n"
            "  - ZED SDK 5.0.x : uv sync --extra zed50"
        ) from exc
    return sl


def _select_zed_resolution(sl: Any, res_name: str) -> Any:
    key = (res_name or "HD720").strip().upper()
    if hasattr(sl.RESOLUTION, key):
        return getattr(sl.RESOLUTION, key)
    return getattr(sl.RESOLUTION, "HD720", sl.RESOLUTION.AUTO)


def _select_zed_depth_mode(sl: Any, mode_name: str) -> Any:
    key = (mode_name or "NEURAL").strip().upper()
    if hasattr(sl.DEPTH_MODE, key):
        return getattr(sl.DEPTH_MODE, key)
    for fallback in ("NEURAL", "NEURAL_LIGHT", "PERFORMANCE", "ULTRA", "QUALITY"):
        if hasattr(sl.DEPTH_MODE, fallback):
            return getattr(sl.DEPTH_MODE, fallback)
    return sl.DEPTH_MODE.NONE


def _select_zed_depth_precision(sl: Any, precision_name: str) -> Any | None:
    prec_enum = getattr(sl, "DEPTH_PRECISION", None)
    if prec_enum is None:
        return None
    key = (precision_name or "FP16").strip().upper()
    if hasattr(prec_enum, key):
        return getattr(prec_enum, key)
    return getattr(prec_enum, "FP16", None)


class ZedSource(CameraProvider):
    """Stereolabs ZED 2i RGB-D CameraProvider supporting live USB, SVO/SVO2 replay, and streams."""

    def __init__(
        self,
        cfg: CameraConfig | None = None,
        *,
        zed_cfg: ZedSettingsConfig | None = None,
        sl_module: Any | None = None,
    ) -> None:
        if cfg is None:
            from ...config import CameraConfig as _CameraConfig

            cfg = _CameraConfig(backend="zed")
        self.cfg = cfg
        if zed_cfg is not None:
            self._zed_cfg = zed_cfg
            _, self._settings_path = load_zed_config(cfg.settings_file)
        else:
            self._zed_cfg, self._settings_path = load_zed_config(cfg.settings_file)
        self._sl = sl_module
        self._cam: Any | None = None
        self._cam_lock = threading.RLock()
        self._runtime_params: Any | None = None
        self._image_mat: Any | None = None
        self._depth_mat: Any | None = None
        self._intrinsics: CameraIntrinsics | None = None
        self._is_live: bool = True
        self._label: str = "ZED 2i"
        self._fps: float = float(self.cfg.fps or 60.0)
        self._frame_id: int = 0

    @property
    def zed_cfg(self) -> ZedSettingsConfig:
        return self._zed_cfg

    @property
    def settings_path(self) -> Path:
        return self._settings_path

    def depth_preview_range(self) -> tuple[float, float]:
        return (float(self._zed_cfg.depth_min_m), float(self._zed_cfg.depth_max_m))

    @property
    def backend_name(self) -> str:
        return "zed"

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

    def _apply_runtime_params_locked(self) -> None:
        if self._runtime_params is None:
            return
        z = self.zed_cfg
        rp = self._runtime_params
        if hasattr(rp, "confidence_threshold"):
            rp.confidence_threshold = int(z.confidence_threshold)
        if hasattr(rp, "texture_confidence_threshold"):
            rp.texture_confidence_threshold = int(z.texture_confidence_threshold)
        if hasattr(rp, "remove_saturated_areas"):
            rp.remove_saturated_areas = bool(z.remove_saturated_areas)
        if hasattr(rp, "enable_fill_mode"):
            rp.enable_fill_mode = bool(z.enable_fill_mode)

    def _set_video_setting_locked(self, name: str, value: int) -> None:
        if self._cam is None or self._sl is None:
            return
        vs = getattr(self._sl, "VIDEO_SETTINGS", None)
        if vs is None or not hasattr(vs, name):
            return
        try:
            self._cam.set_camera_settings(getattr(vs, name), int(value))
        except Exception:
            pass

    def _apply_image_settings_locked(self, keys: set[str] | None = None) -> None:
        if self._cam is None or self._sl is None or not self._is_live:
            return
        z = self.zed_cfg
        target = keys if keys is not None else set(ZED_IMAGE_FIELDS)

        simple_map = {
            "brightness": ("BRIGHTNESS", z.brightness),
            "contrast": ("CONTRAST", z.contrast),
            "hue": ("HUE", z.hue),
            "saturation": ("SATURATION", z.saturation),
            "sharpness": ("SHARPNESS", z.sharpness),
            "gamma": ("GAMMA", z.gamma),
        }
        for field_name, (sdk_key, val) in simple_map.items():
            if field_name in target:
                self._set_video_setting_locked(sdk_key, int(val))

        if "aec_agc" in target or "exposure" in target or "gain" in target:
            self._set_video_setting_locked("AEC_AGC", 1 if z.aec_agc else 0)
            if not z.aec_agc:
                if "exposure" in target or "aec_agc" in target:
                    self._set_video_setting_locked("EXPOSURE", int(z.exposure))
                if "gain" in target or "aec_agc" in target:
                    self._set_video_setting_locked("GAIN", int(z.gain))

        if "whitebalance_auto" in target or "whitebalance_temperature" in target:
            self._set_video_setting_locked("WHITEBALANCE_AUTO", 1 if z.whitebalance_auto else 0)
            if not z.whitebalance_auto:
                self._set_video_setting_locked("WHITEBALANCE_TEMPERATURE", int(z.whitebalance_temperature))

    def get_settings_schema(self) -> dict[str, Any]:
        with self._cam_lock:
            return build_zed_settings_schema(self._zed_cfg, settings_path=self._settings_path)

    def save_settings(self, path: str | None = None) -> str:
        with self._cam_lock:
            target = Path(path).expanduser() if path else self._settings_path
            saved = save_zed_config(self._zed_cfg, target)
            self._settings_path = saved
            return str(saved)

    def apply_settings(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._cam_lock:
            changed, requires_reopen = self.zed_cfg.update_from_patch(patch)
            if changed & ZED_RUNTIME_FIELDS:
                self._apply_runtime_params_locked()
            if changed & ZED_IMAGE_FIELDS:
                self._apply_image_settings_locked(changed & ZED_IMAGE_FIELDS)
            return {
                "applied": True,
                "changed": sorted(changed),
                "requires_reopen": requires_reopen,
                "values": self.zed_cfg.to_dict(),
            }

    def reset_settings(self, section: str | None = None) -> dict[str, Any]:
        defaults = ZedSettingsConfig()
        sec = (section or "all").strip().lower()
        if sec == "camera_image":
            patch = {k: getattr(defaults, k) for k in ZED_IMAGE_FIELDS}
        elif sec == "depth_runtime":
            patch = {k: getattr(defaults, k) for k in ZED_RUNTIME_FIELDS}
        elif sec == "depth_init":
            patch = {k: getattr(defaults, k) for k in ZED_INIT_FIELDS}
        else:
            patch = defaults.to_dict()
        return self.apply_settings(patch)

    def open(self) -> None:
        sl = self._sl if self._sl is not None else _import_pyzed()
        self._sl = sl
        z = self.zed_cfg

        init_params = sl.InitParameters()
        init_params.camera_resolution = _select_zed_resolution(sl, z.resolution)
        init_params.camera_fps = int(z.fps)
        init_params.depth_mode = _select_zed_depth_mode(sl, z.depth_mode)
        prec = _select_zed_depth_precision(sl, z.depth_precision)
        if prec is not None and hasattr(init_params, "depth_precision"):
            init_params.depth_precision = prec
        init_params.coordinate_units = sl.UNIT.METER
        init_params.coordinate_system = sl.COORDINATE_SYSTEM.IMAGE
        init_params.depth_minimum_distance = float(z.depth_min_m)
        init_params.depth_maximum_distance = float(z.depth_max_m)
        if hasattr(init_params, "depth_stabilization"):
            init_params.depth_stabilization = int(z.depth_stabilization)

        src = (self.cfg.source or "auto").strip()
        self._is_live = True
        self._label = "ZED 2i"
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

        with self._cam_lock:
            self._cam = cam
            self._runtime_params = sl.RuntimeParameters()
            self._apply_runtime_params_locked()
            self._apply_image_settings_locked()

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
        with self._cam_lock:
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
                # NEON/SIMD accelerated BGRA->BGR (3-5x faster than NumPy slice copy on Jetson ARM)
                color_bgr = cv2.cvtColor(raw_img, cv2.COLOR_BGRA2BGR)
            else:
                color_bgr = np.array(raw_img, dtype=np.uint8, copy=True)

            # Copy float32 depth without scanning all 921k pixels on ARM CPU;
            # downstream depth_solver & colorize_depth_m already filter finite/range values.
            depth_m = np.array(self._depth_mat.get_data(), dtype=np.float32, copy=True)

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
                metadata={
                    "backend": "zed",
                    "source": self._label,
                    "depth_mode": self.zed_cfg.depth_mode,
                    "depth_precision": self.zed_cfg.depth_precision,
                },
            )

    def close(self) -> None:
        with self._cam_lock:
            for mat_attr in ("_image_mat", "_depth_mat"):
                mat = getattr(self, mat_attr, None)
                if mat is not None:
                    try:
                        if hasattr(mat, "free"):
                            mat.free()
                    except Exception:
                        pass
                    setattr(self, mat_attr, None)
            self._runtime_params = None
            if self._cam is not None:
                try:
                    self._cam.close()
                except Exception:
                    pass
                self._cam = None
