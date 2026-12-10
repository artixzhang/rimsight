"""Offline RGB-D / Stereo / IMU replay CameraProvider.

Supports:
1. Recorded RimSight session folders (`recordings/<session>/` containing `video.mp4` + `frames.jsonl`
   + optional `right.mp4` + `intrinsics.json`, or full `rgbd/*.npz` archives) — reproducing exact
   per-frame IMU gravity vectors, rectified stereo right images, baseline, and camera intrinsics.
2. Standalone `.npz` frame directories (or a single `.npz` file).
3. Standard `.mp4` / `.mov` video files (auto-loads sibling `right.mp4` / `frames.jsonl` / `intrinsics.json`
   if the video resides inside a recorded session directory).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from .base import CameraIntrinsics, CameraProvider, RGBDFrame

if TYPE_CHECKING:
    from ..config import CameraConfig


def _load_intrinsics_json(path: Path) -> tuple[CameraIntrinsics | None, float | None]:
    if not path.exists():
        return None, None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        intr = CameraIntrinsics(
            fx=float(raw["fx"]),
            fy=float(raw["fy"]),
            cx=float(raw["cx"]),
            cy=float(raw["cy"]),
            width=int(raw["width"]),
            height=int(raw["height"]),
            dist_coeffs=tuple(float(v) for v in raw.get("dist_coeffs", [0, 0, 0, 0, 0])),
            estimated=bool(raw.get("estimated", False)),
        )
        b_raw = raw.get("stereo_baseline_m")
        baseline = float(b_raw) if b_raw is not None and float(b_raw) > 1e-4 else None
        return intr, baseline
    except Exception:
        return None, None


def _load_frames_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as fp:
            for line in fp:
                s = line.strip()
                if not s:
                    continue
                try:
                    out.append(json.loads(s))
                except json.JSONDecodeError:
                    continue
    except Exception:
        return []
    return out


class ReplaySource(CameraProvider):
    """Deterministic offline replay of recorded RGB-D / Stereo / IMU sessions or video files."""

    def __init__(self, cfg: CameraConfig, *, loop: bool = False, realtime: bool = False) -> None:
        self.cfg = cfg
        self.path = Path(cfg.source).expanduser()
        self.loop = bool(loop)
        self.realtime = bool(realtime)
        self._npz_files: list[Path] = []
        self._cap: cv2.VideoCapture | None = None
        self._cap_right: cv2.VideoCapture | None = None
        self._frame_records: list[dict[str, Any]] = []
        self._idx: int = 0
        self._frame_id: int = 0
        self._intrinsics: CameraIntrinsics | None = None
        self._baseline_m: float | None = None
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

        self._npz_files = []
        self._cap = None
        self._cap_right = None
        self._frame_records = []
        self._intrinsics = None
        self._baseline_m = None

        if self.path.is_dir():
            direct_npz = sorted(self.path.glob("*.npz"))
            rgbd_dir = self.path / "rgbd"
            nested_npz = sorted(rgbd_dir.glob("*.npz")) if rgbd_dir.is_dir() else []
            video_path = self.path / "video.mp4"
            right_path = self.path / "right.mp4"
            jsonl_path = self.path / "frames.jsonl"

            self._frame_records = _load_frames_jsonl(jsonl_path)
            intr, base = _load_intrinsics_json(self.path / "intrinsics.json")
            if intr is None:
                intr, base = _load_intrinsics_json(rgbd_dir / "intrinsics.json")
            self._intrinsics = intr
            self._baseline_m = base

            if direct_npz:
                self._npz_files = direct_npz
            elif nested_npz and (not video_path.exists() or len(nested_npz) >= max(1, int(0.9 * len(self._frame_records)))):
                self._npz_files = nested_npz
            elif video_path.exists():
                self._cap = cv2.VideoCapture(str(video_path))
                if not self._cap.isOpened():
                    raise RuntimeError(f"Failed to open recorded session video: {video_path}")
                if right_path.exists():
                    cap_r = cv2.VideoCapture(str(right_path))
                    if cap_r.isOpened():
                        self._cap_right = cap_r
            elif nested_npz:
                self._npz_files = nested_npz
            else:
                raise RuntimeError(
                    f"No .npz RGB-D frames or video.mp4 found in replay directory: {self.path}"
                )
        elif self.path.suffix.lower() == ".npz":
            self._npz_files = [self.path]
            intr, base = _load_intrinsics_json(self.path.parent / "intrinsics.json")
            self._intrinsics = intr
            self._baseline_m = base
        else:
            self._cap = cv2.VideoCapture(str(self.path))
            if not self._cap.isOpened():
                raise RuntimeError(f"Failed to open replay video: {self.path}")
            # Auto-detect recorded session sidecars if opening recordings/<session>/video.mp4 directly
            if self.path.name == "video.mp4":
                sess_dir = self.path.parent
                intr, base = _load_intrinsics_json(sess_dir / "intrinsics.json")
                self._intrinsics = intr
                self._baseline_m = base
                self._frame_records = _load_frames_jsonl(sess_dir / "frames.jsonl")
                right_path = sess_dir / "right.mp4"
                if right_path.exists():
                    cap_r = cv2.VideoCapture(str(right_path))
                    if cap_r.isOpened():
                        self._cap_right = cap_r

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

    def _extract_sensors_from_record(self, rec: dict[str, Any] | None) -> tuple[np.ndarray | None, float | None, int | None]:
        if not isinstance(rec, dict):
            return None, self._baseline_m, None
        sensors = rec.get("sensors") if isinstance(rec.get("sensors"), dict) else {}
        g_raw = sensors.get("gravity_opt")
        gravity: np.ndarray | None = None
        if isinstance(g_raw, list) and len(g_raw) == 3:
            g_arr = np.asarray(g_raw, dtype=np.float64)
            if np.all(np.isfinite(g_arr)) and float(np.linalg.norm(g_arr)) > 0.1:
                gravity = g_arr / float(np.linalg.norm(g_arr))
        b_raw = sensors.get("stereo_baseline_m")
        baseline = float(b_raw) if b_raw is not None and float(b_raw) > 1e-4 else self._baseline_m
        ts_raw = rec.get("timestamp_ns")
        ts_ns = int(ts_raw) if ts_raw is not None else None
        return gravity, baseline, ts_ns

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
                right = (
                    np.asarray(data["right_bgr"], dtype=np.uint8)
                    if "right_bgr" in data.files
                    else None
                )
                gravity = (
                    np.asarray(data["gravity_opt"], dtype=np.float64).reshape(3)
                    if "gravity_opt" in data.files
                    else None
                )
                baseline = (
                    float(data["stereo_baseline_m"])
                    if "stereo_baseline_m" in data.files
                    else self._baseline_m
                )
                if self.cfg.mirror:
                    color = cv2.flip(color, 1)
                    if depth is not None:
                        depth = cv2.flip(depth, 1)
                    right = None  # Mirrored image breaks left/right epipolar ordering
                    if gravity is not None:
                        gravity = gravity.copy()
                        gravity[0] = -gravity[0]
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
                right_bgr=right,
                stereo_baseline_m=baseline if right is not None else None,
                gravity_opt=gravity,
                intrinsics=intr,
                metadata={"backend": "replay", "file": str(npz_path)},
            )

        if self._cap is not None and self._cap.isOpened():
            ok, frame = self._cap.read()
            if not ok or frame is None:
                if self.loop:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    if self._cap_right is not None:
                        self._cap_right.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self._idx = 0
                    ok, frame = self._cap.read()
                if not ok or frame is None:
                    return None

            right_frame: np.ndarray | None = None
            if self._cap_right is not None and self._cap_right.isOpened():
                ok_r, r_im = self._cap_right.read()
                if ok_r and r_im is not None:
                    right_frame = r_im

            rec = self._frame_records[self._idx] if self._idx < len(self._frame_records) else None
            self._idx += 1
            gravity, baseline, rec_ts_ns = self._extract_sensors_from_record(rec)

            if self.cfg.mirror:
                frame = cv2.flip(frame, 1)
                right_frame = None
                if gravity is not None:
                    gravity = gravity.copy()
                    gravity[0] = -gravity[0]

            h, w = frame.shape[:2]
            if self._intrinsics is None or self._intrinsics.width != w or self._intrinsics.height != h:
                from ..config import CameraIntrinsicsConfig

                self._intrinsics = CameraIntrinsics.from_config(
                    self.cfg.intrinsics or CameraIntrinsicsConfig(), w, h
                )
            self._frame_id += 1
            return RGBDFrame(
                frame_id=self._frame_id,
                timestamp_ns=rec_ts_ns if rec_ts_ns is not None else time.time_ns(),
                color_bgr=frame,
                depth_m=None,
                right_bgr=right_frame,
                stereo_baseline_m=baseline if right_frame is not None else None,
                gravity_opt=gravity,
                intrinsics=self._intrinsics,
                metadata={"backend": "replay", "file": str(self.path)},
            )

        return None

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._cap_right is not None:
            self._cap_right.release()
            self._cap_right = None
