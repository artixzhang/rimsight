"""Unified 2D + 3D perception pipeline (RGB/RGB-D -> Detectors -> 3D Solvers -> Trackers -> SceneFrame)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from .config import RimSightConfig
from .geometry.depth import solve_backboard_3d, solve_ball_3d
from .geometry.pnp import IDENTITY_QUAT_WXYZ, Marker3D, RigidBody3D
from .geometry.tracker3d import Ball3DKalmanConfig, Ball3DKalmanTracker, RigidBody3DTracker
from .perception.ball import BallDetection, BallDetector, BallKalmanConfig, BallKalmanTracker
from .perception.hoop import HoopDetection, HoopDetector, HoopTracker
from .sources.base import CameraIntrinsics, RGBDFrame


@dataclass
class SceneFrame:
    """Complete per-frame perception output consumed by live UI, Publishers, Recorder, and Web UI."""

    frame_id: int
    timestamp_ns: int
    timestamp_s: float
    has_depth: bool
    solver_mode: str
    intrinsics: CameraIntrinsics
    hoops_2d: list[HoopDetection] = field(default_factory=list)
    balls_2d: list[BallDetection] = field(default_factory=list)
    rigid_bodies: list[RigidBody3D] = field(default_factory=list)
    markers: list[Marker3D] = field(default_factory=list)

    def to_mocap_payload(
        self,
        seq: int,
        *,
        recording: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build a RoboJuDo / NOKOV-semantic JSON payload (camera robot_z_up, meters, wxyz)."""
        ts = float(self.timestamp_s)
        basket_rb = next((rb for rb in self.rigid_bodies if rb.valid), None)
        ball_mk = next((mk for mk in self.markers if mk.valid), None)

        basket_entry = (
            {
                "position": [round(float(v), 5) for v in basket_rb.position_m],
                "orientation": [round(float(v), 6) for v in basket_rb.orientation_wxyz],
                "valid": True,
                "last_update_time": ts,
            }
            if basket_rb is not None
            else {
                "position": [0.0, 0.0, 0.0],
                "orientation": [1.0, 0.0, 0.0, 0.0],
                "valid": False,
            }
        )

        ball_entry = (
            {
                "position": [round(float(v), 5) for v in ball_mk.position_m],
                "orientation": [float(v) for v in IDENTITY_QUAT_WXYZ],
                "valid": True,
                "last_update_time": ts,
            }
            if ball_mk is not None
            else {
                "position": [0.0, 0.0, 0.0],
                "orientation": [1.0, 0.0, 0.0, 0.0],
                "valid": False,
            }
        )

        payload: dict[str, Any] = {
            "schema_version": 1,
            "frame": "camera",
            "axes": "robot_z_up",
            "position_unit": "m",
            "quat_order": "wxyz",
            "seq": int(seq),
            "frame_id": int(self.frame_id),
            "timestamp": ts,
            "timestamp_ns": int(self.timestamp_ns),
            "has_depth": bool(self.has_depth),
            "solver_mode": self.solver_mode,
            "rigid_bodies": [rb.to_dict() for rb in self.rigid_bodies],
            "markers": [mk.to_dict() for mk in self.markers],
            "basket_status": "valid" if basket_rb is not None else "missing",
            "basket": basket_entry,
            "ball_status": "valid" if ball_mk is not None else "missing",
            "ball": ball_entry,
        }
        if recording is not None:
            payload["recording"] = recording
        return payload

    def to_web_overlay(self, seq: int, *, fps: float, recording: dict[str, Any]) -> dict[str, Any]:
        """Structured frame payload for Web Canvas vector rendering (zero server-side pixel drawing)."""
        base = self.to_mocap_payload(seq, recording=recording)
        base["fps"] = round(float(fps), 1)
        base["image_size"] = [int(self.intrinsics.width), int(self.intrinsics.height)]
        base["hoops_2d"] = [
            {
                "id": int(h.track_id) if h.track_id is not None else idx + 1,
                "conf": round(float(h.conf), 3),
                "corners_xy": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in h.corners_xy[:4]],
                "hoop_geom_xy": [round(float(h.hoop_target_geom_xy[0]), 1), round(float(h.hoop_target_geom_xy[1]), 1)],
            }
            for idx, h in enumerate(self.hoops_2d)
        ]
        base["balls_2d"] = [
            {
                "id": int(b.track_id) if b.track_id is not None else 101 + idx,
                "conf": round(float(b.conf), 3),
                "center_xy": [round(float(b.center_xy[0]), 1), round(float(b.center_xy[1]), 1)],
                "radius_px": round(float(b.radius_px), 1),
                "occluded": bool(b.occluded),
                "predicted": bool(b.predicted),
            }
            for idx, b in enumerate(self.balls_2d)
        ]
        base["rigid_bodies_vis"] = [
            {
                **rb.to_dict(),
                "rim_ring_2d": (
                    [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in rb.rim_ring_2d_px]
                    if rb.rim_ring_2d_px is not None
                    else None
                ),
                "net_ring_2d": (
                    [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in rb.net_ring_2d_px]
                    if rb.net_ring_2d_px is not None
                    else None
                ),
                "bracket_2d": (
                    [
                        [[round(float(bar[0, 0]), 1), round(float(bar[0, 1]), 1)], [round(float(bar[1, 0]), 1), round(float(bar[1, 1]), 1)]]
                        for bar in rb.bracket_2d_px
                    ]
                    if rb.bracket_2d_px is not None
                    else None
                ),
                "rim_center_2d": (
                    [round(float(rb.rim_center_2d_px[0]), 1), round(float(rb.rim_center_2d_px[1]), 1)]
                    if rb.rim_center_2d_px is not None
                    else None
                ),
                "axes_2d": (
                    [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in rb.axes_2d_px]
                    if rb.axes_2d_px is not None
                    else None
                ),
            }
            for rb in self.rigid_bodies
            if rb.valid
        ]
        base["markers_vis"] = [
            {
                **mk.to_dict(),
                "center_2d": (
                    [round(float(mk.center_2d_px[0]), 1), round(float(mk.center_2d_px[1]), 1)]
                    if mk.center_2d_px is not None
                    else None
                ),
            }
            for mk in self.markers
            if mk.valid
        ]
        return base


DEPTH_COLORMAPS = ("gray", "gray_inv", "bone", "inferno", "turbo")


def colorize_depth_m(
    depth_m: np.ndarray,
    min_d: float = 0.35,
    max_d: float = 10.0,
    colormap: str = "gray",
) -> np.ndarray:
    """Render a BGR depth preview with perceptual log scaling (gray | gray_inv | bone | inferno | turbo)."""
    style = (colormap or "gray").strip().lower()
    valid = np.isfinite(depth_m) & (depth_m >= min_d) & (depth_m <= max_d)
    norm = np.zeros(depth_m.shape[:2], dtype=np.uint8)
    if np.any(valid):
        # Perceptual log scaling prevents near-range white blowout while keeping far-range contrast
        span = max(max_d - min_d, 1e-3)
        scaled = np.log1p(np.clip(depth_m[valid] - min_d, 0.0, span)) / np.log1p(span)
        if style == "gray_inv":
            # Near dark -> far bright (valid near pixels >= 16 so they stay distinct from invalid black)
            norm[valid] = np.clip(16.0 + scaled * 239.0, 16.0, 255.0).astype(np.uint8)
        else:
            # Near bright -> far dark (keep valid far pixels >= 14 so they stay distinct from invalid black)
            norm[valid] = np.clip(255.0 - scaled * 241.0, 14.0, 255.0).astype(np.uint8)

    if style in ("gray", "gray_inv", "grayscale"):
        colored = cv2.cvtColor(norm, cv2.COLOR_GRAY2BGR)
        colored[~valid] = (0, 0, 0)
        return colored

    cmap_table = {
        "bone": cv2.COLORMAP_BONE,
        "inferno": cv2.COLORMAP_INFERNO,
        "turbo": cv2.COLORMAP_TURBO,
    }
    cmap = cmap_table.get(style, cv2.COLORMAP_TURBO)
    colored = cv2.applyColorMap(norm, cmap)
    colored[~valid] = (14, 14, 14)
    return colored


class Scene3DPipeline:
    """Stateful dual-target 2D detection + 3D Depth/PnP solving + 2D/3D tracking pipeline."""

    def __init__(self, cfg: RimSightConfig) -> None:
        self.cfg = cfg
        self.hoop_detector: HoopDetector | None = None
        self.ball_detector: BallDetector | None = None
        self.active_device: str = cfg.detection.device

        if cfg.detection.mode in ("both", "hoop"):
            self.hoop_detector = HoopDetector(
                weights=cfg.detection.hoop_weights,
                device=cfg.detection.device,
                conf=cfg.detection.hoop_conf,
                imgsz=cfg.detection.imgsz,
                offset_ratio=cfg.physical.effective_hoop_offset_ratio,
                min_kpt_conf=cfg.detection.hoop_min_kpt_conf,
            )
            self.active_device = self.hoop_detector.device

        if cfg.detection.mode in ("both", "ball"):
            self.ball_detector = BallDetector(
                weights=cfg.detection.ball_weights,
                device=cfg.detection.device,
                conf=cfg.detection.ball_conf,
                imgsz=cfg.detection.imgsz,
                occlusion_completion=cfg.solver.occlusion_completion,
            )
            self.active_device = self.ball_detector.device

        self.hoop_tracker = HoopTracker(
            min_hits=cfg.tracking.hoop_min_hits,
            max_missed=cfg.tracking.hoop_max_missed,
        )
        self.ball_tracker = BallKalmanTracker(
            BallKalmanConfig(
                enabled=cfg.tracking.ball_kalman_enabled,
                min_hits=cfg.tracking.ball_min_hits,
                max_missed=cfg.tracking.ball_max_missed,
                process_noise_pos=cfg.tracking.ball_process_noise_pos,
                measurement_noise_pos=cfg.tracking.ball_measurement_noise_pos,
                gravity_px_s2=cfg.tracking.ball_gravity_px_s2,
                adaptive_accel_boost=cfg.tracking.ball_adaptive_accel_boost,
                occlusion_completion=cfg.solver.occlusion_completion,
            )
        )
        self.rb_tracker = RigidBody3DTracker(enabled=cfg.tracking.hoop_3d_smooth_enabled)
        self.ball_3d_tracker = Ball3DKalmanTracker(
            Ball3DKalmanConfig(
                enabled=cfg.tracking.ball_3d_kalman_enabled,
                gravity_z_m_s2=cfg.tracking.ball_3d_gravity_z_m_s2,
                adaptive_accel_boost=cfg.tracking.ball_adaptive_accel_boost,
                max_missed=cfg.tracking.ball_max_missed,
            )
        )

        self._frame_counter: int = 0
        self._last_hoops_2d: list[HoopDetection] = []
        self._last_rigid_bodies: list[RigidBody3D] = []

    def reset_trackers(self) -> None:
        self.hoop_tracker.reset()
        self.ball_tracker.reset()
        self.rb_tracker.reset()
        self.ball_3d_tracker.reset()
        self._frame_counter = 0
        self._last_hoops_2d = []
        self._last_rigid_bodies = []

    def sync_from_config(self) -> None:
        """Apply live configuration edits (from CLI hotkeys or Web UI) without restarting."""
        if self.hoop_detector is None and self.cfg.detection.mode in ("both", "hoop"):
            self.hoop_detector = HoopDetector(
                weights=self.cfg.detection.hoop_weights,
                device=self.cfg.detection.device,
                conf=self.cfg.detection.hoop_conf,
                imgsz=self.cfg.detection.imgsz,
                offset_ratio=self.cfg.physical.effective_hoop_offset_ratio,
                min_kpt_conf=self.cfg.detection.hoop_min_kpt_conf,
            )
            self.active_device = self.hoop_detector.device
        if self.ball_detector is None and self.cfg.detection.mode in ("both", "ball"):
            self.ball_detector = BallDetector(
                weights=self.cfg.detection.ball_weights,
                device=self.cfg.detection.device,
                conf=self.cfg.detection.ball_conf,
                imgsz=self.cfg.detection.imgsz,
                occlusion_completion=self.cfg.solver.occlusion_completion,
            )
            self.active_device = self.ball_detector.device
        self.ball_tracker.enabled = self.cfg.tracking.ball_kalman_enabled
        self.ball_tracker.config.occlusion_completion = self.cfg.solver.occlusion_completion
        self.rb_tracker.enabled = self.cfg.tracking.hoop_3d_smooth_enabled
        self.ball_3d_tracker.enabled = self.cfg.tracking.ball_3d_kalman_enabled
        self.ball_3d_tracker.config.gravity_z_m_s2 = self.cfg.tracking.ball_3d_gravity_z_m_s2

    def process(self, rgbd: RGBDFrame, *, timestamp_mono: float | None = None) -> SceneFrame:
        t = rgbd.timestamp_s if timestamp_mono is None else float(timestamp_mono)
        frame = rgbd.color_bgr
        eff_offset = self.cfg.physical.effective_hoop_offset_ratio

        self._frame_counter += 1
        hoop_stride = max(1, int(getattr(self.cfg.detection, "hoop_stride", 1)))
        run_hoop = (
            self.hoop_detector is not None
            and self.cfg.detection.mode in ("both", "hoop")
            and ((self._frame_counter - 1) % hoop_stride == 0 or not self._last_hoops_2d)
        )
        run_ball = self.ball_detector is not None and self.cfg.detection.mode in ("both", "ball")

        hoops_2d: list[HoopDetection] = []
        balls_2d: list[BallDetection] = []

        # Fast path: both models run native TensorRT with identical input shape ->
        # fused single letterbox + concurrent dual-stream GPU execution!
        can_dual_trt = (
            run_hoop
            and run_ball
            and getattr(self.hoop_detector, "_trt_runner", None) is not None
            and getattr(self.ball_detector, "_trt_runner", None) is not None
            and self.hoop_detector._trt_runner.input_hw == self.ball_detector._trt_runner.input_hw
        )
        if can_dual_trt:
            from .inference.yolo_post import decode_yolo_detect, decode_yolo_pose, letterbox_bgr

            hoop_runner = self.hoop_detector._trt_runner  # type: ignore[union-attr]
            ball_runner = self.ball_detector._trt_runner  # type: ignore[union-attr]
            blob, ratio, pad = letterbox_bgr(frame, new_shape=hoop_runner.input_hw)
            # Launch BOTH engines concurrently on their independent CUDA streams
            ball_runner.submit(blob)
            hoop_runner.submit(blob)

            # Wait for fast ball model first (~4.7ms) & decode on CPU while hoop finishes on GPU (~8.1ms)
            raw_b = ball_runner.wait(copy=False)
            b_boxes, b_confs = decode_yolo_detect(
                raw_b,
                conf_thres=float(self.cfg.detection.ball_conf),
                orig_shape=frame.shape[:2],
                ratio=ratio,
                pad=pad,
            )
            raw_balls = self.ball_detector._parse_arrays(  # type: ignore[union-attr]
                b_boxes,
                b_confs,
                frame.shape[:2],
                min_radius_px=self.ball_detector.min_radius_px,  # type: ignore[union-attr]
                max_aspect_ratio=self.ball_detector.max_aspect_ratio,  # type: ignore[union-attr]
                occlusion_completion=self.cfg.solver.occlusion_completion,
            )
            balls_2d = self.ball_tracker.update(raw_balls, frame_shape=frame.shape[:2], timestamp=t)

            raw_h = hoop_runner.wait(copy=False)
            h_boxes, h_confs, h_kpts_xy, h_kpts_conf = decode_yolo_pose(
                raw_h,
                conf_thres=float(self.cfg.detection.hoop_conf),
                orig_shape=frame.shape[:2],
                ratio=ratio,
                pad=pad,
                num_kpts=5,
            )
            raw_hoops = self.hoop_detector._parse_arrays(  # type: ignore[union-attr]
                h_boxes,
                h_confs,
                h_kpts_xy,
                h_kpts_conf,
                eff_offset,
                min_kpt_conf=self.hoop_detector.min_kpt_conf,  # type: ignore[union-attr]
                validate_geometry=self.hoop_detector.validate_geometry,  # type: ignore[union-attr]
            )
            hoops_2d = (
                self.hoop_tracker.update(raw_hoops, offset_ratio=eff_offset, timestamp=t)
                if self.cfg.tracking.hoop_smooth_enabled
                else raw_hoops
            )
            self._last_hoops_2d = hoops_2d
        else:
            if run_hoop:
                raw_hoops = self.hoop_detector.detect(  # type: ignore[union-attr]
                    frame,
                    conf=self.cfg.detection.hoop_conf,
                    offset_ratio=eff_offset,
                )
                hoops_2d = (
                    self.hoop_tracker.update(raw_hoops, offset_ratio=eff_offset, timestamp=t)
                    if self.cfg.tracking.hoop_smooth_enabled
                    else raw_hoops
                )
                self._last_hoops_2d = hoops_2d
            elif self.cfg.detection.mode in ("both", "hoop"):
                hoops_2d = self._last_hoops_2d

            if run_ball:
                raw_balls = self.ball_detector.detect(  # type: ignore[union-attr]
                    frame,
                    conf=self.cfg.detection.ball_conf,
                    occlusion_completion=self.cfg.solver.occlusion_completion,
                )
                balls_2d = self.ball_tracker.update(
                    raw_balls, frame_shape=frame.shape[:2], timestamp=t
                )

        # 2. 3D solving (Depth / PnP / Hybrid)
        rigid_bodies: list[RigidBody3D] = []
        markers: list[Marker3D] = []
        depth_for_solver = rgbd.depth_m if self.cfg.solver.depth_enabled else None

        if self.cfg.solver.depth_enabled or self.cfg.solver.pnp_enabled:
            if run_hoop:
                for idx, hd in enumerate(hoops_2d):
                    rb = solve_backboard_3d(
                        hd,
                        depth_for_solver,
                        rgbd.intrinsics,
                        self.cfg.physical,
                        self.cfg.solver,
                        body_id=idx + 1,
                        name="basket" if idx == 0 else f"basket_{idx}",
                    )
                    if rb is not None:
                        rigid_bodies.append(rb)
                self._last_rigid_bodies = rigid_bodies
            elif self.cfg.detection.mode in ("both", "hoop"):
                rigid_bodies = self._last_rigid_bodies

            for idx, bd in enumerate(balls_2d):
                mk = solve_ball_3d(
                    bd,
                    depth_for_solver,
                    rgbd.intrinsics,
                    self.cfg.physical,
                    self.cfg.solver,
                    marker_id=101 + idx,
                    name="ball" if idx == 0 else f"ball_{idx}",
                )
                if mk is not None:
                    markers.append(mk)

        # 3. 3D temporal filtering
        rigid_bodies = self.rb_tracker.update(rigid_bodies, timestamp=t)
        markers = self.ball_3d_tracker.update(markers, timestamp=t)

        effective_mode = (
            rigid_bodies[0].solver_used
            if rigid_bodies
            else (markers[0].solver_used if markers else self.cfg.solver.mode)
        )
        return SceneFrame(
            frame_id=rgbd.frame_id,
            timestamp_ns=rgbd.timestamp_ns,
            timestamp_s=rgbd.timestamp_s,
            has_depth=rgbd.has_depth,
            solver_mode=effective_mode,
            intrinsics=rgbd.intrinsics,
            hoops_2d=hoops_2d,
            balls_2d=balls_2d,
            rigid_bodies=rigid_bodies,
            markers=markers,
        )
