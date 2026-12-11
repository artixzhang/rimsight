"""Lightweight YOLO26 basketball detector, occlusion circle completion, and configurable Kalman tracker."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

from .hoop import _maybe_prefer_engine, select_device

DEFAULT_BALL_WEIGHT_NAME = "ball-yolo26n.pt"


def resolve_default_ball_weights(weights: str | Path | None = None) -> Path:
    """Locate the fine-tuned basketball model weights across explicit path, package, or repo root."""
    if weights is not None:
        p = Path(weights).expanduser()
        if p.exists():
            return p
        raise FileNotFoundError(f"Basketball model weights not found: {p}")

    pkg_dir = Path(__file__).resolve().parent.parent
    candidates = [
        pkg_dir / "assets" / DEFAULT_BALL_WEIGHT_NAME,
        pkg_dir.parent.parent / "weights" / DEFAULT_BALL_WEIGHT_NAME,
        Path.cwd() / "weights" / DEFAULT_BALL_WEIGHT_NAME,
        pkg_dir.parent.parent / "runs" / "detect" / "rimsight_ball_yolo26n" / "weights" / "best.pt",
    ]
    for cand in candidates:
        if cand.exists():
            return cand

    searched = "\n  - ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Could not locate default basketball weights '{DEFAULT_BALL_WEIGHT_NAME}'. Searched:\n  - {searched}\n"
        "Pass --ball-weights /path/to/ball_model.pt explicitly."
    )


@dataclass
class BallDetection:
    """Single detected/tracked basketball with completed full-circle geometry (in pixels)."""

    conf: float
    bbox_xyxy: np.ndarray  # shape (4,)
    center_xy: np.ndarray  # shape (2,): completed full circle center (cx, cy)
    radius_px: float  # completed full circle radius
    occluded: bool = False
    predicted: bool = False
    velocity_px_s: np.ndarray | None = None  # shape (2,): (vx, vy) in px/s when tracked
    track_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "conf": round(float(self.conf), 4),
            "bbox_xyxy": [round(float(v), 2) for v in self.bbox_xyxy],
            "center_xy": [round(float(self.center_xy[0]), 2), round(float(self.center_xy[1]), 2)],
            "radius_px": round(float(self.radius_px), 2),
            "occluded": bool(self.occluded),
            "predicted": bool(self.predicted),
        }
        if self.velocity_px_s is not None:
            out["velocity_px_s"] = [
                round(float(self.velocity_px_s[0]), 2),
                round(float(self.velocity_px_s[1]), 2),
            ]
        if self.track_id is not None:
            out["track_id"] = int(self.track_id)
        return out


def estimate_ball_circle(
    bbox_xyxy: np.ndarray,
    frame_shape: tuple[int, int] | None = None,
    *,
    prior_radius: float | None = None,
    occlusion_completion: bool = True,
) -> tuple[np.ndarray, float, bool]:
    """Estimate full circle (center_xy, radius_px, occluded) from a ball bbox.

    When the ball is clipped by the frame edge or partially occluded (aspect ratio < 0.82),
    reconstructs the full circle using the unclipped axis diameter and optional radius prior.
    """
    x1, y1, x2, y2 = map(float, bbox_xyxy[:4])
    bw = max(x2 - x1, 1.0)
    bh = max(y2 - y1, 1.0)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    clip_l = clip_r = clip_t = clip_b = False
    if frame_shape is not None:
        fh, fw = frame_shape[:2]
        margin = 3.0
        clip_l = x1 <= margin
        clip_r = x2 >= fw - margin
        clip_t = y1 <= margin
        clip_b = y2 >= fh - margin

    clipped = clip_l or clip_r or clip_t or clip_b
    aspect = min(bw, bh) / max(bw, bh)
    occluded = bool(clipped or aspect < 0.82)

    if not occlusion_completion or not occluded:
        radius = 0.25 * (bw + bh)
        return np.array([cx, cy], dtype=np.float64), float(radius), occluded

    # Reconstruct full radius from unclipped major axis (and optional temporal prior)
    radius = 0.5 * max(bw, bh)
    if prior_radius is not None and prior_radius > radius:
        # Smoothly adopt prior radius if both axes are clipped/occluded
        if (clip_l and clip_r) or (clip_t and clip_b) or (prior_radius <= 1.65 * radius):
            radius = 0.5 * radius + 0.5 * float(prior_radius)

    # Anchor center to the unclipped side when touching an image border
    if clip_l and not clip_r:
        cx = x2 - radius
    elif clip_r and not clip_l:
        cx = x1 + radius
    if clip_t and not clip_b:
        cy = y2 - radius
    elif clip_b and not clip_t:
        cy = y1 + radius

    return np.array([cx, cy], dtype=np.float64), float(radius), True


class BallDetector:
    """Lightweight YOLO26 basketball detector (PyTorch or native TensorRT .engine) with circle completion."""

    def __init__(
        self,
        weights: str | Path | None = None,
        device: str = "auto",
        conf: float = 0.35,
        imgsz: int = 640,
        min_radius_px: float = 4.0,
        max_aspect_ratio: float = 2.4,
        occlusion_completion: bool = True,
    ) -> None:
        resolved = resolve_default_ball_weights(weights)
        self.weights_path = _maybe_prefer_engine(
            resolved, explicit_weights=(weights is not None), device=device
        )
        self.conf = float(conf)
        self.imgsz = int(imgsz)
        self.min_radius_px = float(min_radius_px)
        self.max_aspect_ratio = float(max_aspect_ratio)
        self.occlusion_completion = bool(occlusion_completion)
        self.model: Any = None
        self._trt_runner: Any = None

        if self.weights_path.suffix.lower() == ".engine":
            from ..inference.trt_runtime import TensorRTRunner

            src_pt = resolved if resolved.suffix.lower() == ".pt" else None
            self._trt_runner = TensorRTRunner(
                self.weights_path, pt_path=src_pt, target_hint="ball"
            )
            self.device = "tensorrt"
        else:
            self.device = select_device(device)
            self.model = YOLO(str(self.weights_path))

    def detect(
        self,
        frame_bgr: np.ndarray,
        conf: float | None = None,
        occlusion_completion: bool | None = None,
        precomputed: tuple[np.ndarray, float, tuple[int, int]] | None = None,
    ) -> list[BallDetection]:
        """Run inference on a single BGR frame and return detected basketballs."""
        use_conf = self.conf if conf is None else float(conf)
        use_occ = self.occlusion_completion if occlusion_completion is None else bool(occlusion_completion)

        if self._trt_runner is not None:
            from ..inference.yolo_post import decode_yolo_detect, letterbox_bgr

            if precomputed is not None:
                blob, ratio, pad = precomputed
            else:
                blob, ratio, pad = letterbox_bgr(frame_bgr, new_shape=self._trt_runner.input_hw)
            raw_out = self._trt_runner.infer(blob)
            boxes_xyxy, confs = decode_yolo_detect(
                raw_out,
                conf_thres=use_conf,
                orig_shape=frame_bgr.shape[:2],
                ratio=ratio,
                pad=pad,
            )
            return self._parse_arrays(
                boxes_xyxy,
                confs,
                frame_bgr.shape[:2],
                min_radius_px=self.min_radius_px,
                max_aspect_ratio=self.max_aspect_ratio,
                occlusion_completion=use_occ,
            )

        results = self.model.predict(
            source=frame_bgr,
            conf=use_conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        return self._parse_result(
            results[0],
            frame_bgr.shape[:2],
            min_radius_px=self.min_radius_px,
            max_aspect_ratio=self.max_aspect_ratio,
            occlusion_completion=use_occ,
        )

    @classmethod
    def _parse_result(
        cls,
        res: Any,
        frame_shape: tuple[int, int],
        *,
        min_radius_px: float = 4.0,
        max_aspect_ratio: float = 2.4,
        occlusion_completion: bool = True,
    ) -> list[BallDetection]:
        if res.boxes is None or len(res.boxes) == 0:
            return []
        boxes_xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        return cls._parse_arrays(
            boxes_xyxy,
            confs,
            frame_shape,
            min_radius_px=min_radius_px,
            max_aspect_ratio=max_aspect_ratio,
            occlusion_completion=occlusion_completion,
        )

    @staticmethod
    def _parse_arrays(
        boxes_xyxy: np.ndarray,
        confs: np.ndarray,
        frame_shape: tuple[int, int],
        *,
        min_radius_px: float = 4.0,
        max_aspect_ratio: float = 2.4,
        occlusion_completion: bool = True,
    ) -> list[BallDetection]:
        dets: list[BallDetection] = []
        for i in range(len(boxes_xyxy)):
            box = boxes_xyxy[i].astype(np.float64)
            bw = max(float(box[2] - box[0]), 1.0)
            bh = max(float(box[3] - box[1]), 1.0)
            aspect = max(bw, bh) / min(bw, bh)
            if aspect > max_aspect_ratio:
                continue
            center, radius, occluded = estimate_ball_circle(
                box, frame_shape, occlusion_completion=occlusion_completion
            )
            if radius < min_radius_px:
                continue
            dets.append(
                BallDetection(
                    conf=float(confs[i]),
                    bbox_xyxy=box,
                    center_xy=center,
                    radius_px=radius,
                    occluded=occluded,
                    predicted=False,
                )
            )
        dets.sort(key=lambda d: d.conf, reverse=True)
        return dets


@dataclass
class BallKalmanConfig:
    """Configurable parameters for high-dynamic 2D basketball Kalman tracking."""

    enabled: bool = True
    min_hits: int = 1
    max_missed: int = 3
    # Acceleration variance in (px/s^2)^2: ~1.5e6 corresponds to ~1225 px/s^2 std (fast throws/bounces)
    process_noise_pos: float = 2.0e6
    process_noise_radius: float = 2.0e4
    measurement_noise_pos: float = 4.0  # px^2
    measurement_noise_radius: float = 4.0  # px^2
    occluded_pos_noise_mult: float = 3.0
    occluded_radius_noise_mult: float = 5.0
    gravity_px_s2: float = 0.0  # optional +Y downward gravity in px/s^2 for free flight
    gate_distance_radii: float = 8.0
    adaptive_accel_boost: bool = True  # inflate covariance on sudden bounce/throw so KF never lags
    occlusion_completion: bool = True


class _BallKalmanState:
    """6-state linear Kalman filter [cx, cy, r, vx, vy, vr] for one basketball track."""

    _H = np.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )

    def __init__(self, track_id: int, det: BallDetection, timestamp: float, cfg: BallKalmanConfig) -> None:
        self.track_id = track_id
        self.cfg = cfg
        self.x = np.array(
            [det.center_xy[0], det.center_xy[1], det.radius_px, 0.0, 0.0, 0.0],
            dtype=np.float64,
        )
        self.P = np.diag([25.0, 25.0, 16.0, 4000.0, 4000.0, 200.0]).astype(np.float64)
        self.last_t = float(timestamp)
        self.conf = float(det.conf)
        self.occluded = bool(det.occluded)
        self.hits = 1
        self.missed = 0
        self.confirmed = cfg.min_hits <= 1

    def predict(self, timestamp: float) -> None:
        dt = float(np.clip(timestamp - self.last_t, 1e-3, 0.25))
        self.last_t = float(timestamp)

        F = np.eye(6, dtype=np.float64)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt

        # Constant-velocity transition with optional 2D downward gravity control input
        self.x = F @ self.x
        if self.cfg.gravity_px_s2 != 0.0:
            self.x[1] += 0.5 * self.cfg.gravity_px_s2 * dt * dt
            self.x[4] += self.cfg.gravity_px_s2 * dt
        self.x[2] = max(4.0, float(self.x[2]))

        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        qp = self.cfg.process_noise_pos
        qr = self.cfg.process_noise_radius
        Q = np.zeros((6, 6), dtype=np.float64)
        for pos_i, vel_i, q in ((0, 3, qp), (1, 4, qp), (2, 5, qr)):
            Q[pos_i, pos_i] = 0.25 * dt4 * q
            Q[pos_i, vel_i] = 0.5 * dt3 * q
            Q[vel_i, pos_i] = 0.5 * dt3 * q
            Q[vel_i, vel_i] = dt2 * q

        self.P = F @ self.P @ F.T + Q

    def update(self, det: BallDetection, frame_shape: tuple[int, int] | None = None) -> None:
        # Re-estimate full circle using the Kalman radius prior when occluded
        center, radius, occluded = estimate_ball_circle(
            det.bbox_xyxy,
            frame_shape,
            prior_radius=float(self.x[2]),
            occlusion_completion=self.cfg.occlusion_completion,
        )
        z = np.array([center[0], center[1], radius], dtype=np.float64)

        pos_r = self.cfg.measurement_noise_pos * (
            self.cfg.occluded_pos_noise_mult if occluded else 1.0
        )
        rad_r = self.cfg.measurement_noise_radius * (
            self.cfg.occluded_radius_noise_mult if occluded else 1.0
        )
        R = np.diag([pos_r, pos_r, rad_r]).astype(np.float64)

        H = self._H
        y = z - H @ self.x
        S = H @ self.P @ H.T + R

        # Adaptive innovation boost: if ball abruptly accelerates/bounces (high NIS),
        # inflate prior covariance so the filter snaps to the new trajectory with zero lag.
        if self.cfg.adaptive_accel_boost and not occluded:
            nis = float(y[:2] @ np.linalg.inv(S[:2, :2]) @ y[:2])
            if nis > 9.0:
                boost = min(25.0, nis / 4.0)
                self.P[:2, :2] *= boost
                self.P[3:5, 3:5] *= boost
                S = H @ self.P @ H.T + R

        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.x[2] = max(4.0, float(self.x[2]))

        I = np.eye(6, dtype=np.float64)
        IKH = I - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ R @ K.T

        self.conf = 0.50 * self.conf + 0.50 * float(det.conf)
        self.occluded = occluded
        self.hits += 1
        self.missed = 0
        if self.hits >= self.cfg.min_hits:
            self.confirmed = True

    def to_detection(self) -> BallDetection:
        cx, cy, r, vx, vy, _ = self.x
        box = np.array([cx - r, cy - r, cx + r, cy + r], dtype=np.float64)
        return BallDetection(
            conf=float(self.conf),
            bbox_xyxy=box,
            center_xy=np.array([cx, cy], dtype=np.float64),
            radius_px=float(r),
            occluded=bool(self.occluded or self.missed > 0),
            predicted=bool(self.missed > 0),
            velocity_px_s=np.array([vx, vy], dtype=np.float64),
            track_id=self.track_id,
        )


class BallKalmanTracker:
    """Multi-target configurable 2D Kalman tracker for basketballs."""

    def __init__(self, config: BallKalmanConfig | None = None) -> None:
        self.config = config if config is not None else BallKalmanConfig()
        self._tracks: list[_BallKalmanState] = []
        self._next_id = 1

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        self.config.enabled = bool(value)
        if not self.config.enabled:
            self.reset()

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    def update(
        self,
        detections: list[BallDetection],
        *,
        frame_shape: tuple[int, int] | None = None,
        timestamp: float | None = None,
    ) -> list[BallDetection]:
        if not self.config.enabled:
            return detections

        now = time.perf_counter() if timestamp is None else float(timestamp)

        # 1. Predict all active tracks forward to `now`
        for trk in self._tracks:
            trk.predict(now)

        # 2. Greedy nearest-neighbor association gated by ball radius + velocity uncertainty
        pairs: list[tuple[float, int, int]] = []
        for ti, trk in enumerate(self._tracks):
            pred_c = trk.x[:2]
            pred_r = max(float(trk.x[2]), 10.0)
            vel_pad = 0.15 * float(np.linalg.norm(trk.x[3:5])) + 40.0
            gate = self.config.gate_distance_radii * pred_r + vel_pad
            for di, det in enumerate(detections):
                dist = float(np.linalg.norm(pred_c - det.center_xy))
                if dist <= gate:
                    pairs.append((dist, ti, di))

        pairs.sort(key=lambda item: item[0])
        matched_t: set[int] = set()
        matched_d: set[int] = set()
        for _, ti, di in pairs:
            if ti in matched_t or di in matched_d:
                continue
            matched_t.add(ti)
            matched_d.add(di)
            self._tracks[ti].update(detections[di], frame_shape=frame_shape)

        # 3. Coast unmatched confirmed tracks up to max_missed frames
        surviving: list[_BallKalmanState] = []
        for ti, trk in enumerate(self._tracks):
            if ti in matched_t:
                surviving.append(trk)
                continue
            trk.missed += 1
            if trk.confirmed and trk.missed <= self.config.max_missed:
                trk.conf *= 0.90
                surviving.append(trk)
        self._tracks = surviving

        # 4. Spawn new tracks for unmatched detections
        for di, det in enumerate(detections):
            if di in matched_d:
                continue
            self._tracks.append(_BallKalmanState(self._next_id, det, now, self.config))
            self._next_id += 1

        # 5. Emit confirmed tracks sorted by confidence descending
        outputs = [
            trk.to_detection()
            for trk in sorted(self._tracks, key=lambda t: t.conf, reverse=True)
            if trk.confirmed
        ]
        return outputs


def _draw_dashed_circle(
    img: np.ndarray,
    center: tuple[int, int],
    radius: int,
    color: tuple[int, int, int],
    thickness: int = 2,
    segments: int = 18,
) -> None:
    step = 360.0 / max(segments, 4)
    for k in range(segments):
        start_angle = k * step
        end_angle = start_angle + 0.55 * step
        cv2.ellipse(img, center, (radius, radius), 0.0, start_angle, end_angle, color, thickness, cv2.LINE_AA)


def draw_ball_detections(
    frame_bgr: np.ndarray,
    detections: list[BallDetection],
    *,
    alpha: float = 0.32,
    copy: bool = True,
) -> np.ndarray:
    """Draw translucent orange full-circle masks, centers, and labels for detected basketballs."""
    out = frame_bgr.copy() if copy else frame_bgr
    if not detections:
        return out

    h, w = out.shape[:2]
    fill_color = (0, 140, 255)  # Orange in BGR
    ring_color = (0, 180, 255)

    for det in detections:
        cx = int(round(float(det.center_xy[0])))
        cy = int(round(float(det.center_xy[1])))
        r = max(2, int(round(float(det.radius_px))))

        # Fast ROI-only alpha blend for >=50 Hz performance
        x1 = max(0, cx - r - 2)
        y1 = max(0, cy - r - 2)
        x2 = min(w, cx + r + 3)
        y2 = min(h, cy + r + 3)
        if x2 > x1 and y2 > y1:
            roi = out[y1:y2, x1:x2]
            overlay = roi.copy()
            cv2.circle(overlay, (cx - x1, cy - y1), r, fill_color, -1, cv2.LINE_AA)
            cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, dst=roi)

        # Solid ring normally; dashed ring when occlusion-completed or Kalman-predicted
        if det.occluded or det.predicted:
            _draw_dashed_circle(out, (cx, cy), r, ring_color, thickness=2)
        else:
            cv2.circle(out, (cx, cy), r, ring_color, 2, cv2.LINE_AA)

        # Center crosshair
        cv2.drawMarker(
            out, (cx, cy), (255, 255, 255), markerType=cv2.MARKER_CROSS, markerSize=10, thickness=1
        )

        # Label
        tag = f"ball #{det.track_id} {det.conf:.2f}" if det.track_id is not None else f"ball {det.conf:.2f}"
        if det.predicted:
            tag += " [KF]"
        elif det.occluded:
            tag += " [occ]"
        tx = max(6, min(w - 160, cx - r))
        ty = max(18, cy - r - 6)
        cv2.putText(out, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 190, 255), 2, cv2.LINE_AA)

    return out
