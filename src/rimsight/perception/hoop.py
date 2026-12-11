"""Core cross-platform YOLO26-Pose detector and temporal tracker for basketball backboard & hoop."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics import YOLO

CORNER_NAMES = ("top_left", "top_right", "bottom_right", "bottom_left")
DEFAULT_OFFSET_RATIO = 0.20
DEFAULT_HOOP_WEIGHT_NAME = "hoop-yolo26s-pose.pt"
DEFAULT_WEIGHT_NAME = DEFAULT_HOOP_WEIGHT_NAME


def select_device(requested: str = "auto") -> str:
    """Automatically pick the best inference/training device: CUDA -> Apple MPS -> CPU."""
    if requested and requested.lower() in ("tensorrt", "trt"):
        return "tensorrt"
    if requested and requested.lower() != "auto":
        return requested
    if torch.cuda.is_available():
        return "0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def describe_device(device: str) -> str:
    """Human-readable device description for logging / HUD display."""
    if device in ("tensorrt", "trt"):
        return "tensorrt (native FP16)"
    if device == "mps":
        return "mps (Apple Silicon)"
    if device == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        try:
            idx = int(device.split(",")[0]) if device.isdigit() else 0
            return f"cuda:{idx} ({torch.cuda.get_device_name(idx)})"
        except Exception:
            return f"cuda:{device}"
    return device


def _maybe_prefer_engine(pt_path: Path, *, explicit_weights: bool, device: str) -> Path:
    """Use sibling .engine automatically when TensorRT is requested or available with compiled engines."""
    if pt_path.suffix.lower() == ".engine":
        return pt_path
    req = (device or "auto").strip().lower()
    engine_cand = pt_path.with_suffix(".engine")
    if req in ("tensorrt", "trt"):
        if engine_cand.exists():
            return engine_cand
        raise FileNotFoundError(
            f"TensorRT requested (--device {device}) but compiled engine not found: {engine_cand}\n"
            "Build it on this device with: rimsight export --format trt-native --target all"
        )
    if req == "auto" and not explicit_weights and engine_cand.exists():
        from ..inference.trt_runtime import is_native_trt_available

        if is_native_trt_available():
            return engine_cand
    return pt_path


def resolve_default_weights(weights: str | Path | None = None) -> Path:
    """Locate the fine-tuned model weights across explicit path, installed package, or repo root."""
    if weights is not None:
        p = Path(weights).expanduser()
        if p.exists():
            return p
        raise FileNotFoundError(f"Model weights not found: {p}")

    pkg_dir = Path(__file__).resolve().parent.parent
    candidates = [
        pkg_dir / "assets" / DEFAULT_HOOP_WEIGHT_NAME,
        pkg_dir.parent.parent / "weights" / DEFAULT_HOOP_WEIGHT_NAME,
        Path.cwd() / "weights" / DEFAULT_HOOP_WEIGHT_NAME,
        pkg_dir.parent.parent / "runs" / "pose" / "rimsight_yolo26s_pose" / "weights" / "best.pt",
        pkg_dir.parent.parent / "runs" / "pose" / "yolo26s_hoop_pose" / "weights" / "best.pt",
        pkg_dir.parent.parent / "runs" / "pose" / "rimsight_yolo26s_pose" / "weights" / "last.pt",
    ]
    for cand in candidates:
        if cand.exists():
            return cand

    searched = "\n  - ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Could not locate default weights '{DEFAULT_WEIGHT_NAME}'. Searched:\n  - {searched}\n"
        "Pass --weights /path/to/model.pt explicitly."
    )


def order_quad_corners(corners_xy: np.ndarray) -> np.ndarray:
    """Canonically order 4 corners as [TL, TR, BR, BL] to prevent twisted quads."""
    pts = np.asarray(corners_xy, dtype=np.float64)[:4]
    idx_x = np.argsort(pts[:, 0])
    left = pts[idx_x[:2]]
    right = pts[idx_x[2:]]
    tl, bl = left[np.argsort(left[:, 1])]
    tr, br = right[np.argsort(right[:, 1])]
    return np.array([tl, tr, br, bl], dtype=np.float64)


def _quad_area(quad: np.ndarray) -> float:
    x, y = quad[:, 0], quad[:, 1]
    return 0.5 * float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def validate_backboard_quad(
    corners_xy: np.ndarray,
    bbox_xyxy: np.ndarray,
    *,
    hoop_pred_xy: np.ndarray | None = None,
    kpt_conf: np.ndarray | None = None,
    min_kpt_conf: float = 0.35,
    min_edge_px: float = 12.0,
    min_area_px: float = 250.0,
) -> bool:
    """Reject geometrically impossible or low-confidence backboard corner predictions."""
    if corners_xy.shape != (4, 2) or not np.all(np.isfinite(corners_xy)):
        return False

    if kpt_conf is not None and len(kpt_conf) >= 4:
        corner_confs = np.asarray(kpt_conf[:4], dtype=np.float64)
        if float(corner_confs.min()) < min_kpt_conf:
            return False

    tl, tr, br, bl = corners_xy

    # 1. Convexity with consistent clockwise winding in image coordinates (x right, y down)
    crosses = []
    for i in range(4):
        v1 = corners_xy[(i + 1) % 4] - corners_xy[i]
        v2 = corners_xy[(i + 2) % 4] - corners_xy[(i + 1) % 4]
        crosses.append(float(v1[0] * v2[1] - v1[1] * v2[0]))
    if not all(c > 1e-3 for c in crosses):
        return False

    # 2. Edge lengths and area sanity
    top_len = float(np.linalg.norm(tr - tl))
    bot_len = float(np.linalg.norm(br - bl))
    left_len = float(np.linalg.norm(bl - tl))
    right_len = float(np.linalg.norm(br - tr))
    if min(top_len, bot_len, left_len, right_len) < min_edge_px:
        return False

    area = _quad_area(corners_xy)
    if area < min_area_px:
        return False

    # 3. Physically plausible perspective trapezoid ratios
    horiz_ratio = max(top_len, bot_len) / max(min(top_len, bot_len), 1e-6)
    vert_ratio = max(left_len, right_len) / max(min(left_len, right_len), 1e-6)
    if horiz_ratio > 2.85 or vert_ratio > 2.85:
        return False

    w_avg = 0.5 * (top_len + bot_len)
    h_avg = 0.5 * (left_len + right_len)
    aspect = w_avg / max(h_avg, 1e-6)
    if aspect < 0.25 or aspect > 3.6:
        return False

    # 4. Uprightness: bottom edge below top edge, tilt within ±55 deg
    m_top = 0.5 * (tl + tr)
    m_bot = 0.5 * (bl + br)
    dy = float(m_bot[1] - m_top[1])
    dx = float(m_top[0] - m_bot[0])
    if dy <= 0.0:
        return False
    tilt_deg = abs(math.degrees(math.atan2(dx, dy)))
    if tilt_deg > 55.0:
        return False

    # 5. Consistency with predicted bounding box
    x1, y1, x2, y2 = map(float, bbox_xyxy[:4])
    bw = max(x2 - x1, 1.0)
    bh = max(y2 - y1, 1.0)
    bbox_area = bw * bh
    if (area / bbox_area) < 0.28:
        return False

    margin_x = 0.25 * bw + 8.0
    margin_y = 0.25 * bh + 8.0
    if (
        float(corners_xy[:, 0].min()) < x1 - margin_x
        or float(corners_xy[:, 0].max()) > x2 + margin_x
        or float(corners_xy[:, 1].min()) < y1 - margin_y
        or float(corners_xy[:, 1].max()) > y2 + margin_y
    ):
        return False

    # 6. Consistency between direct hoop keypoint and geometric hoop position
    if hoop_pred_xy is not None and np.all(np.isfinite(hoop_pred_xy)):
        hoop_conf = float(kpt_conf[4]) if (kpt_conf is not None and len(kpt_conf) >= 5) else 1.0
        if hoop_conf >= min_kpt_conf:
            hoop_geom = compute_hoop_from_corners(corners_xy, offset_ratio=DEFAULT_OFFSET_RATIO)
            dist = float(np.linalg.norm(hoop_pred_xy - hoop_geom))
            if dist > 0.75 * max(w_avg, h_avg):
                return False

    return True


def compute_hoop_from_corners(
    corners_xy: np.ndarray, offset_ratio: float = DEFAULT_OFFSET_RATIO
) -> np.ndarray:
    """Compute hoop target (x, y) from ordered backboard corners [TL, TR, BR, BL].

    Shifts the midpoint of the bottom edge (BL, BR) upward along the backboard
    vertical axis toward the top edge midpoint (TL, TR) by ``offset_ratio``.
    """
    tl, tr, br, bl = corners_xy[:4]
    m_bot = 0.5 * (bl + br)
    m_top = 0.5 * (tl + tr)
    return m_bot + offset_ratio * (m_top - m_bot)


@dataclass
class HoopDetection:
    """Single detected backboard with 4 corners and hoop target coordinates (in pixels)."""

    conf: float
    bbox_xyxy: np.ndarray  # shape (4,)
    corners_xy: np.ndarray  # shape (4, 2): [TL, TR, BR, BL]
    hoop_target_pred_xy: np.ndarray  # shape (2,): direct keypoint 4 from model
    hoop_target_geom_xy: np.ndarray  # shape (2,): derived from 4 corners + offset_ratio
    kpt_conf: np.ndarray | None = None  # shape (5,)
    track_id: int | None = None

    @property
    def hoop_target(self) -> np.ndarray:
        """Recommended hoop target point (x, y) in pixels (geometry-derived from 4 corners)."""
        return self.hoop_target_geom_xy

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "conf": round(float(self.conf), 4),
            "bbox_xyxy": [round(float(v), 2) for v in self.bbox_xyxy],
            "corners_xy": {
                name: [round(float(self.corners_xy[i, 0]), 2), round(float(self.corners_xy[i, 1]), 2)]
                for i, name in enumerate(CORNER_NAMES)
            },
            "hoop_target_pred_xy": [
                round(float(self.hoop_target_pred_xy[0]), 2),
                round(float(self.hoop_target_pred_xy[1]), 2),
            ],
            "hoop_target_geom_xy": [
                round(float(self.hoop_target_geom_xy[0]), 2),
                round(float(self.hoop_target_geom_xy[1]), 2),
            ],
            "kpt_conf": (
                [round(float(v), 4) for v in self.kpt_conf] if self.kpt_conf is not None else None
            ),
        }
        if self.track_id is not None:
            out["track_id"] = int(self.track_id)
        return out


class HoopDetector:
    """High-level wrapper around YOLO26-Pose (PyTorch or native TensorRT .engine) for backboard & hoop detection."""

    def __init__(
        self,
        weights: str | Path | None = None,
        device: str = "auto",
        conf: float = 0.45,
        imgsz: int = 640,
        offset_ratio: float = DEFAULT_OFFSET_RATIO,
        min_kpt_conf: float = 0.40,
        validate_geometry: bool = True,
    ) -> None:
        resolved = resolve_default_weights(weights)
        self.weights_path = _maybe_prefer_engine(
            resolved, explicit_weights=(weights is not None), device=device
        )
        self.conf = conf
        self.imgsz = imgsz
        self.offset_ratio = offset_ratio
        self.min_kpt_conf = min_kpt_conf
        self.validate_geometry = validate_geometry
        self.model: Any = None
        self._trt_runner: Any = None

        if self.weights_path.suffix.lower() == ".engine":
            from ..inference.trt_runtime import TensorRTRunner

            src_pt = resolved if resolved.suffix.lower() == ".pt" else None
            self._trt_runner = TensorRTRunner(
                self.weights_path, pt_path=src_pt, target_hint="hoop"
            )
            self.device = "tensorrt"
        else:
            self.device = select_device(device)
            self.model = YOLO(str(self.weights_path))

    def detect(
        self,
        frame_bgr: np.ndarray,
        conf: float | None = None,
        offset_ratio: float | None = None,
        validate_geometry: bool | None = None,
        precomputed: tuple[np.ndarray, float, tuple[int, int]] | None = None,
    ) -> list[HoopDetection]:
        """Run inference on a single BGR OpenCV frame and return detected backboards/hoops."""
        use_conf = self.conf if conf is None else conf
        use_offset = self.offset_ratio if offset_ratio is None else offset_ratio
        use_validate = self.validate_geometry if validate_geometry is None else validate_geometry

        if self._trt_runner is not None:
            from ..inference.yolo_post import decode_yolo_pose, letterbox_bgr

            if precomputed is not None:
                blob, ratio, pad = precomputed
            else:
                blob, ratio, pad = letterbox_bgr(frame_bgr, new_shape=self._trt_runner.input_hw)
            raw_out = self._trt_runner.infer(blob)
            boxes_xyxy, confs, kpts_xy, kpts_conf = decode_yolo_pose(
                raw_out,
                conf_thres=float(use_conf),
                orig_shape=frame_bgr.shape[:2],
                ratio=ratio,
                pad=pad,
                num_kpts=5,
            )
            return self._parse_arrays(
                boxes_xyxy,
                confs,
                kpts_xy,
                kpts_conf,
                use_offset,
                min_kpt_conf=self.min_kpt_conf,
                validate_geometry=use_validate,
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
            use_offset,
            min_kpt_conf=self.min_kpt_conf,
            validate_geometry=use_validate,
        )

    @classmethod
    def _parse_result(
        cls,
        res: Any,
        offset_ratio: float,
        *,
        min_kpt_conf: float = 0.35,
        validate_geometry: bool = True,
    ) -> list[HoopDetection]:
        if res.boxes is None or res.keypoints is None or len(res.boxes) == 0:
            return []
        boxes_xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        kpts_xy = res.keypoints.xy.cpu().numpy()
        kpts_conf = res.keypoints.conf.cpu().numpy() if res.keypoints.conf is not None else None
        return cls._parse_arrays(
            boxes_xyxy,
            confs,
            kpts_xy,
            kpts_conf,
            offset_ratio,
            min_kpt_conf=min_kpt_conf,
            validate_geometry=validate_geometry,
        )

    @staticmethod
    def _parse_arrays(
        boxes_xyxy: np.ndarray,
        confs: np.ndarray,
        kpts_xy: np.ndarray,
        kpts_conf: np.ndarray | None,
        offset_ratio: float,
        *,
        min_kpt_conf: float = 0.35,
        validate_geometry: bool = True,
    ) -> list[HoopDetection]:
        dets: list[HoopDetection] = []
        for i in range(len(boxes_xyxy)):
            pts = kpts_xy[i]
            if len(pts) < 4:
                continue
            raw_corners = pts[:4]
            kc = kpts_conf[i] if kpts_conf is not None else None
            corners = order_quad_corners(raw_corners) if validate_geometry else raw_corners.astype(np.float64)
            hoop_geom = compute_hoop_from_corners(corners, offset_ratio=offset_ratio)
            hoop_pred = pts[4].astype(np.float64) if len(pts) >= 5 else hoop_geom

            if validate_geometry and not validate_backboard_quad(
                corners,
                boxes_xyxy[i],
                hoop_pred_xy=hoop_pred,
                kpt_conf=kc,
                min_kpt_conf=min_kpt_conf,
            ):
                continue

            dets.append(
                HoopDetection(
                    conf=float(confs[i]),
                    bbox_xyxy=boxes_xyxy[i].astype(np.float64),
                    corners_xy=corners,
                    hoop_target_pred_xy=hoop_pred,
                    hoop_target_geom_xy=hoop_geom,
                    kpt_conf=kc.astype(np.float64) if kc is not None else None,
                )
            )
        return dets


def draw_detections(
    frame_bgr: np.ndarray,
    detections: list[HoopDetection],
    show_direct_kpt: bool = True,
    backboard_alpha: float = 0.22,
    copy: bool = True,
) -> np.ndarray:
    """Draw translucent light-blue backboard quad, labeled corners, and hoop target crosshair."""
    out = frame_bgr.copy() if copy else frame_bgr
    corner_colors = ((0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255))
    short_names = ("TL", "TR", "BR", "BL")
    h, w = out.shape[:2]

    for det in detections:
        x1, y1, x2, y2 = det.bbox_xyxy.astype(int)
        quad = det.corners_xy.astype(np.int32)

        # Fast ROI translucent light-blue backboard fill
        if backboard_alpha > 0.0:
            rx1 = max(0, int(quad[:, 0].min()) - 2)
            ry1 = max(0, int(quad[:, 1].min()) - 2)
            rx2 = min(w, int(quad[:, 0].max()) + 3)
            ry2 = min(h, int(quad[:, 1].max()) + 3)
            if rx2 > rx1 and ry2 > ry1:
                roi = out[ry1:ry2, rx1:rx2]
                overlay = roi.copy()
                shifted = quad - np.array([rx1, ry1], dtype=np.int32)
                cv2.fillPoly(overlay, [shifted], (255, 210, 120), cv2.LINE_AA)
                cv2.addWeighted(overlay, backboard_alpha, roi, 1.0 - backboard_alpha, 0.0, dst=roi)

        cv2.rectangle(out, (x1, y1), (x2, y2), (180, 180, 180), 1)
        label = (
            f"backboard #{det.track_id} {det.conf:.2f}"
            if det.track_id is not None
            else f"backboard {det.conf:.2f}"
        )
        cv2.putText(
            out,
            label,
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        # Backboard quadrilateral outline
        cv2.polylines(out, [quad], isClosed=True, color=(255, 220, 100), thickness=2, lineType=cv2.LINE_AA)

        for pt, col, name in zip(det.corners_xy, corner_colors, short_names):
            px, py = int(round(pt[0])), int(round(pt[1]))
            cv2.circle(out, (px, py), 4, col, -1)
            cv2.putText(
                out, name, (px + 4, py - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA
            )

        # Bottom-center -> geometric hoop target vector
        m_bot = 0.5 * (det.corners_xy[2] + det.corners_xy[3])
        gx, gy = int(round(det.hoop_target_geom_xy[0])), int(round(det.hoop_target_geom_xy[1]))
        cv2.line(
            out,
            (int(round(m_bot[0])), int(round(m_bot[1]))),
            (gx, gy),
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

        # Direct model keypoint 4 (magenta ring)
        if show_direct_kpt:
            hx, hy = int(round(det.hoop_target_pred_xy[0])), int(round(det.hoop_target_pred_xy[1]))
            cv2.circle(out, (hx, hy), 7, (255, 0, 255), 2)

        # Geometric hoop target (cyan crosshair + coordinate label)
        cv2.drawMarker(
            out, (gx, gy), (255, 255, 0), markerType=cv2.MARKER_CROSS, markerSize=16, thickness=2
        )
        cv2.putText(
            out,
            f"hoop ({gx},{gy})",
            (gx + 10, gy - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 0),
            2,
            cv2.LINE_AA,
        )

    return out


# Primary RimSight aliases
RimDetection = HoopDetection
RimSightDetector = HoopDetector


# ---------------------------------------------------------------------------
# Temporal backboard tracker (confirmation hysteresis, spike gating, One-Euro)
# ---------------------------------------------------------------------------


def _smoothing_factor(dt: float, cutoff: float) -> float:
    r = 2.0 * math.pi * cutoff * max(dt, 1e-4)
    return r / (r + 1.0)


class OneEuroFilter:
    """Scale-aware One-Euro adaptive low-pass filter for N-D NumPy coordinates."""

    def __init__(
        self,
        min_cutoff: float = 2.5,
        beta: float = 18.0,
        d_cutoff: float = 4.0,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: np.ndarray | None = None
        self._dx_prev: np.ndarray | None = None
        self._t_prev: float | None = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = None
        self._t_prev = None

    def update(self, x: np.ndarray, timestamp: float, scale: float = 1.0) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = x_arr.copy()
            self._dx_prev = np.zeros_like(x_arr)
            self._t_prev = timestamp
            return x_arr.copy()

        dt = max(timestamp - self._t_prev, 1e-3)
        self._t_prev = timestamp

        dx = (x_arr - self._x_prev) / dt
        a_d = _smoothing_factor(dt, self.d_cutoff)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev  # type: ignore[operator]

        norm_scale = max(float(scale), 1.0)
        speed = np.abs(dx_hat) / norm_scale
        cutoff = self.min_cutoff + self.beta * speed
        r = 2.0 * math.pi * cutoff * dt
        a = r / (r + 1.0)

        x_hat = a * x_arr + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat.copy()


def _bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    union = area_a + area_b - inter
    return inter / max(union, 1e-6)


def _quad_diag(corners: np.ndarray) -> float:
    d1 = float(np.linalg.norm(corners[2] - corners[0]))
    d2 = float(np.linalg.norm(corners[3] - corners[1]))
    return max(0.5 * (d1 + d2), 1.0)


@dataclass
class _HoopTrackState:
    track_id: int
    corner_filter: OneEuroFilter
    bbox_filter: OneEuroFilter
    hoop_pred_filter: OneEuroFilter
    corners_xy: np.ndarray
    bbox_xyxy: np.ndarray
    hoop_pred_xy: np.ndarray
    conf: float
    kpt_conf: np.ndarray | None = None
    hits: int = 1
    missed: int = 0
    confirmed: bool = False


class HoopTracker:
    """Multi-frame backboard tracker that removes single-frame FPs and stabilizes corners."""

    def __init__(
        self,
        *,
        min_hits: int = 2,
        max_missed: int = 2,
        iou_threshold: float = 0.25,
        min_cutoff: float = 2.5,
        beta: float = 18.0,
        d_cutoff: float = 4.0,
        single_corner_jump_ratio: float = 0.16,
        fast_motion_snap_ratio: float = 0.04,
    ) -> None:
        self.min_hits = max(1, int(min_hits))
        self.max_missed = max(0, int(max_missed))
        self.iou_threshold = float(iou_threshold)
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.single_corner_jump_ratio = float(single_corner_jump_ratio)
        self.fast_motion_snap_ratio = float(fast_motion_snap_ratio)
        self._tracks: list[_HoopTrackState] = []
        self._next_id = 1

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    def _suppress_corner_spikes(
        self, prev_corners: np.ndarray, meas_corners: np.ndarray
    ) -> np.ndarray:
        """Reject isolated 1-corner jump glitches while preserving rigid camera motion."""
        diag = _quad_diag(prev_corners)
        deltas = meas_corners - prev_corners  # (4, 2)
        median_shift = np.median(deltas, axis=0)  # (2,)
        residuals = deltas - median_shift
        res_norms = np.linalg.norm(residuals, axis=1)
        max_dev = self.single_corner_jump_ratio * diag

        cleaned = meas_corners.copy()
        for i in range(4):
            if res_norms[i] > max_dev:
                direction = residuals[i] / max(float(res_norms[i]), 1e-6)
                cleaned[i] = prev_corners[i] + median_shift + direction * (0.35 * max_dev)
        return cleaned

    def update(
        self,
        detections: list[HoopDetection],
        *,
        offset_ratio: float = DEFAULT_OFFSET_RATIO,
        timestamp: float | None = None,
    ) -> list[HoopDetection]:
        """Associate new detections with active tracks and return confirmed smoothed detections."""
        now = time.perf_counter() if timestamp is None else float(timestamp)

        matched_track_idx: set[int] = set()
        matched_det_idx: set[int] = set()
        pairs: list[tuple[float, int, int]] = []

        for ti, trk in enumerate(self._tracks):
            t_center = trk.corners_xy.mean(axis=0)
            t_diag = _quad_diag(trk.corners_xy)
            for di, det in enumerate(detections):
                iou = _bbox_iou(trk.bbox_xyxy, det.bbox_xyxy)
                d_center = det.corners_xy.mean(axis=0)
                d_diag = _quad_diag(det.corners_xy)
                norm_dist = float(np.linalg.norm(t_center - d_center)) / max(
                    0.5 * (t_diag + d_diag), 1.0
                )
                if iou >= self.iou_threshold or norm_dist <= 0.55:
                    score = iou + max(0.0, 1.0 - norm_dist)
                    pairs.append((score, ti, di))

        pairs.sort(key=lambda item: item[0], reverse=True)
        for _, ti, di in pairs:
            if ti in matched_track_idx or di in matched_det_idx:
                continue
            matched_track_idx.add(ti)
            matched_det_idx.add(di)

            trk = self._tracks[ti]
            det = detections[di]
            diag = _quad_diag(trk.corners_xy)
            meas_corners = (
                self._suppress_corner_spikes(trk.corners_xy, det.corners_xy)
                if trk.confirmed
                else det.corners_xy
            )

            # Fast rigid camera motion: if the entire quad shifted coherently beyond
            # fast_motion_snap_ratio * diag, reset filter lag so corners stay locked without trailing.
            rigid_shift = float(np.linalg.norm(np.median(meas_corners - trk.corners_xy, axis=0)))
            if trk.confirmed and rigid_shift > self.fast_motion_snap_ratio * diag:
                trk.corner_filter.reset()
                trk.bbox_filter.reset()
                trk.hoop_pred_filter.reset()

            trk.corners_xy = trk.corner_filter.update(meas_corners, now, scale=diag)
            trk.bbox_xyxy = trk.bbox_filter.update(det.bbox_xyxy, now, scale=diag)
            trk.hoop_pred_xy = trk.hoop_pred_filter.update(
                det.hoop_target_pred_xy, now, scale=diag
            )
            trk.conf = 0.65 * trk.conf + 0.35 * float(det.conf)
            trk.kpt_conf = det.kpt_conf
            trk.hits += 1
            trk.missed = 0
            if trk.hits >= self.min_hits:
                trk.confirmed = True

        surviving: list[_HoopTrackState] = []
        for ti, trk in enumerate(self._tracks):
            if ti in matched_track_idx:
                surviving.append(trk)
                continue
            trk.missed += 1
            if trk.confirmed and trk.missed <= self.max_missed:
                trk.conf *= 0.92
                surviving.append(trk)
        self._tracks = surviving

        for di, det in enumerate(detections):
            if di in matched_det_idx:
                continue
            cf = OneEuroFilter(self.min_cutoff, self.beta, self.d_cutoff)
            bf = OneEuroFilter(self.min_cutoff, self.beta, self.d_cutoff)
            hf = OneEuroFilter(self.min_cutoff, self.beta, self.d_cutoff)
            diag = _quad_diag(det.corners_xy)
            c0 = cf.update(det.corners_xy, now, scale=diag)
            b0 = bf.update(det.bbox_xyxy, now, scale=diag)
            h0 = hf.update(det.hoop_target_pred_xy, now, scale=diag)
            trk = _HoopTrackState(
                track_id=self._next_id,
                corner_filter=cf,
                bbox_filter=bf,
                hoop_pred_filter=hf,
                corners_xy=c0,
                bbox_xyxy=b0,
                hoop_pred_xy=h0,
                conf=float(det.conf),
                kpt_conf=det.kpt_conf,
                hits=1,
                missed=0,
                confirmed=(self.min_hits <= 1),
            )
            self._next_id += 1
            self._tracks.append(trk)

        outputs: list[HoopDetection] = []
        for trk in sorted(self._tracks, key=lambda t: t.conf, reverse=True):
            if not trk.confirmed:
                continue
            hoop_geom = compute_hoop_from_corners(trk.corners_xy, offset_ratio=offset_ratio)
            outputs.append(
                HoopDetection(
                    conf=trk.conf,
                    bbox_xyxy=trk.bbox_xyxy.copy(),
                    corners_xy=trk.corners_xy.copy(),
                    hoop_target_pred_xy=trk.hoop_pred_xy.copy(),
                    hoop_target_geom_xy=hoop_geom,
                    kpt_conf=trk.kpt_conf.copy() if trk.kpt_conf is not None else None,
                    track_id=trk.track_id,
                )
            )
        return outputs
