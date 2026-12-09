"""Core cross-platform YOLO26-Pose detector for basketball backboard & hoop target."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics import YOLO

CORNER_NAMES = ("top_left", "top_right", "bottom_right", "bottom_left")
DEFAULT_OFFSET_RATIO = 0.20
DEFAULT_WEIGHT_NAME = "rimsight-yolo26s-pose.pt"


def select_device(requested: str = "auto") -> str:
    """Automatically pick the best inference/training device: CUDA -> Apple MPS -> CPU."""
    if requested and requested.lower() != "auto":
        return requested
    if torch.cuda.is_available():
        return "0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def describe_device(device: str) -> str:
    """Human-readable device description for logging / HUD display."""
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


def resolve_default_weights(weights: str | Path | None = None) -> Path:
    """Locate the fine-tuned model weights across explicit path, installed package, or repo root."""
    if weights is not None:
        p = Path(weights).expanduser()
        if p.exists():
            return p
        raise FileNotFoundError(f"Model weights not found: {p}")

    pkg_dir = Path(__file__).resolve().parent
    candidates = [
        pkg_dir / "assets" / DEFAULT_WEIGHT_NAME,
        pkg_dir.parent.parent / "weights" / DEFAULT_WEIGHT_NAME,
        Path.cwd() / "weights" / DEFAULT_WEIGHT_NAME,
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
    """High-level wrapper around YOLO26-Pose for real-time backboard & hoop target detection."""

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
        self.weights_path = resolve_default_weights(weights)
        self.device = select_device(device)
        self.conf = conf
        self.imgsz = imgsz
        self.offset_ratio = offset_ratio
        self.min_kpt_conf = min_kpt_conf
        self.validate_geometry = validate_geometry
        self.model = YOLO(str(self.weights_path))

    def detect(
        self,
        frame_bgr: np.ndarray,
        conf: float | None = None,
        offset_ratio: float | None = None,
        validate_geometry: bool | None = None,
    ) -> list[HoopDetection]:
        """Run inference on a single BGR OpenCV frame and return detected backboards/hoops."""
        use_conf = self.conf if conf is None else conf
        use_offset = self.offset_ratio if offset_ratio is None else offset_ratio
        use_validate = self.validate_geometry if validate_geometry is None else validate_geometry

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

    @staticmethod
    def _parse_result(
        res: Any,
        offset_ratio: float,
        *,
        min_kpt_conf: float = 0.35,
        validate_geometry: bool = True,
    ) -> list[HoopDetection]:
        dets: list[HoopDetection] = []
        if res.boxes is None or res.keypoints is None or len(res.boxes) == 0:
            return dets

        boxes_xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        kpts_xy = res.keypoints.xy.cpu().numpy()
        kpts_conf = res.keypoints.conf.cpu().numpy() if res.keypoints.conf is not None else None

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
