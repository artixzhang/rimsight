"""Core cross-platform YOLO26-Pose detector for basketball backboard & hoop target."""

from __future__ import annotations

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
        pkg_dir.parent.parent / "runs" / "pose" / "rimsight_yolo26s_pose" / "weights" / "last.pt",
        pkg_dir.parent.parent / "runs" / "pose" / "yolo26s_hoop_pose" / "weights" / "last.pt",
    ]
    for cand in candidates:
        if cand.exists():
            return cand

    searched = "\n  - ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Could not locate default weights '{DEFAULT_WEIGHT_NAME}'. Searched:\n  - {searched}\n"
        "Pass --weights /path/to/model.pt explicitly."
    )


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

    @property
    def hoop_target(self) -> np.ndarray:
        """Recommended hoop target point (x, y) in pixels (geometry-derived from 4 corners)."""
        return self.hoop_target_geom_xy

    def to_dict(self) -> dict[str, Any]:
        return {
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


class HoopDetector:
    """High-level wrapper around YOLO26-Pose for real-time backboard & hoop target detection."""

    def __init__(
        self,
        weights: str | Path | None = None,
        device: str = "auto",
        conf: float = 0.50,
        imgsz: int = 640,
        offset_ratio: float = DEFAULT_OFFSET_RATIO,
    ) -> None:
        self.weights_path = resolve_default_weights(weights)
        self.device = select_device(device)
        self.conf = conf
        self.imgsz = imgsz
        self.offset_ratio = offset_ratio
        self.model = YOLO(str(self.weights_path))

    def detect(
        self,
        frame_bgr: np.ndarray,
        conf: float | None = None,
        offset_ratio: float | None = None,
    ) -> list[HoopDetection]:
        """Run inference on a single BGR OpenCV frame and return detected backboards/hoops."""
        use_conf = self.conf if conf is None else conf
        use_offset = self.offset_ratio if offset_ratio is None else offset_ratio

        results = self.model.predict(
            source=frame_bgr,
            conf=use_conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        return self._parse_result(results[0], use_offset)

    @staticmethod
    def _parse_result(res: Any, offset_ratio: float) -> list[HoopDetection]:
        dets: list[HoopDetection] = []
        if res.boxes is None or res.keypoints is None or len(res.boxes) == 0:
            return dets

        boxes_xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        kpts_xy = res.keypoints.xy.cpu().numpy()
        kpts_conf = res.keypoints.conf.cpu().numpy() if res.keypoints.conf is not None else None

        for i in range(len(boxes_xyxy)):
            pts = kpts_xy[i]
            corners = pts[:4]
            hoop_geom = compute_hoop_from_corners(corners, offset_ratio=offset_ratio)
            hoop_pred = pts[4] if len(pts) >= 5 else hoop_geom
            dets.append(
                HoopDetection(
                    conf=float(confs[i]),
                    bbox_xyxy=boxes_xyxy[i],
                    corners_xy=corners,
                    hoop_target_pred_xy=hoop_pred,
                    hoop_target_geom_xy=hoop_geom,
                    kpt_conf=kpts_conf[i] if kpts_conf is not None else None,
                )
            )
        return dets


def draw_detections(
    frame_bgr: np.ndarray,
    detections: list[HoopDetection],
    show_direct_kpt: bool = True,
) -> np.ndarray:
    """Draw backboard quad, labeled corners, and hoop target crosshair onto a copy of the frame."""
    out = frame_bgr.copy()
    corner_colors = ((0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255))
    short_names = ("TL", "TR", "BR", "BL")

    for det in detections:
        x1, y1, x2, y2 = det.bbox_xyxy.astype(int)
        cv2.rectangle(out, (x1, y1), (x2, y2), (180, 180, 180), 1)
        cv2.putText(
            out,
            f"backboard {det.conf:.2f}",
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        # Backboard quadrilateral
        quad = det.corners_xy.astype(np.int32)
        cv2.polylines(out, [quad], isClosed=True, color=(0, 255, 0), thickness=2)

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
