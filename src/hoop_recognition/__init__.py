"""Hoop Recognition: YOLO26-Pose backboard corners & hoop target detector."""

from .detector import (
    CORNER_NAMES,
    DEFAULT_OFFSET_RATIO,
    HoopDetection,
    HoopDetector,
    compute_hoop_from_corners,
    draw_detections,
    resolve_default_weights,
    select_device,
)

__all__ = [
    "CORNER_NAMES",
    "DEFAULT_OFFSET_RATIO",
    "HoopDetection",
    "HoopDetector",
    "compute_hoop_from_corners",
    "draw_detections",
    "resolve_default_weights",
    "select_device",
]
__version__ = "0.1.0"
