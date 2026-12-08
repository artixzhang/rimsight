"""RimSight: YOLO26-Pose basketball backboard corners & hoop target detector."""

from .detector import (
    CORNER_NAMES,
    DEFAULT_OFFSET_RATIO,
    HoopDetection,
    HoopDetector,
    RimDetection,
    RimSightDetector,
    compute_hoop_from_corners,
    draw_detections,
    resolve_default_weights,
    select_device,
)

__all__ = [
    "CORNER_NAMES",
    "DEFAULT_OFFSET_RATIO",
    "RimDetection",
    "RimSightDetector",
    "HoopDetection",
    "HoopDetector",
    "compute_hoop_from_corners",
    "draw_detections",
    "resolve_default_weights",
    "select_device",
]
__version__ = "0.1.0"
