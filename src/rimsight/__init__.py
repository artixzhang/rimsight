"""RimSight: YOLO26 basketball backboard corners, hoop target & basketball detector."""

from .ball import (
    DEFAULT_BALL_WEIGHT_NAME,
    BallDetection,
    BallDetector,
    BallKalmanConfig,
    BallKalmanTracker,
    draw_ball_detections,
    estimate_ball_circle,
    resolve_default_ball_weights,
)
from .camera import (
    CameraInfo,
    classify_camera,
    list_cameras,
    open_video_capture,
    rank_cameras,
    resolve_camera_source,
)
from .detector import (
    CORNER_NAMES,
    DEFAULT_OFFSET_RATIO,
    HoopDetection,
    HoopDetector,
    RimDetection,
    RimSightDetector,
    compute_hoop_from_corners,
    draw_detections,
    order_quad_corners,
    resolve_default_weights,
    select_device,
    validate_backboard_quad,
)
from .tracker import HoopTracker, OneEuroFilter

__all__ = [
    "CORNER_NAMES",
    "DEFAULT_BALL_WEIGHT_NAME",
    "DEFAULT_OFFSET_RATIO",
    "BallDetection",
    "BallDetector",
    "BallKalmanConfig",
    "BallKalmanTracker",
    "CameraInfo",
    "RimDetection",
    "RimSightDetector",
    "HoopDetection",
    "HoopDetector",
    "HoopTracker",
    "OneEuroFilter",
    "classify_camera",
    "compute_hoop_from_corners",
    "draw_ball_detections",
    "draw_detections",
    "estimate_ball_circle",
    "list_cameras",
    "open_video_capture",
    "order_quad_corners",
    "rank_cameras",
    "resolve_camera_source",
    "resolve_default_ball_weights",
    "resolve_default_weights",
    "select_device",
    "validate_backboard_quad",
]
__version__ = "0.3.0"
