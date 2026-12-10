"""Decoupled native TensorRT deployment inference sub-module (zero PyTorch CUDA dependency)."""

from .trt_runtime import (
    NATIVE_SRC_PATH,
    TensorRTRunner,
    build_trt_library,
    compile_onnx_to_engine,
    discover_trt_toolchain,
    is_native_trt_available,
)
from .yolo_post import decode_yolo_detect, decode_yolo_pose, letterbox_bgr, nms_xyxy

__all__ = [
    "NATIVE_SRC_PATH",
    "TensorRTRunner",
    "build_trt_library",
    "compile_onnx_to_engine",
    "decode_yolo_detect",
    "decode_yolo_pose",
    "discover_trt_toolchain",
    "is_native_trt_available",
    "letterbox_bgr",
    "nms_xyxy",
]
