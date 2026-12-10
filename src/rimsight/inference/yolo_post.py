"""Pure-NumPy Ultralytics-compatible YOLO26/YOLO11 preprocessing and Detect/Pose postprocessing.

Allows TensorRT (or ONNX) engines to run with zero PyTorch dependency while maintaining
sub-pixel parity with Ultralytics `.pt` predictions.
"""

from __future__ import annotations

import cv2
import numpy as np


def letterbox_bgr(
    frame_bgr: np.ndarray,
    new_shape: tuple[int, int] = (640, 640),
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Preprocess BGR uint8 image to contiguous NCHW float32 [0, 1] tensor with exact Ultralytics letterbox.

    Returns:
        (blob_nchw, scale_ratio, (pad_left, pad_top))
    """
    h, w = frame_bgr.shape[:2]
    nh, nw = int(new_shape[0]), int(new_shape[1])

    r = min(nh / float(h), nw / float(w))
    unpad_w = int(round(w * r))
    unpad_h = int(round(h * r))
    dw = (nw - unpad_w) * 0.5
    dh = (nh - unpad_h) * 0.5

    if (w, h) != (unpad_w, unpad_h):
        resized = cv2.resize(frame_bgr, (unpad_w, unpad_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = frame_bgr

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)

    # Single fused C++/NEON pass: BGR->RGB, HWC->CHW, uint8->float32, /255.0 (3-4x faster on Jetson ARM)
    blob = cv2.dnn.blobFromImage(
        padded, scalefactor=1.0 / 255.0, swapRB=True, crop=False
    )
    if not blob.flags["C_CONTIGUOUS"]:
        blob = np.ascontiguousarray(blob, dtype=np.float32)
    return blob, r, (left, top)


def nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thres: float = 0.7) -> list[int]:
    """Fast pure-NumPy greedy NMS on (N, 4) xyxy boxes."""
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = np.argsort(scores)[::-1]

    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(areas[i] + areas[rest] - inter, 1e-6)
        order = rest[iou <= iou_thres]
    return keep


def _unscale_boxes(
    boxes_xyxy: np.ndarray,
    orig_shape: tuple[int, int],
    ratio: float,
    pad: tuple[int, int],
) -> np.ndarray:
    if len(boxes_xyxy) == 0:
        return boxes_xyxy
    out = boxes_xyxy.copy()
    pad_x, pad_y = float(pad[0]), float(pad[1])
    inv_r = 1.0 / max(float(ratio), 1e-9)
    out[:, [0, 2]] = (out[:, [0, 2]] - pad_x) * inv_r
    out[:, [1, 3]] = (out[:, [1, 3]] - pad_y) * inv_r
    oh, ow = orig_shape[:2]
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0.0, float(ow))
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0.0, float(oh))
    return out


def _unscale_kpts(
    kpts_xy: np.ndarray,
    orig_shape: tuple[int, int],
    ratio: float,
    pad: tuple[int, int],
) -> np.ndarray:
    if len(kpts_xy) == 0:
        return kpts_xy
    out = kpts_xy.copy()
    pad_x, pad_y = float(pad[0]), float(pad[1])
    inv_r = 1.0 / max(float(ratio), 1e-9)
    out[..., 0] = (out[..., 0] - pad_x) * inv_r
    out[..., 1] = (out[..., 1] - pad_y) * inv_r
    oh, ow = orig_shape[:2]
    out[..., 0] = np.clip(out[..., 0], 0.0, float(ow))
    out[..., 1] = np.clip(out[..., 1], 0.0, float(oh))
    return out


def decode_yolo_detect(
    raw_output: np.ndarray,
    *,
    conf_thres: float,
    orig_shape: tuple[int, int],
    ratio: float,
    pad: tuple[int, int],
    iou_thres: float = 0.7,
    max_det: int = 300,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode single-class YOLO detect output into (boxes_xyxy (M,4), confs (M,)) in original pixels.

    Supports both standard `(1, 4+nc, N)` (cx, cy, w, h, cls_scores...) with NMS
    and end-to-end NMS-free `(1, N, 6)` (x1, y1, x2, y2, conf, cls).
    """
    out = np.asarray(raw_output, dtype=np.float32)
    if out.ndim == 3:
        out = out[0]

    # End-to-end NMS-free layout: (N, 6) where columns are [x1, y1, x2, y2, conf, cls]
    if out.ndim == 2 and out.shape[1] == 6 and out.shape[0] > 6:
        confs = out[:, 4]
        mask = confs >= conf_thres
        if not np.any(mask):
            return np.zeros((0, 4), dtype=np.float64), np.zeros((0,), dtype=np.float64)
        boxes = _unscale_boxes(out[mask, :4].astype(np.float64), orig_shape, ratio, pad)
        scores = confs[mask].astype(np.float64)
        order = np.argsort(scores)[::-1][:max_det]
        return boxes[order], scores[order]

    # Standard layout: (4 + nc, N) — filter contiguous score rows BEFORE transposing (fast on ARM)
    if out.ndim == 2 and out.shape[0] < out.shape[1]:
        cls_rows = out[4:, :]
        scores = cls_rows.max(axis=0) if cls_rows.shape[0] > 1 else cls_rows[0]
        idx = np.flatnonzero(scores >= conf_thres)
        if idx.size == 0:
            return np.zeros((0, 4), dtype=np.float64), np.zeros((0,), dtype=np.float64)
        p = out[:, idx].T
        s = scores[idx]
    else:
        cls_scores = out[:, 4:]
        scores = cls_scores.max(axis=1) if cls_scores.shape[1] > 1 else cls_scores[:, 0]
        mask = scores >= conf_thres
        if not np.any(mask):
            return np.zeros((0, 4), dtype=np.float64), np.zeros((0,), dtype=np.float64)
        p = out[mask]
        s = scores[mask]

    cx, cy, bw, bh = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    boxes_xyxy = np.stack([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], axis=1)

    keep = nms_xyxy(boxes_xyxy, s, iou_thres=iou_thres)[:max_det]
    boxes = _unscale_boxes(boxes_xyxy[keep].astype(np.float64), orig_shape, ratio, pad)
    return boxes, s[keep].astype(np.float64)


def decode_yolo_pose(
    raw_output: np.ndarray,
    *,
    conf_thres: float,
    orig_shape: tuple[int, int],
    ratio: float,
    pad: tuple[int, int],
    num_kpts: int = 5,
    iou_thres: float = 0.7,
    max_det: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decode single-class YOLO pose output into (boxes_xyxy, confs, kpts_xy, kpts_conf).

    Supports both standard `(1, 5 + 3*K, N)` with NMS and end-to-end `(1, N, 6 + 3*K)`.
    """
    out = np.asarray(raw_output, dtype=np.float32)
    if out.ndim == 3:
        out = out[0]

    kpt_dim = num_kpts * 3
    # End-to-end NMS-free layout: (N, 6 + 3*K) -> [x1, y1, x2, y2, conf, cls, x0, y0, v0, ...]
    if out.ndim == 2 and out.shape[1] == 6 + kpt_dim and out.shape[0] > out.shape[1]:
        confs = out[:, 4]
        mask = confs >= conf_thres
        if not np.any(mask):
            return (
                np.zeros((0, 4), dtype=np.float64),
                np.zeros((0,), dtype=np.float64),
                np.zeros((0, num_kpts, 2), dtype=np.float64),
                np.zeros((0, num_kpts), dtype=np.float64),
            )
        p = out[mask]
        scores = p[:, 4].astype(np.float64)
        order = np.argsort(scores)[::-1][:max_det]
        p = p[order]
        scores = scores[order]
        boxes = _unscale_boxes(p[:, :4].astype(np.float64), orig_shape, ratio, pad)
        kpts_raw = p[:, 6 : 6 + kpt_dim].reshape(-1, num_kpts, 3)
        kpts_xy = _unscale_kpts(kpts_raw[..., :2].astype(np.float64), orig_shape, ratio, pad)
        kpts_conf = kpts_raw[..., 2].astype(np.float64)
        return boxes, scores, kpts_xy, kpts_conf

    # Standard layout: (4 + 1 + 3*K, N) — filter contiguous score row BEFORE transposing
    if out.ndim == 2 and out.shape[0] < out.shape[1]:
        scores = out[4, :]
        idx = np.flatnonzero(scores >= conf_thres)
        if idx.size == 0:
            return (
                np.zeros((0, 4), dtype=np.float64),
                np.zeros((0,), dtype=np.float64),
                np.zeros((0, num_kpts, 2), dtype=np.float64),
                np.zeros((0, num_kpts), dtype=np.float64),
            )
        p = out[:, idx].T
        s = scores[idx]
    else:
        scores = out[:, 4]
        mask = scores >= conf_thres
        if not np.any(mask):
            return (
                np.zeros((0, 4), dtype=np.float64),
                np.zeros((0,), dtype=np.float64),
                np.zeros((0, num_kpts, 2), dtype=np.float64),
                np.zeros((0, num_kpts), dtype=np.float64),
            )
        p = out[mask]
        s = scores[mask]

    cx, cy, bw, bh = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    boxes_xyxy = np.stack([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], axis=1)

    keep = nms_xyxy(boxes_xyxy, s, iou_thres=iou_thres)[:max_det]
    p_keep = p[keep]
    s_keep = s[keep].astype(np.float64)
    boxes = _unscale_boxes(boxes_xyxy[keep].astype(np.float64), orig_shape, ratio, pad)
    kpts_raw = p_keep[:, 5 : 5 + kpt_dim].reshape(-1, num_kpts, 3)
    kpts_xy = _unscale_kpts(kpts_raw[..., :2].astype(np.float64), orig_shape, ratio, pad)
    kpts_conf = kpts_raw[..., 2].astype(np.float64)
    return boxes, s_keep, kpts_xy, kpts_conf
