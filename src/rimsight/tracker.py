"""Temporal backboard tracker with confirmation hysteresis, jump gating, and One-Euro smoothing."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from .detector import DEFAULT_OFFSET_RATIO, HoopDetection, compute_hoop_from_corners


def _smoothing_factor(dt: float, cutoff: float) -> float:
    r = 2.0 * math.pi * cutoff * max(dt, 1e-4)
    return r / (r + 1.0)


class OneEuroFilter:
    """Scale-aware One-Euro adaptive low-pass filter for N-D NumPy coordinates."""

    def __init__(
        self,
        min_cutoff: float = 0.9,
        beta: float = 3.5,
        d_cutoff: float = 1.0,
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
class _TrackState:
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
        min_hits: int = 3,
        max_missed: int = 4,
        iou_threshold: float = 0.25,
        min_cutoff: float = 0.9,
        beta: float = 3.5,
        d_cutoff: float = 1.0,
        single_corner_jump_ratio: float = 0.16,
    ) -> None:
        self.min_hits = max(1, int(min_hits))
        self.max_missed = max(0, int(max_missed))
        self.iou_threshold = float(iou_threshold)
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.single_corner_jump_ratio = float(single_corner_jump_ratio)
        self._tracks: list[_TrackState] = []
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
                # Clamp residual deviation smoothly to max_dev along the residual vector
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

        # Age unmatched tracks
        surviving: list[_TrackState] = []
        for ti, trk in enumerate(self._tracks):
            if ti in matched_track_idx:
                surviving.append(trk)
                continue
            trk.missed += 1
            if trk.confirmed and trk.missed <= self.max_missed:
                trk.conf *= 0.92
                surviving.append(trk)
        self._tracks = surviving

        # Spawn new tracks for unmatched detections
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
            trk = _TrackState(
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

        # Emit confirmed tracks sorted by confidence descending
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
