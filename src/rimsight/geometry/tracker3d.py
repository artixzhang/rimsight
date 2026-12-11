"""3D temporal trackers for 6-DoF rigid bodies (One-Euro + SLERP) and 3-DoF basketballs (Kalman)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from ..perception.hoop import OneEuroFilter
from .depth import _quat_slerp_wxyz
from .pnp import Marker3D, RigidBody3D


class RigidBody3DTracker:
    """Smooths 6-DoF rigid body 3D position (One-Euro) and orientation (adaptive SLERP) with jump gating."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        min_cutoff: float = 3.0,
        beta: float = 12.0,
        d_cutoff: float = 4.0,
        rot_alpha: float = 0.40,
        max_jump_m: float = 0.85,
    ) -> None:
        self.enabled = bool(enabled)
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.rot_alpha = float(rot_alpha)
        self.max_jump_m = float(max_jump_m)
        self._filters: dict[int, tuple[OneEuroFilter, np.ndarray, np.ndarray]] = {}

    def reset(self) -> None:
        self._filters.clear()

    def update(self, bodies: list[RigidBody3D], timestamp: float | None = None) -> list[RigidBody3D]:
        if not self.enabled or not bodies:
            return bodies

        now = time.perf_counter() if timestamp is None else float(timestamp)
        active_ids: set[int] = set()
        out: list[RigidBody3D] = []

        for rb in bodies:
            if not rb.valid:
                continue
            active_ids.add(rb.id)
            if rb.id not in self._filters:
                f = OneEuroFilter(self.min_cutoff, self.beta, d_cutoff=self.d_cutoff)
                p = f.update(rb.position_m, now, scale=1.0)
                q = rb.orientation_wxyz.copy()
                self._filters[rb.id] = (f, p, q)
                rb.position_m = p
                rb.orientation_wxyz = q
                out.append(rb)
                continue

            f, prev_p, prev_q = self._filters[rb.id]
            jump = float(np.linalg.norm(rb.position_m - prev_p))
            if jump > self.max_jump_m:
                # Re-initialize cleanly on legitimate camera switch / teleport rather than freezing
                f.reset()
                p = f.update(rb.position_m, now, scale=1.0)
                q = rb.orientation_wxyz.copy()
            else:
                p = f.update(rb.position_m, now, scale=1.0)
                # Adaptive SLERP: smooth small stationary jitter (<1.5 deg), track fast pan without lag
                dot = min(1.0, abs(float(np.dot(prev_q, rb.orientation_wxyz))))
                ang_deg = math.degrees(2.0 * math.acos(dot))
                eff_alpha = float(np.clip(self.rot_alpha + 0.14 * max(0.0, ang_deg - 1.0), self.rot_alpha, 0.92))
                q = _quat_slerp_wxyz(prev_q, rb.orientation_wxyz, eff_alpha)

            self._filters[rb.id] = (f, p, q)
            rb.position_m = p
            rb.orientation_wxyz = q
            out.append(rb)

        for stale_id in [k for k in self._filters if k not in active_ids]:
            del self._filters[stale_id]
        return out


@dataclass
class Ball3DKalmanConfig:
    """Configurable high-dynamic 3D Kalman filter for basketball marker in robot Z-up meters."""

    enabled: bool = True
    process_noise_accel: float = 625.0  # (25 m/s^2)^2 acceleration variance (fast throws/bounces)
    measurement_noise_m2: float = 0.0016  # (4 cm)^2 position noise variance
    gravity_z_m_s2: float = 0.0  # optional -9.81 m/s^2 along robot +Z up for ballistic flight
    adaptive_accel_boost: bool = True
    max_missed: int = 3
    gate_distance_m: float = 1.5


class _Ball3DState:
    _H = np.hstack([np.eye(3, dtype=np.float64), np.zeros((3, 3), dtype=np.float64)])

    def __init__(self, marker: Marker3D, timestamp: float, cfg: Ball3DKalmanConfig) -> None:
        self.marker_id = marker.id
        self.name = marker.name
        self.cfg = cfg
        self.x = np.array(
            [marker.position_m[0], marker.position_m[1], marker.position_m[2], 0.0, 0.0, 0.0],
            dtype=np.float64,
        )
        self.P = np.diag([0.01, 0.01, 0.01, 25.0, 25.0, 25.0]).astype(np.float64)
        self.last_t = float(timestamp)
        self.radius_m = float(marker.radius_m)
        self.conf = float(marker.conf)
        self.occluded = bool(marker.occluded)
        self.solver_used = marker.solver_used
        self.center_2d_px = marker.center_2d_px.copy() if marker.center_2d_px is not None else None
        self.missed = 0

    def predict(self, timestamp: float) -> None:
        dt = float(np.clip(timestamp - self.last_t, 1e-3, 0.25))
        self.last_t = float(timestamp)

        F = np.eye(6, dtype=np.float64)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt
        self.x = F @ self.x
        if self.cfg.gravity_z_m_s2 != 0.0:
            self.x[2] += 0.5 * self.cfg.gravity_z_m_s2 * dt * dt
            self.x[5] += self.cfg.gravity_z_m_s2 * dt

        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        q = self.cfg.process_noise_accel
        Q = np.zeros((6, 6), dtype=np.float64)
        for pi, vi in ((0, 3), (1, 4), (2, 5)):
            Q[pi, pi] = 0.25 * dt4 * q
            Q[pi, vi] = 0.5 * dt3 * q
            Q[vi, pi] = 0.5 * dt3 * q
            Q[vi, vi] = dt2 * q
        self.P = F @ self.P @ F.T + Q

    def update(self, marker: Marker3D) -> None:
        z = marker.position_m.astype(np.float64)
        r_var = self.cfg.measurement_noise_m2 * (3.0 if marker.occluded else 1.0)
        R = np.eye(3, dtype=np.float64) * r_var

        H = self._H
        y = z - H @ self.x
        S = H @ self.P @ H.T + R

        if self.cfg.adaptive_accel_boost and not marker.occluded:
            nis = float(y @ np.linalg.inv(S) @ y)
            if nis > 11.3:
                boost = min(25.0, nis / 4.0)
                self.P[:3, :3] *= boost
                self.P[3:6, 3:6] *= boost
                S = H @ self.P @ H.T + R

        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(6, dtype=np.float64)
        IKH = I - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ R @ K.T

        self.radius_m = float(marker.radius_m)
        self.conf = 0.5 * self.conf + 0.5 * float(marker.conf)
        self.occluded = bool(marker.occluded)
        self.solver_used = marker.solver_used
        self.center_2d_px = marker.center_2d_px.copy() if marker.center_2d_px is not None else None
        self.missed = 0

    def to_marker(self) -> Marker3D:
        return Marker3D(
            id=self.marker_id,
            name=self.name,
            valid=True,
            position_m=self.x[:3].copy(),
            radius_m=self.radius_m,
            conf=self.conf,
            occluded=bool(self.occluded or self.missed > 0),
            solver_used=f"{self.solver_used}+kf3d" if self.missed == 0 else "kf3d_coast",
            center_2d_px=self.center_2d_px.copy() if self.center_2d_px is not None else None,
        )


class Ball3DKalmanTracker:
    """High-dynamic configurable 3D Kalman tracker for basketball markers."""

    def __init__(self, config: Ball3DKalmanConfig | None = None) -> None:
        self.config = config if config is not None else Ball3DKalmanConfig()
        self._states: dict[int, _Ball3DState] = {}

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        self.config.enabled = bool(value)
        if not self.config.enabled:
            self.reset()

    def reset(self) -> None:
        self._states.clear()

    def update(self, markers: list[Marker3D], timestamp: float | None = None) -> list[Marker3D]:
        if not self.config.enabled:
            return markers

        now = time.perf_counter() if timestamp is None else float(timestamp)
        for st in self._states.values():
            st.predict(now)

        matched_ids: set[int] = set()
        for mk in markers:
            if not mk.valid:
                continue
            if mk.id in self._states:
                st = self._states[mk.id]
                dist = float(np.linalg.norm(st.x[:3] - mk.position_m))
                if dist <= self.config.gate_distance_m:
                    st.update(mk)
                else:
                    self._states[mk.id] = _Ball3DState(mk, now, self.config)
                matched_ids.add(mk.id)
            else:
                self._states[mk.id] = _Ball3DState(mk, now, self.config)
                matched_ids.add(mk.id)

        surviving: dict[int, _Ball3DState] = {}
        for mid, st in self._states.items():
            if mid in matched_ids:
                surviving[mid] = st
            else:
                st.missed += 1
                if st.missed <= self.config.max_missed:
                    st.conf *= 0.88
                    surviving[mid] = st
        self._states = surviving

        return [
            st.to_marker()
            for st in sorted(self._states.values(), key=lambda s: s.conf, reverse=True)
        ]
