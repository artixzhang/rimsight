"""3D coordinate transforms (robot_z_up) and monocular PnP / geometric 3D solvers.

Coordinate conventions (aligned with RoboJuDo):
- Camera optical frame (OpenCV / ZED IMAGE): +X right, +Y down, +Z forward
- Robot camera frame (`robot_z_up`):         +X forward, +Y left, +Z up
- Position units: meters (`m`)
- Quaternion order: `wxyz` (unit quaternion, canonical w >= 0 hemisphere)
- Backboard/hoop rigid body local axes:
    +X_b: outward normal from backboard face toward court/shooter
    +Y_b: backboard horizontal (TL -> TR)
    +Z_b: backboard vertical up (BL -> TL)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from ..config import PhysicalConfig, SolverConfig
from ..perception.ball import BallDetection
from ..perception.hoop import HoopDetection
from ..sources.base import CameraIntrinsics

# Orthogonal right-handed transform: optical (+X right, +Y down, +Z fwd) -> robot (+X fwd, +Y left, +Z up)
T_OPT_TO_ROBOT = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)

# Maps backboard local axes (+X_b normal, +Y_b horiz, +Z_b up) -> IPPE planar frame (x=horiz, y=up, z=normal)
_M_LOCAL_TO_PNP = np.array(
    [
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)

IDENTITY_QUAT_WXYZ = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def optical_to_robot_point(pt_opt: np.ndarray) -> np.ndarray:
    """Transform point(s) (..., 3) from OpenCV optical frame to robot Z-up camera frame."""
    arr = np.asarray(pt_opt, dtype=np.float64)
    return arr @ T_OPT_TO_ROBOT.T


def robot_to_optical_point(pt_robot: np.ndarray) -> np.ndarray:
    """Transform point(s) (..., 3) from robot Z-up camera frame to OpenCV optical frame."""
    arr = np.asarray(pt_robot, dtype=np.float64)
    return arr @ T_OPT_TO_ROBOT


def rot_matrix_to_quat_wxyz(rot: np.ndarray) -> np.ndarray:
    """Convert a 3x3 right-handed rotation matrix to a canonical unit quaternion [w, x, y, z]."""
    R = np.asarray(rot, dtype=np.float64)
    if R.shape != (3, 3):
        raise ValueError(f"Expected (3, 3) rotation matrix, got {R.shape}")

    trace = float(np.trace(R))
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + R[0, 0] - R[1, 1] - R[2, 2]))
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + R[1, 1] - R[0, 0] - R[2, 2]))
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + R[2, 2] - R[0, 0] - R[1, 1]))
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s

    q = np.array([w, x, y, z], dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm <= 1e-12:
        return IDENTITY_QUAT_WXYZ.copy()
    q /= norm
    if q[0] < 0.0:
        q = -q
    return q


def quat_wxyz_to_rot_matrix(quat_wxyz: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [w, x, y, z] to a 3x3 rotation matrix."""
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if norm <= 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / norm
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


@dataclass
class RigidBody3D:
    """6-DoF rigid body pose in robot Z-up camera frame (meters, wxyz quaternion)."""

    id: int
    name: str
    valid: bool
    position_m: np.ndarray  # shape (3,): [x_fwd, y_left, z_up]
    orientation_wxyz: np.ndarray  # shape (4,): [w, x, y, z]
    conf: float
    solver_used: str = "pnp"
    reproj_error_px: float | None = None
    rim_ring_2d_px: np.ndarray | None = None  # shape (N, 2) projected 3D rim ring
    net_ring_2d_px: np.ndarray | None = None  # shape (N, 2) projected lower net ring
    bracket_2d_px: np.ndarray | None = None  # shape (2, 2, 2) two mounting bars
    rim_center_2d_px: np.ndarray | None = None  # shape (2,) projected 3D rim center
    axes_2d_px: np.ndarray | None = None  # shape (4, 2): [origin, +X, +Y, +Z]

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": int(self.id),
            "name": self.name,
            "valid": bool(self.valid),
            "position": [round(float(v), 5) for v in self.position_m],
            "orientation": [round(float(v), 6) for v in self.orientation_wxyz],
            "conf": round(float(self.conf), 4),
            "solver_used": self.solver_used,
        }
        if self.reproj_error_px is not None:
            out["reproj_error_px"] = round(float(self.reproj_error_px), 2)
        return out


@dataclass
class Marker3D:
    """3-DoF marker position (no rotation) in robot Z-up camera frame (meters)."""

    id: int
    name: str
    valid: bool
    position_m: np.ndarray  # shape (3,): [x_fwd, y_left, z_up]
    radius_m: float
    conf: float
    occluded: bool = False
    solver_used: str = "monocular"
    center_2d_px: np.ndarray | None = None  # shape (2,)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": int(self.id),
            "name": self.name,
            "valid": bool(self.valid),
            "position": [round(float(v), 5) for v in self.position_m],
            "radius_m": round(float(self.radius_m), 4),
            "conf": round(float(self.conf), 4),
            "occluded": bool(self.occluded),
            "solver_used": self.solver_used,
        }


def _project_hoop_3d_graphics(
    R_opt_from_local: np.ndarray,
    t_opt_board_center: np.ndarray,
    intrinsics: CameraIntrinsics,
    physical: PhysicalConfig,
    n_ring: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project 3D rim ring, net ring, mounting bracket, rim center & axes into 2D image pixels."""
    H = float(physical.backboard_height_m)
    z_root = -0.5 * H + physical.effective_rim_height_m
    d_rim = float(physical.rim_center_offset_m)
    r_rim = float(physical.rim_radius_m)

    def to_opt(pts_local: np.ndarray) -> np.ndarray:
        return (pts_local @ R_opt_from_local.T) + t_opt_board_center.reshape(1, 3)

    angles = np.linspace(0.0, 2.0 * math.pi, n_ring, endpoint=False)
    rim_local = np.stack(
        [
            d_rim + r_rim * np.cos(angles),
            r_rim * np.sin(angles),
            np.full_like(angles, z_root),
        ],
        axis=1,
    )

    net_r = 0.62 * r_rim
    net_drop = min(0.40, 1.65 * r_rim)
    net_local = np.stack(
        [
            d_rim + net_r * np.cos(angles),
            net_r * np.sin(angles),
            np.full_like(angles, z_root - net_drop),
        ],
        axis=1,
    )

    back_x = max(0.0, d_rim - r_rim)
    bw_bar = 0.25 * r_rim
    bracket_local = np.array(
        [
            [0.0, -bw_bar, z_root],
            [back_x, -bw_bar, z_root],
            [0.0, bw_bar, z_root],
            [back_x, bw_bar, z_root],
        ],
        dtype=np.float64,
    )

    rim_center_local = np.array([[d_rim, 0.0, z_root]], dtype=np.float64)
    axis_len = 0.28
    axes_local = np.array(
        [
            [d_rim, 0.0, z_root],
            [d_rim + axis_len, 0.0, z_root],  # +X outward normal
            [d_rim, axis_len, z_root],        # +Y horizontal
            [d_rim, 0.0, z_root + axis_len],  # +Z up
        ],
        dtype=np.float64,
    )

    rim_2d = intrinsics.project_optical(to_opt(rim_local))
    net_2d = intrinsics.project_optical(to_opt(net_local))
    bracket_2d = intrinsics.project_optical(to_opt(bracket_local)).reshape(2, 2, 2)
    center_2d = intrinsics.project_optical(to_opt(rim_center_local))[0]
    axes_2d = intrinsics.project_optical(to_opt(axes_local))
    return rim_2d, net_2d, bracket_2d, center_2d, axes_2d


def solve_backboard_pnp(
    det: HoopDetection,
    intrinsics: CameraIntrinsics,
    physical: PhysicalConfig,
    solver_cfg: SolverConfig | None = None,
    *,
    body_id: int = 1,
    name: str = "basket",
) -> RigidBody3D | None:
    """Estimate 6-DoF hoop rigid body pose in robot Z-up frame from 4 backboard corners via IPPE PnP."""
    W = float(physical.backboard_width_m)
    H = float(physical.backboard_height_m)
    if W <= 0.05 or H <= 0.05:
        return None

    # Planar Z=0 object points in IPPE frame (x=right, y=up, z=outward normal): [TL, TR, BR, BL]
    obj_pts = np.array(
        [
            [-0.5 * W, 0.5 * H, 0.0],
            [0.5 * W, 0.5 * H, 0.0],
            [0.5 * W, -0.5 * H, 0.0],
            [-0.5 * W, -0.5 * H, 0.0],
        ],
        dtype=np.float64,
    )
    img_pts = np.asarray(det.corners_xy[:4], dtype=np.float64).reshape(4, 2)

    try:
        n_sols, rvecs, tvecs, reproj_errs = cv2.solvePnPGeneric(
            obj_pts,
            img_pts,
            intrinsics.K,
            intrinsics.dist_array,
            flags=cv2.SOLVEPNP_IPPE,
        )
    except cv2.error:
        return None

    if n_sols <= 0:
        return None

    min_d = solver_cfg.min_depth_m if solver_cfg is not None else 0.30
    max_d = solver_cfg.max_depth_m if solver_cfg is not None else 20.0

    best_candidate: tuple[float, np.ndarray, np.ndarray, float] | None = None
    for idx in range(int(n_sols)):
        rvec = np.asarray(rvecs[idx], dtype=np.float64).reshape(3, 1)
        tvec = np.asarray(tvecs[idx], dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(rvec)) or not np.all(np.isfinite(tvec)):
            continue
        if tvec[2] < min_d or tvec[2] > max_d:
            continue

        R_opt_from_pnp, _ = cv2.Rodrigues(rvec)
        # Outward board normal (+z_pnp) must face toward camera (-tvec)
        normal_opt = R_opt_from_pnp[:, 2]
        facing = float(np.dot(normal_opt, -tvec))
        if facing <= 0.0:
            continue

        err = float(reproj_errs[idx].item()) if reproj_errs is not None else 0.0
        # Slight preference for upright board (+y_pnp aligned with camera up = -y_opt)
        up_alignment = float(-R_opt_from_pnp[1, 1])
        if up_alignment < 0.25:
            continue

        score = err
        if best_candidate is None or score < best_candidate[0]:
            best_candidate = (score, rvec, tvec, err)

    if best_candidate is None:
        return None

    _, best_rvec, best_tvec, err_px = best_candidate

    # Refine with Levenberg-Marquardt iterative solver
    try:
        ok, ref_rvec, ref_tvec = cv2.solvePnP(
            obj_pts,
            img_pts,
            intrinsics.K,
            intrinsics.dist_array,
            rvec=best_rvec,
            tvec=best_tvec.reshape(3, 1),
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if ok and np.all(np.isfinite(ref_rvec)) and np.all(np.isfinite(ref_tvec)):
            ref_t = ref_tvec.reshape(3)
            if min_d <= ref_t[2] <= max_d:
                best_rvec = ref_rvec
                best_tvec = ref_t
    except cv2.error:
        pass

    R_opt_from_pnp, _ = cv2.Rodrigues(best_rvec)
    R_opt_from_local = R_opt_from_pnp @ _M_LOCAL_TO_PNP

    # Compute exact rim center in optical frame, then transform to robot Z-up camera frame
    z_root = -0.5 * H + physical.effective_rim_height_m
    rim_local = np.array([float(physical.rim_center_offset_m), 0.0, z_root], dtype=np.float64)
    rim_opt = R_opt_from_local @ rim_local + best_tvec

    pos_robot = optical_to_robot_point(rim_opt)
    R_robot_from_local = T_OPT_TO_ROBOT @ R_opt_from_local
    quat_wxyz = rot_matrix_to_quat_wxyz(R_robot_from_local)

    rim_2d, net_2d, bracket_2d, center_2d, axes_2d = _project_hoop_3d_graphics(
        R_opt_from_local, best_tvec, intrinsics, physical
    )

    return RigidBody3D(
        id=int(det.track_id) if det.track_id is not None else body_id,
        name=name,
        valid=True,
        position_m=pos_robot,
        orientation_wxyz=quat_wxyz,
        conf=float(det.conf),
        solver_used="pnp",
        reproj_error_px=err_px,
        rim_ring_2d_px=rim_2d,
        net_ring_2d_px=net_2d,
        bracket_2d_px=bracket_2d,
        rim_center_2d_px=center_2d,
        axes_2d_px=axes_2d,
    )


def solve_ball_monocular(
    det: BallDetection,
    intrinsics: CameraIntrinsics,
    physical: PhysicalConfig,
    solver_cfg: SolverConfig | None = None,
    *,
    marker_id: int = 101,
    name: str = "ball",
) -> Marker3D | None:
    """Estimate 3-DoF basketball center in robot Z-up frame from apparent pixel radius + known physical radius."""
    r_px = float(det.radius_px)
    R_ball = float(physical.ball_radius_m)
    if r_px < 3.0 or R_ball <= 0.01:
        return None

    u, v = float(det.center_xy[0]), float(det.center_xy[1])
    # Undistorted normalized viewing ray in optical frame
    pts_norm = cv2.undistortPoints(
        np.array([[[u, v]]], dtype=np.float64), intrinsics.K, intrinsics.dist_array
    ).reshape(2)
    ray = np.array([pts_norm[0], pts_norm[1], 1.0], dtype=np.float64)
    ray_unit = ray / float(np.linalg.norm(ray))

    f_eff = math.sqrt(max(intrinsics.fx * intrinsics.fy, 1.0))
    # Exact spherical angular projection: sin(alpha) = R / d, tan(alpha) ~ r_px / f_eff
    dist_center = R_ball * math.sqrt(f_eff * f_eff + r_px * r_px) / r_px

    min_d = solver_cfg.min_depth_m if solver_cfg is not None else 0.25
    max_d = solver_cfg.max_depth_m if solver_cfg is not None else 20.0
    if not (min_d <= dist_center <= max_d):
        return None

    pos_opt = ray_unit * dist_center
    pos_robot = optical_to_robot_point(pos_opt)

    return Marker3D(
        id=int(det.track_id) if det.track_id is not None else marker_id,
        name=name,
        valid=True,
        position_m=pos_robot,
        radius_m=R_ball,
        conf=float(det.conf),
        occluded=bool(det.occluded),
        solver_used="monocular_size",
        center_2d_px=det.center_xy.copy(),
    )


def draw_3d_overlays(
    frame_bgr: np.ndarray,
    rigid_bodies: list[RigidBody3D],
    markers: list[Marker3D],
    *,
    show_axes: bool = True,
    copy: bool = True,
) -> np.ndarray:
    """Render perspective-projected 3D hoop graphics and robot-frame (X, Y, Z) m coordinate badges."""
    out = frame_bgr.copy() if copy else frame_bgr
    h, w = out.shape[:2]

    for rb in rigid_bodies:
        if not rb.valid:
            continue

        # 1. Mounting bracket bars
        if rb.bracket_2d_px is not None:
            for bar in rb.bracket_2d_px:
                p0 = tuple(np.round(bar[0]).astype(int))
                p1 = tuple(np.round(bar[1]).astype(int))
                cv2.line(out, p0, p1, (60, 80, 230), 3, cv2.LINE_AA)

        # 2. Subtle 3D net cone lines & lower ring
        if rb.rim_ring_2d_px is not None and rb.net_ring_2d_px is not None:
            rim_pts = np.round(rb.rim_ring_2d_px).astype(np.int32)
            net_pts = np.round(rb.net_ring_2d_px).astype(np.int32)
            step = max(1, len(rim_pts) // 8)
            for k in range(0, len(rim_pts), step):
                cv2.line(out, tuple(rim_pts[k]), tuple(net_pts[k]), (220, 220, 220), 1, cv2.LINE_AA)
            cv2.polylines(out, [net_pts], isClosed=True, color=(200, 200, 200), thickness=1, lineType=cv2.LINE_AA)

        # 3. 3D perspective hoop ring (bright orange-red)
        if rb.rim_ring_2d_px is not None:
            rim_pts = np.round(rb.rim_ring_2d_px).astype(np.int32)
            cv2.polylines(out, [rim_pts], isClosed=True, color=(0, 95, 255), thickness=3, lineType=cv2.LINE_AA)

        # 4. Local 3D coordinate axes (+X red normal, +Y green horiz, +Z blue up)
        if show_axes and rb.axes_2d_px is not None and len(rb.axes_2d_px) == 4:
            o = tuple(np.round(rb.axes_2d_px[0]).astype(int))
            for idx, col in ((1, (0, 0, 255)), (2, (0, 220, 0)), (3, (255, 140, 0))):
                p = tuple(np.round(rb.axes_2d_px[idx]).astype(int))
                cv2.line(out, o, p, col, 2, cv2.LINE_AA)

        # 5. 3D rim center marker + robot-frame coordinate label
        if rb.rim_center_2d_px is not None:
            cx, cy = int(round(float(rb.rim_center_2d_px[0]))), int(round(float(rb.rim_center_2d_px[1])))
            cv2.drawMarker(out, (cx, cy), (0, 255, 255), markerType=cv2.MARKER_DIAMOND, markerSize=12, thickness=2)
            x, y, z = rb.position_m
            txt = f"RIM 3D ({rb.solver_used}): X{x:+.2f} Y{y:+.2f} Z{z:+.2f}m"
            tx = max(8, min(w - 330, cx + 12))
            ty = max(24, min(h - 12, cy + 20))
            cv2.rectangle(out, (tx - 4, ty - 16), (min(w - 4, tx + 315), ty + 6), (20, 20, 20), -1)
            cv2.putText(out, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)

    for mk in markers:
        if not mk.valid or mk.center_2d_px is None:
            continue
        cx, cy = int(round(float(mk.center_2d_px[0]))), int(round(float(mk.center_2d_px[1])))
        x, y, z = mk.position_m
        txt = f"BALL 3D: X{x:+.2f} Y{y:+.2f} Z{z:+.2f}m"
        tx = max(8, min(w - 260, cx + 14))
        ty = max(24, min(h - 12, cy + 22))
        cv2.rectangle(out, (tx - 4, ty - 16), (min(w - 4, tx + 245), ty + 6), (20, 20, 20), -1)
        cv2.putText(out, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 200, 255), 1, cv2.LINE_AA)

    return out
