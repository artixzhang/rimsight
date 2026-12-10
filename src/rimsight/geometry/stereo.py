"""Gravity-constrained PnP and Sparse Stereo-PnP solvers for transparent backboards & basketballs.

Designed specifically to solve transparent glass/acrylic backboards where dense stereo depth maps
(like ZED NEURAL_LIGHT) suffer from see-through background bleeding and heavy GPU overhead:

1. Gravity-Constrained 4-DoF Parameterization:
   Locks the backboard's vertical axis (+Z_b) to the camera IMU's world-up vector (-gravity_opt),
   reducing rotation from 3-DoF to 1-DoF horizontal yaw (theta). Eliminates IPPE planar flip
   ambiguity and stabilizes normal/rim-protrusion estimation by an order of magnitude.

2. Sparse Stereo Epipolar Matching + Joint Stereo-PnP:
   Uses rectified right-eye stereo images (e.g. ZED VIEW.RIGHT with DEPTH_MODE.NONE) to perform
   fast (<0.4 ms CPU) 1D epipolar NCC sub-pixel matching strictly around the 4 outer corners and
   ball core. Fuses left 4 corners + right horizontal observations in a Huber-weighted
   Levenberg-Marquardt optimizer, and optionally auto-estimates backboard physical size when
   use_physical_size_prior is disabled.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from ..config import PhysicalConfig, SolverConfig
from ..perception.ball import BallDetection
from ..perception.hoop import HoopDetection
from ..sources.base import CameraIntrinsics
from .pnp import (
    Marker3D,
    RigidBody3D,
    T_OPT_TO_ROBOT,
    _M_LOCAL_TO_PNP,
    _project_hoop_3d_graphics,
    optical_to_robot_point,
    rot_matrix_to_quat_wxyz,
    solve_backboard_pnp,
)


@dataclass
class StereoCornerMatch:
    """Result of sparse epipolar matching for the 4 backboard corners."""

    u_right: np.ndarray  # (4,) float64 matched right-eye x pixels (NaN where unmatched)
    ncc: np.ndarray  # (4,) float64 normalized cross-correlation peak scores
    depths_m: np.ndarray  # (4,) float64 triangulated optical Z in meters (NaN where unmatched)
    n_matched: int


def _parabolic_subpixel_x(row_1d: np.ndarray, peak_idx: int) -> float:
    """Sub-pixel parabolic peak refinement around peak_idx in a 1D response array."""
    if peak_idx <= 0 or peak_idx >= len(row_1d) - 1:
        return float(peak_idx)
    y0 = float(row_1d[peak_idx - 1])
    y1 = float(row_1d[peak_idx])
    y2 = float(row_1d[peak_idx + 1])
    denom = 2.0 * (y0 - 2.0 * y1 + y2)
    if abs(denom) < 1e-9:
        return float(peak_idx)
    delta = float(np.clip((y0 - y2) / denom, -0.5, 0.5))
    return float(peak_idx) + delta


def _huber_weight(residual: float, delta: float) -> float:
    a = abs(residual)
    if a <= delta:
        return 1.0
    return delta / a


def _gravity_horizontal_basis(gravity_opt: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Build right-handed basis (e1_right, e2_fwd, u_up) in optical frame from unit gravity-down vector."""
    g = np.asarray(gravity_opt, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(g))
    if not np.all(np.isfinite(g)) or norm < 1e-6:
        return None
    u_up = -g / norm  # World +Z up in OpenCV optical frame (approx [0, -1, 0] when level)
    # Reject upside-down or wildly uncalibrated gravity vectors
    if float(-u_up[1]) < 0.15:
        return None

    ref_fwd = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    e1 = np.cross(ref_fwd, u_up)  # Roughly camera +X right
    n1 = float(np.linalg.norm(e1))
    if n1 < 1e-4:
        ref_alt = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        e1 = ref_alt - float(np.dot(ref_alt, u_up)) * u_up
        n1 = float(np.linalg.norm(e1))
        if n1 < 1e-4:
            return None
    e1 = e1 / n1
    e2 = np.cross(u_up, e1)  # Roughly camera +Z horizontal forward
    e2 = e2 / max(float(np.linalg.norm(e2)), 1e-12)
    return e1, e2, u_up


def _rotation_from_yaw(yaw: float, e1: np.ndarray, e2: np.ndarray, u_up: np.ndarray) -> np.ndarray:
    """Backboard local axes [+X_b normal, +Y_b horiz, +Z_b up] in optical frame for horizontal yaw."""
    c = math.cos(yaw)
    s = math.sin(yaw)
    x_b = -c * e2 + s * e1  # At yaw=0, points toward camera (-e2)
    y_b = c * e1 + s * e2   # At yaw=0, points right (+e1, TL->TR)
    return np.column_stack([x_b, y_b, u_up])


def match_stereo_corners(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    corners_xy: np.ndarray,
    intrinsics: CameraIntrinsics,
    baseline_m: float,
    *,
    min_depth_m: float = 0.35,
    max_depth_m: float = 15.0,
    patch_radius: int = 10,
    epipolar_v_tol: int = 2,
    min_ncc: float = 0.50,
) -> StereoCornerMatch:
    """Fast 1D epipolar NCC sub-pixel matching for 4 backboard corners on rectified stereo images."""
    fh, fw = left_bgr.shape[:2]
    u_right = np.full(4, np.nan, dtype=np.float64)
    ncc_arr = np.zeros(4, dtype=np.float64)
    depths = np.full(4, np.nan, dtype=np.float64)

    if right_bgr.shape[:2] != (fh, fw) or baseline_m <= 1e-4 or intrinsics.fx <= 1.0:
        return StereoCornerMatch(u_right, ncc_arr, depths, 0)

    pts = np.asarray(corners_xy[:4], dtype=np.float64).reshape(4, 2)
    r = max(6, int(patch_radius))
    v_tol = max(0, int(epipolar_v_tol))

    # Convert only the tight vertical band covering the 4 corners to grayscale (<0.15 ms)
    v_min = max(0, int(math.floor(float(pts[:, 1].min()))) - r - v_tol - 2)
    v_max = min(fh, int(math.ceil(float(pts[:, 1].max()))) + r + v_tol + 3)
    if v_max - v_min < 2 * r + 1:
        return StereoCornerMatch(u_right, ncc_arr, depths, 0)

    gray_l = cv2.cvtColor(left_bgr[v_min:v_max], cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(right_bgr[v_min:v_max], cv2.COLOR_BGR2GRAY)

    fx_b = float(intrinsics.fx) * float(baseline_m)
    d_min = max(1.0, fx_b / max(float(max_depth_m), 1.0))
    d_max = fx_b / max(float(min_depth_m), 0.25)

    for k in range(4):
        u_l = float(pts[k, 0])
        v_l = float(pts[k, 1])
        ui = int(round(u_l))
        vi = int(round(v_l)) - v_min
        if ui - r < 0 or ui + r + 1 > fw or vi - r < 0 or vi + r + 1 > gray_l.shape[0]:
            continue

        patch = gray_l[vi - r : vi + r + 1, ui - r : ui + r + 1]
        if float(np.std(patch)) < 7.0:
            continue

        # Right-eye epipolar search strip: u_R = u_L - disparity
        u_search_lo = max(r, int(math.floor(u_l - d_max)))
        u_search_hi = min(fw - r - 1, int(math.ceil(u_l - d_min)))
        if u_search_hi - u_search_lo < 4:
            continue

        v_lo = max(r, vi - v_tol)
        v_hi = min(gray_r.shape[0] - r - 1, vi + v_tol)
        strip = gray_r[v_lo - r : v_hi + r + 1, u_search_lo - r : u_search_hi + r + 1]
        if strip.shape[0] < patch.shape[0] or strip.shape[1] < patch.shape[1]:
            continue

        res = cv2.matchTemplate(strip, patch, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val < min_ncc:
            continue

        best_row = res[max_loc[1], :]
        sub_x = _parabolic_subpixel_x(best_row, int(max_loc[0]))
        # Preserve sub-pixel alignment relative to fractional u_l
        u_r_matched = float(u_search_lo) + sub_x + (u_l - float(ui))
        disp = u_l - u_r_matched
        if disp < max(0.75, d_min * 0.85) or disp > d_max * 1.15:
            continue

        z_m = fx_b / disp
        if not (min_depth_m <= z_m <= max_depth_m):
            continue

        u_right[k] = u_r_matched
        ncc_arr[k] = float(max_val)
        depths[k] = z_m

    # Cross-corner consistency filter: reject single occluded/mismatched corner outliers
    valid_idx = np.where(np.isfinite(depths))[0]
    if len(valid_idx) >= 3:
        z_med = float(np.median(depths[valid_idx]))
        tol = max(0.85, 0.32 * z_med)
        for k in valid_idx:
            if abs(float(depths[k]) - z_med) > tol:
                u_right[k] = np.nan
                ncc_arr[k] = 0.0
                depths[k] = np.nan

    n_matched = int(np.sum(np.isfinite(u_right)))
    return StereoCornerMatch(u_right=u_right, ncc=ncc_arr, depths_m=depths, n_matched=n_matched)


def estimate_board_size_from_stereo(
    corners_xy: np.ndarray,
    match: StereoCornerMatch,
    intrinsics: CameraIntrinsics,
) -> tuple[float, float] | None:
    """Estimate physical backboard (width_m, height_m) directly from triangulated stereo corners."""
    if match.n_matched < 3:
        return None
    pts = np.asarray(corners_xy[:4], dtype=np.float64).reshape(4, 2)
    z_vals = match.depths_m.copy()
    valid = np.isfinite(z_vals)
    if np.sum(valid) == 3:
        # Complete 4th corner depth via planar parallelogram approximation (z0 + z2 ≈ z1 + z3)
        miss = int(np.where(~valid)[0][0])
        opp = (miss + 2) % 4
        adj1, adj2 = (miss + 1) % 4, (miss + 3) % 4
        z_est = float(z_vals[adj1] + z_vals[adj2] - z_vals[opp])
        if z_est > 0.35:
            z_vals[miss] = z_est
        else:
            return None

    pts_3d = np.zeros((4, 3), dtype=np.float64)
    for k in range(4):
        z = float(z_vals[k])
        pts_3d[k, 0] = (float(pts[k, 0]) - intrinsics.cx) * z / intrinsics.fx
        pts_3d[k, 1] = (float(pts[k, 1]) - intrinsics.cy) * z / intrinsics.fy
        pts_3d[k, 2] = z

    w_est = 0.5 * (float(np.linalg.norm(pts_3d[1] - pts_3d[0])) + float(np.linalg.norm(pts_3d[2] - pts_3d[3])))
    h_est = 0.5 * (float(np.linalg.norm(pts_3d[3] - pts_3d[0])) + float(np.linalg.norm(pts_3d[2] - pts_3d[1])))
    if not (0.40 <= w_est <= 2.30 and 0.30 <= h_est <= 1.50):
        return None
    aspect = w_est / max(h_est, 1e-6)
    if not (1.10 <= aspect <= 2.20):
        return None
    return w_est, h_est


def _lm_gravity_stereo_pnp(
    img_pts_l: np.ndarray,
    u_right: np.ndarray | None,
    stereo_weights: np.ndarray | None,
    intrinsics: CameraIntrinsics,
    baseline_m: float,
    W: float,
    H: float,
    e1: np.ndarray,
    e2: np.ndarray,
    u_up: np.ndarray,
    init_yaw: float,
    init_t: np.ndarray,
    *,
    max_iters: int = 14,
) -> tuple[float, np.ndarray, float, float]:
    """4-DoF Huber-weighted Levenberg-Marquardt optimizer over [yaw, tx, ty, tz].

    Returns (yaw, t_opt, total_cost, left_rmse_px).
    """
    # Local 2D coordinates on backboard plane: [TL, TR, BR, BL] -> (y_local, z_local)
    yz = np.array(
        [
            [-0.5 * W, 0.5 * H],
            [0.5 * W, 0.5 * H],
            [0.5 * W, -0.5 * H],
            [-0.5 * W, -0.5 * H],
        ],
        dtype=np.float64,
    )
    fx, fy, cx, cy = float(intrinsics.fx), float(intrinsics.fy), float(intrinsics.cx), float(intrinsics.cy)
    has_stereo = (
        u_right is not None
        and stereo_weights is not None
        and baseline_m > 1e-4
        and bool(np.any(np.isfinite(u_right)))
    )

    yaw = float(init_yaw)
    t = np.asarray(init_t, dtype=np.float64).copy()
    lam = 1e-3

    def eval_residuals_and_jac(th: float, tv: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
        R = _rotation_from_yaw(th, e1, e2, u_up)
        x_b, y_b, z_b = R[:, 0], R[:, 1], R[:, 2]
        res_list: list[float] = []
        jac_list: list[np.ndarray] = []
        w_list: list[float] = []
        sq_left = 0.0

        for i in range(4):
            yi, zi = float(yz[i, 0]), float(yz[i, 1])
            P = yi * y_b + zi * z_b + tv
            Z = float(P[2])
            if Z <= 0.15:
                return np.zeros(0), np.zeros((0, 4)), 1e12, 1e6
            inv_z = 1.0 / Z
            X, Y = float(P[0]), float(P[1])

            # Analytical derivative dP/dtheta = -yi * x_b, dP/dt = I3
            dP_dth = -yi * x_b

            # Left camera reprojection
            u_hat = fx * X * inv_z + cx
            v_hat = fy * Y * inv_z + cy
            ru = u_hat - float(img_pts_l[i, 0])
            rv = v_hat - float(img_pts_l[i, 1])
            sq_left += ru * ru + rv * rv

            du_dP = np.array([fx * inv_z, 0.0, -fx * X * inv_z * inv_z], dtype=np.float64)
            dv_dP = np.array([0.0, fy * inv_z, -fy * Y * inv_z * inv_z], dtype=np.float64)

            ju = np.array([float(np.dot(du_dP, dP_dth)), du_dP[0], du_dP[1], du_dP[2]], dtype=np.float64)
            jv = np.array([float(np.dot(dv_dP, dP_dth)), dv_dP[0], dv_dP[1], dv_dP[2]], dtype=np.float64)

            wl_u = _huber_weight(ru, 4.0)
            wl_v = _huber_weight(rv, 4.0)
            res_list.extend([ru, rv])
            jac_list.extend([ju, jv])
            w_list.extend([wl_u, wl_v])

            # Right camera horizontal epipolar observation (X_R = X - B)
            if has_stereo and u_right is not None and stereo_weights is not None:
                ur_obs = float(u_right[i])
                ws_base = float(stereo_weights[i])
                if np.isfinite(ur_obs) and ws_base > 0.0:
                    Xr = X - baseline_m
                    ur_hat = fx * Xr * inv_z + cx
                    r_ur = ur_hat - ur_obs
                    dur_dP = np.array([fx * inv_z, 0.0, -fx * Xr * inv_z * inv_z], dtype=np.float64)
                    jur = np.array([float(np.dot(dur_dP, dP_dth)), dur_dP[0], dur_dP[1], dur_dP[2]], dtype=np.float64)
                    wr = ws_base * _huber_weight(r_ur, 3.0)
                    res_list.append(r_ur)
                    jac_list.append(jur)
                    w_list.append(wr)

        r_vec = np.asarray(res_list, dtype=np.float64)
        J_mat = np.vstack(jac_list)
        w_vec = np.asarray(w_list, dtype=np.float64)
        cost = float(np.sum(w_vec * r_vec * r_vec))
        left_rmse = math.sqrt(sq_left / 8.0)
        return r_vec * np.sqrt(w_vec), J_mat * np.sqrt(w_vec)[:, None], cost, left_rmse

    r_w, J_w, cost, left_rmse = eval_residuals_and_jac(yaw, t)
    for _ in range(max_iters):
        if len(r_w) < 4:
            break
        H_mat = J_w.T @ J_w
        g_vec = J_w.T @ r_w
        diag = np.maximum(np.diag(H_mat), 1e-6)
        A = H_mat + lam * np.diag(diag)
        try:
            step = -np.linalg.solve(A, g_vec)
        except np.linalg.LinAlgError:
            break

        cand_yaw = float(np.clip(yaw + step[0], -1.45, 1.45))
        cand_t = t + step[1:4]
        nr_w, nJ_w, ncost, nrmse = eval_residuals_and_jac(cand_yaw, cand_t)
        if ncost < cost:
            yaw, t = cand_yaw, cand_t
            r_w, J_w, cost, left_rmse = nr_w, nJ_w, ncost, nrmse
            lam = max(1e-6, lam * 0.35)
            if float(np.linalg.norm(step)) < 1e-5:
                break
        else:
            lam = min(1e4, lam * 5.0)

    return yaw, t, cost, left_rmse


def _lm_6dof_stereo_pnp(
    obj_pts_pnp: np.ndarray,
    img_pts_l: np.ndarray,
    u_right: np.ndarray,
    stereo_weights: np.ndarray,
    intrinsics: CameraIntrinsics,
    baseline_m: float,
    init_rvec: np.ndarray,
    init_tvec: np.ndarray,
    *,
    max_iters: int = 10,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """6-DoF Huber-weighted Stereo-PnP refinement (used when stereo right eye is present without IMU)."""
    fx, fy, cx, cy = float(intrinsics.fx), float(intrinsics.fy), float(intrinsics.cx), float(intrinsics.cy)
    rvec = np.asarray(init_rvec, dtype=np.float64).reshape(3).copy()
    tvec = np.asarray(init_tvec, dtype=np.float64).reshape(3).copy()
    lam = 1e-2

    def eval_cost(rv: np.ndarray, tv: np.ndarray) -> tuple[np.ndarray, float, float]:
        R, _ = cv2.Rodrigues(rv)
        pts_opt = (obj_pts_pnp @ R.T) + tv.reshape(1, 3)
        if np.any(pts_opt[:, 2] <= 0.15):
            return np.zeros(0), 1e12, 1e6
        res = []
        ws = []
        sq_l = 0.0
        for i in range(4):
            X, Y, Z = float(pts_opt[i, 0]), float(pts_opt[i, 1]), float(pts_opt[i, 2])
            ru = fx * X / Z + cx - float(img_pts_l[i, 0])
            rv_i = fy * Y / Z + cy - float(img_pts_l[i, 1])
            sq_l += ru * ru + rv_i * rv_i
            res.extend([ru, rv_i])
            ws.extend([_huber_weight(ru, 4.0), _huber_weight(rv_i, 4.0)])
            if np.isfinite(u_right[i]) and stereo_weights[i] > 0.0:
                r_ur = fx * (X - baseline_m) / Z + cx - float(u_right[i])
                res.append(r_ur)
                ws.append(float(stereo_weights[i]) * _huber_weight(r_ur, 3.0))
        r_arr = np.asarray(res, dtype=np.float64)
        w_arr = np.asarray(ws, dtype=np.float64)
        return r_arr * np.sqrt(w_arr), float(np.sum(w_arr * r_arr * r_arr)), math.sqrt(sq_l / 8.0)

    r_w, cost, left_rmse = eval_cost(rvec, tvec)
    eps = 1e-5
    for _ in range(max_iters):
        if len(r_w) < 6:
            break
        J = np.zeros((len(r_w), 6), dtype=np.float64)
        for j in range(6):
            dr = np.zeros(3)
            dt = np.zeros(3)
            if j < 3:
                dr[j] = eps
            else:
                dt[j - 3] = eps
            rp, _, _ = eval_cost(rvec + dr, tvec + dt)
            if len(rp) != len(r_w):
                return rvec, tvec, cost, left_rmse
            J[:, j] = (rp - r_w) / eps
        H_mat = J.T @ J
        g_vec = J.T @ r_w
        A = H_mat + lam * np.diag(np.maximum(np.diag(H_mat), 1e-6))
        try:
            step = -np.linalg.solve(A, g_vec)
        except np.linalg.LinAlgError:
            break
        nr_w, ncost, nrmse = eval_cost(rvec + step[:3], tvec + step[3:])
        if ncost < cost:
            rvec = rvec + step[:3]
            tvec = tvec + step[3:]
            r_w, cost, left_rmse = nr_w, ncost, nrmse
            lam = max(1e-5, lam * 0.4)
            if float(np.linalg.norm(step)) < 1e-5:
                break
        else:
            lam = min(1e4, lam * 5.0)
    return rvec, tvec, cost, left_rmse


def solve_backboard_stereo_pnp(
    det: HoopDetection,
    intrinsics: CameraIntrinsics,
    physical: PhysicalConfig,
    solver_cfg: SolverConfig,
    *,
    right_bgr: np.ndarray | None = None,
    left_bgr: np.ndarray | None = None,
    baseline_m: float | None = None,
    gravity_opt: np.ndarray | None = None,
    size_override_wh: tuple[float, float] | None = None,
    body_id: int = 1,
    name: str = "basket",
) -> tuple[RigidBody3D | None, tuple[float, float] | None]:
    """Solve 6-DoF backboard/hoop pose using IMU Gravity-Constrained PnP + Sparse Stereo-PnP.

    Returns `(RigidBody3D | None, estimated_board_wh_from_stereo_or_None)`.
    """
    use_gravity = bool(solver_cfg.use_imu_gravity) and gravity_opt is not None
    use_stereo = (
        bool(solver_cfg.use_stereo_matching)
        and left_bgr is not None
        and right_bgr is not None
        and baseline_m is not None
        and baseline_m > 1e-4
    )

    min_d = float(solver_cfg.min_depth_m)
    max_d = float(solver_cfg.max_depth_m)

    # 1. Sparse epipolar matching on the 4 outer corners (if right stereo image available)
    stereo_match: StereoCornerMatch | None = None
    est_wh: tuple[float, float] | None = None
    if use_stereo and left_bgr is not None and right_bgr is not None and baseline_m is not None:
        stereo_match = match_stereo_corners(
            left_bgr,
            right_bgr,
            det.corners_xy,
            intrinsics,
            baseline_m,
            min_depth_m=min_d,
            max_depth_m=max_d,
        )
        if stereo_match.n_matched >= 3:
            est_wh = estimate_board_size_from_stereo(det.corners_xy, stereo_match, intrinsics)

    # 2. Determine physical backboard (W, H)
    if solver_cfg.use_physical_size_prior:
        W = float(physical.backboard_width_m)
        H = float(physical.backboard_height_m)
    elif size_override_wh is not None:
        W, H = float(size_override_wh[0]), float(size_override_wh[1])
    elif est_wh is not None:
        W, H = est_wh
    else:
        W = float(physical.backboard_width_m)
        H = float(physical.backboard_height_m)

    if W <= 0.05 or H <= 0.05:
        return None, est_wh

    img_pts_l = np.asarray(det.corners_xy[:4], dtype=np.float64).reshape(4, 2)
    u_r_arr = stereo_match.u_right if (stereo_match is not None and stereo_match.n_matched >= 1) else None
    w_s_arr = (
        0.65 * (stereo_match.ncc ** 2)
        if (stereo_match is not None and stereo_match.n_matched >= 1)
        else None
    )
    b_val = float(baseline_m) if baseline_m is not None else 0.0

    # 3A. Gravity-constrained 4-DoF Stereo-PnP / Gravity-PnP
    basis = _gravity_horizontal_basis(gravity_opt) if (use_gravity and gravity_opt is not None) else None
    if basis is not None:
        e1, e2, u_up = basis
        # Initial depth estimate from pixel width (or stereo median if available)
        px_w = 0.5 * (
            float(np.linalg.norm(img_pts_l[1] - img_pts_l[0]))
            + float(np.linalg.norm(img_pts_l[2] - img_pts_l[3]))
        )
        px_h = 0.5 * (
            float(np.linalg.norm(img_pts_l[3] - img_pts_l[0]))
            + float(np.linalg.norm(img_pts_l[2] - img_pts_l[1]))
        )
        z_init = float(intrinsics.fx * W / max(px_w, 8.0))
        if stereo_match is not None and stereo_match.n_matched >= 2:
            z_st = float(np.nanmedian(stereo_match.depths_m))
            if not solver_cfg.use_physical_size_prior and min_d <= z_st <= max_d:
                z_init = z_st
        z_init = float(np.clip(z_init, max(min_d, 0.4), min(max_d, 14.0)))
        c_uv = img_pts_l.mean(axis=0)
        t_init = np.array(
            [
                (float(c_uv[0]) - intrinsics.cx) * z_init / intrinsics.fx,
                (float(c_uv[1]) - intrinsics.cy) * z_init / intrinsics.fy,
                z_init,
            ],
            dtype=np.float64,
        )

        # Multi-start over horizontal yaw to guarantee global minimum (prevents planar flip local min!)
        yaw_seeds = [-0.65, -0.25, 0.0, 0.25, 0.65]
        # Add rough stereo-implied yaw seed if left/right edges both have valid depths
        if stereo_match is not None and np.isfinite(stereo_match.depths_m[0]) and np.isfinite(stereo_match.depths_m[1]):
            dz_lr = float(stereo_match.depths_m[1] - stereo_match.depths_m[0])
            yaw_st = float(np.clip(math.asin(np.clip(dz_lr / max(W, 0.2), -0.95, 0.95)), -1.2, 1.2))
            yaw_seeds.append(yaw_st)

        best_sol: tuple[float, float, np.ndarray, float] | None = None
        for y0 in yaw_seeds:
            yaw_opt, t_opt, cost, left_rmse = _lm_gravity_stereo_pnp(
                img_pts_l, u_r_arr, w_s_arr, intrinsics, b_val, W, H, e1, e2, u_up, y0, t_init
            )
            if not (min_d <= t_opt[2] <= max_d):
                continue
            R_cand = _rotation_from_yaw(yaw_opt, e1, e2, u_up)
            # Outward normal (+X_b) must face toward camera (-t_opt)
            if float(np.dot(R_cand[:, 0], -t_opt)) <= 0.0:
                continue
            if best_sol is None or cost < best_sol[0]:
                best_sol = (cost, yaw_opt, t_opt, left_rmse)

        if best_sol is not None:
            _, best_yaw, best_tvec, err_px = best_sol
            R_opt_from_local = _rotation_from_yaw(best_yaw, e1, e2, u_up)
            z_root = -0.5 * H + (
                physical.effective_rim_height_m
                if solver_cfg.use_physical_size_prior
                else float(physical.hoop_offset_ratio) * H
            )
            rim_local = np.array([float(physical.rim_center_offset_m), 0.0, z_root], dtype=np.float64)
            rim_opt = R_opt_from_local @ rim_local + best_tvec
            pos_robot = optical_to_robot_point(rim_opt)
            quat_wxyz = rot_matrix_to_quat_wxyz(T_OPT_TO_ROBOT @ R_opt_from_local)

            # Project 3D rim graphics using the effective board height
            phys_eff = (
                physical
                if solver_cfg.use_physical_size_prior
                else PhysicalConfig(
                    backboard_width_m=W,
                    backboard_height_m=H,
                    rim_height_from_bottom_m=None,
                    hoop_offset_ratio=physical.hoop_offset_ratio,
                    rim_center_offset_m=physical.rim_center_offset_m,
                    rim_radius_m=physical.rim_radius_m,
                    ball_radius_m=physical.ball_radius_m,
                )
            )
            rim_2d, net_2d, bracket_2d, center_2d, axes_2d = _project_hoop_3d_graphics(
                R_opt_from_local, best_tvec, intrinsics, phys_eff
            )
            tag = "stereo_pnp_gravity" if (u_r_arr is not None) else "pnp_gravity"
            return (
                RigidBody3D(
                    id=int(det.track_id) if det.track_id is not None else body_id,
                    name=name,
                    valid=True,
                    position_m=pos_robot,
                    orientation_wxyz=quat_wxyz,
                    conf=float(det.conf),
                    solver_used=tag,
                    reproj_error_px=float(err_px),
                    rim_ring_2d_px=rim_2d,
                    net_ring_2d_px=net_2d,
                    bracket_2d_px=bracket_2d,
                    rim_center_2d_px=center_2d,
                    axes_2d_px=axes_2d,
                ),
                est_wh,
            )

    # 3B. Stereo 6-DoF PnP (no IMU gravity available, but right-eye stereo corners matched!)
    if u_r_arr is not None and w_s_arr is not None and b_val > 1e-4:
        obj_pts = np.array(
            [[-0.5 * W, 0.5 * H, 0.0], [0.5 * W, 0.5 * H, 0.0], [0.5 * W, -0.5 * H, 0.0], [-0.5 * W, -0.5 * H, 0.0]],
            dtype=np.float64,
        )
        try:
            n_sols, rvecs, tvecs, _ = cv2.solvePnPGeneric(
                obj_pts, img_pts_l, intrinsics.K, intrinsics.dist_array, flags=cv2.SOLVEPNP_IPPE
            )
        except cv2.error:
            n_sols, rvecs, tvecs = 0, [], []

        best_6: tuple[float, np.ndarray, np.ndarray, float] | None = None
        for idx in range(int(n_sols)):
            rv0 = np.asarray(rvecs[idx], dtype=np.float64).reshape(3)
            tv0 = np.asarray(tvecs[idx], dtype=np.float64).reshape(3)
            if not (np.all(np.isfinite(rv0)) and np.all(np.isfinite(tv0)) and min_d <= tv0[2] <= max_d):
                continue
            R0, _ = cv2.Rodrigues(rv0)
            if float(np.dot(R0[:, 2], -tv0)) <= 0.0 or float(-R0[1, 1]) < 0.25:
                continue
            rv_ref, tv_ref, cost, rmse = _lm_6dof_stereo_pnp(
                obj_pts, img_pts_l, u_r_arr, w_s_arr, intrinsics, b_val, rv0, tv0
            )
            if min_d <= tv_ref[2] <= max_d and (best_6 is None or cost < best_6[0]):
                best_6 = (cost, rv_ref, tv_ref, rmse)

        if best_6 is not None:
            _, best_rvec, best_tvec, err_px = best_6
            R_opt_from_pnp, _ = cv2.Rodrigues(best_rvec)
            R_opt_from_local = R_opt_from_pnp @ _M_LOCAL_TO_PNP
            z_root = -0.5 * H + (
                physical.effective_rim_height_m
                if solver_cfg.use_physical_size_prior
                else float(physical.hoop_offset_ratio) * H
            )
            rim_local = np.array([float(physical.rim_center_offset_m), 0.0, z_root], dtype=np.float64)
            rim_opt = R_opt_from_local @ rim_local + best_tvec
            pos_robot = optical_to_robot_point(rim_opt)
            quat_wxyz = rot_matrix_to_quat_wxyz(T_OPT_TO_ROBOT @ R_opt_from_local)
            rim_2d, net_2d, bracket_2d, center_2d, axes_2d = _project_hoop_3d_graphics(
                R_opt_from_local, best_tvec, intrinsics, physical
            )
            return (
                RigidBody3D(
                    id=int(det.track_id) if det.track_id is not None else body_id,
                    name=name,
                    valid=True,
                    position_m=pos_robot,
                    orientation_wxyz=quat_wxyz,
                    conf=float(det.conf),
                    solver_used="stereo_pnp",
                    reproj_error_px=float(err_px),
                    rim_ring_2d_px=rim_2d,
                    net_ring_2d_px=net_2d,
                    bracket_2d_px=bracket_2d,
                    rim_center_2d_px=center_2d,
                    axes_2d_px=axes_2d,
                ),
                est_wh,
            )

    # 3C. Plain monocular IPPE PnP fallback
    return solve_backboard_pnp(det, intrinsics, physical, solver_cfg, body_id=body_id, name=name), est_wh


def solve_ball_stereo(
    det: BallDetection,
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    intrinsics: CameraIntrinsics,
    baseline_m: float,
    physical: PhysicalConfig,
    solver_cfg: SolverConfig | None = None,
    *,
    marker_id: int = 101,
    name: str = "ball",
) -> Marker3D | None:
    """Fast sparse stereo epipolar ranging for a basketball (works even with ZED DEPTH_MODE.NONE)."""
    fh, fw = left_bgr.shape[:2]
    if right_bgr.shape[:2] != (fh, fw) or baseline_m <= 1e-4 or intrinsics.fx <= 1.0:
        return None

    cx_b, cy_b = float(det.center_xy[0]), float(det.center_xy[1])
    r_px = float(det.radius_px)
    if r_px < 4.0:
        return None

    min_d = solver_cfg.min_depth_m if solver_cfg is not None else 0.30
    max_d = solver_cfg.max_depth_m if solver_cfg is not None else 15.0
    use_size_prior = solver_cfg.use_physical_size_prior if solver_cfg is not None else True

    # Tight inner patch strictly inside the ball (avoids background texture bleed)
    pr = int(np.clip(round(0.55 * r_px), 5, 20))
    ui = int(round(cx_b))
    vi = int(round(cy_b))
    v_tol = 3
    if ui - pr < 0 or ui + pr + 1 > fw or vi - pr - v_tol < 0 or vi + pr + v_tol + 1 > fh:
        return None

    fx_b = float(intrinsics.fx) * float(baseline_m)
    d_min = max(1.0, fx_b / max(max_d, 1.0))
    d_max = fx_b / max(min_d, 0.25)

    # Use monocular size prior to narrow the epipolar search window when available (faster + rejects false peaks!)
    f_eff = math.sqrt(max(intrinsics.fx * intrinsics.fy, 1.0))
    z_mono: float | None = None
    if use_size_prior and physical.ball_radius_m > 0.02 and not det.occluded:
        z_mono = float(physical.ball_radius_m) * f_eff / max(r_px, 1.0)
        d_min = max(d_min, fx_b / min(max_d, z_mono * 2.2))
        d_max = min(d_max, fx_b / max(min_d, z_mono * 0.45))

    u_lo = max(pr, int(math.floor(cx_b - d_max)))
    u_hi = min(fw - pr - 1, int(math.ceil(cx_b - d_min)))
    if u_hi - u_lo < 4:
        return None

    patch = cv2.cvtColor(left_bgr[vi - pr : vi + pr + 1, ui - pr : ui + pr + 1], cv2.COLOR_BGR2GRAY)
    strip = cv2.cvtColor(
        right_bgr[vi - pr - v_tol : vi + pr + v_tol + 1, u_lo - pr : u_hi + pr + 1], cv2.COLOR_BGR2GRAY
    )
    if strip.shape[0] < patch.shape[0] or strip.shape[1] < patch.shape[1]:
        return None

    res = cv2.matchTemplate(strip, patch, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if max_val < 0.52:
        return None

    sub_x = _parabolic_subpixel_x(res[max_loc[1], :], int(max_loc[0]))
    u_r = float(u_lo) + sub_x + (cx_b - float(ui))
    disp = cx_b - u_r
    if disp < max(0.8, d_min * 0.85):
        return None

    z_surf = fx_b / disp
    if not (min_d <= z_surf <= max_d):
        return None

    pts_norm = cv2.undistortPoints(
        np.array([[[cx_b, cy_b]]], dtype=np.float64), intrinsics.K, intrinsics.dist_array
    ).reshape(2)
    ray = np.array([pts_norm[0], pts_norm[1], 1.0], dtype=np.float64)
    ray_unit = ray / float(np.linalg.norm(ray))
    dist_surf = z_surf / max(float(ray_unit[2]), 1e-6)

    if use_size_prior and physical.ball_radius_m > 0.01:
        radius_m = float(physical.ball_radius_m)
    else:
        sin_a = r_px / math.sqrt(f_eff * f_eff + r_px * r_px)
        radius_m = float(np.clip(dist_surf * sin_a / max(1.0 - sin_a, 0.05), 0.04, 0.25))

    dist_center = dist_surf + radius_m
    if not (min_d <= dist_center <= max_d):
        return None

    if det.occluded and use_size_prior and (solver_cfg is None or solver_cfg.occlusion_completion):
        ratio = radius_m / max(dist_center, radius_m + 1e-3)
        if 0.0 < ratio < 0.95:
            det.radius_px = f_eff * ratio / math.sqrt(1.0 - ratio * ratio)

    pos_opt = ray_unit * dist_center
    pos_robot = optical_to_robot_point(pos_opt)
    return Marker3D(
        id=int(det.track_id) if det.track_id is not None else marker_id,
        name=name,
        valid=True,
        position_m=pos_robot,
        radius_m=radius_m,
        conf=float(det.conf),
        occluded=bool(det.occluded),
        solver_used="stereo_ray",
        center_2d_px=det.center_xy.copy(),
    )
