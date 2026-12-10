"""Depth-based and Hybrid (Depth + PnP) 3D solvers for backboards/hoops and basketballs.

Designed specifically for:
- Transparent glass/acrylic backboards: samples opaque outer frame border bands + rim mount
  with foreground cluster filtering + deterministic RANSAC plane fitting + SVD refinement.
- Size-free pure depth mode (`depth_only` or `use_physical_size_prior=False`): requires no
  configured backboard width/height or ball radius.
- High-speed >=50 Hz execution: sparse ROI unprojection (< 0.3 ms CPU), never builds full dense point clouds.
"""

from __future__ import annotations

import math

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
    optical_to_robot_point,
    quat_wxyz_to_rot_matrix,
    robot_to_optical_point,
    rot_matrix_to_quat_wxyz,
    solve_backboard_pnp,
    solve_ball_monocular,
)
from .stereo import solve_backboard_stereo_pnp, solve_ball_stereo


def _quat_slerp_wxyz(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Shortest-arc SLERP between two unit wxyz quaternions."""
    a = np.asarray(q0, dtype=np.float64)
    b = np.asarray(q1, dtype=np.float64)
    a = a / max(float(np.linalg.norm(a)), 1e-12)
    b = b / max(float(np.linalg.norm(b)), 1e-12)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.9995:
        out = (1.0 - t) * a + t * b
        out /= max(float(np.linalg.norm(out)), 1e-12)
        return out if out[0] >= 0.0 else -out
    theta_0 = math.acos(min(1.0, dot))
    sin_theta_0 = math.sin(theta_0)
    s0 = math.sin((1.0 - t) * theta_0) / sin_theta_0
    s1 = math.sin(t * theta_0) / sin_theta_0
    out = s0 * a + s1 * b
    out /= max(float(np.linalg.norm(out)), 1e-12)
    return out if out[0] >= 0.0 else -out


def _unproject_pixels(
    us: np.ndarray,
    vs: np.ndarray,
    zs: np.ndarray,
    intrinsics: CameraIntrinsics,
) -> np.ndarray:
    """Fast vectorized sparse unprojection to OpenCV optical 3D points (N, 3)."""
    x = (us - intrinsics.cx) * zs / intrinsics.fx
    y = (vs - intrinsics.cy) * zs / intrinsics.fy
    return np.stack([x, y, zs], axis=1)


def _sample_backboard_depth_points(
    corners_xy: np.ndarray,
    hoop_xy: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: CameraIntrinsics,
    min_d: float,
    max_d: float,
) -> np.ndarray:
    """Sample opaque outer frame bands + rim mount on a (possibly transparent) backboard."""
    fh, fw = depth_m.shape[:2]
    tl, tr, br, bl = corners_xy[:4]
    center = corners_xy[:4].mean(axis=0)

    # Sample along the 4 outer edges, inset slightly toward the frame interior
    edge_pairs = ((tl, tr), (tr, br), (br, bl), (bl, tl))
    sample_pts: list[np.ndarray] = []
    ts = np.linspace(0.04, 0.96, 26)
    insets = (0.015, 0.035, 0.060)

    for p0, p1 in edge_pairs:
        edge_pts = p0[None, :] + ts[:, None] * (p1 - p0)[None, :]
        to_center = center[None, :] - edge_pts
        for inset in insets:
            sample_pts.append(edge_pts + inset * to_center)

    # Also sample a tight grid around the opaque hoop mounting bracket / bottom center
    diag = float(np.linalg.norm(br - tl))
    rad = max(4.0, min(20.0, 0.045 * diag))
    gx = np.linspace(-rad, rad, 5)
    gy = np.linspace(-rad, rad, 5)
    xx, yy = np.meshgrid(gx, gy)
    mount_pts = hoop_xy[None, :] + np.stack([xx.ravel(), yy.ravel()], axis=1)
    sample_pts.append(mount_pts)

    uv = np.vstack(sample_pts)
    ui = np.round(uv[:, 0]).astype(np.int32)
    vi = np.round(uv[:, 1]).astype(np.int32)
    in_bounds = (ui >= 0) & (ui < fw) & (vi >= 0) & (vi < fh)
    ui, vi = ui[in_bounds], vi[in_bounds]
    if len(ui) == 0:
        return np.zeros((0, 3), dtype=np.float64)

    zs = depth_m[vi, ui].astype(np.float64)
    valid = np.isfinite(zs) & (zs >= min_d) & (zs <= max_d)
    ui, vi, zs = ui[valid], vi[valid], zs[valid]

    # Fallback: if sparse frame had too few valid pixels (e.g. opaque board at long range), add interior grid
    if len(zs) < 20:
        s = np.linspace(0.15, 0.85, 8)
        u_grid, v_grid = np.meshgrid(s, s)
        u_f = u_grid.ravel()
        v_f = v_grid.ravel()
        top_lerp = tl[None, :] + u_f[:, None] * (tr - tl)[None, :]
        bot_lerp = bl[None, :] + u_f[:, None] * (br - bl)[None, :]
        inter_uv = top_lerp + v_f[:, None] * (bot_lerp - top_lerp)
        i_u = np.round(inter_uv[:, 0]).astype(np.int32)
        i_v = np.round(inter_uv[:, 1]).astype(np.int32)
        ok = (i_u >= 0) & (i_u < fw) & (i_v >= 0) & (i_v < fh)
        i_u, i_v = i_u[ok], i_v[ok]
        i_z = depth_m[i_v, i_u].astype(np.float64)
        ok_z = np.isfinite(i_z) & (i_z >= min_d) & (i_z <= max_d)
        ui = np.concatenate([ui, i_u[ok_z]])
        vi = np.concatenate([vi, i_v[ok_z]])
        zs = np.concatenate([zs, i_z[ok_z]])

    if len(zs) < 12:
        return np.zeros((0, 3), dtype=np.float64)

    pts = _unproject_pixels(ui.astype(np.float64), vi.astype(np.float64), zs, intrinsics)

    # Foreground-biased cluster filter: reject walls/fences visible through transparent glass
    z_fg = float(np.percentile(pts[:, 2], 25))
    fg_mask = (pts[:, 2] >= z_fg - 0.35) & (pts[:, 2] <= z_fg + 0.90)
    fg_pts = pts[fg_mask]
    return fg_pts if len(fg_pts) >= 12 else pts


def _fit_plane_ransac_svd(
    pts: np.ndarray,
    *,
    inlier_thresh_m: float = 0.045,
    n_iters: int = 64,
) -> tuple[np.ndarray, np.ndarray, float, float] | None:
    """Deterministic RANSAC + SVD 3D plane fit returning (centroid, normal, inlier_ratio, rmse_m)."""
    n_pts = len(pts)
    if n_pts < 10:
        return None

    rng = np.random.default_rng(42)
    best_inliers: np.ndarray | None = None
    best_count = 0

    for _ in range(n_iters):
        idx = rng.choice(n_pts, size=3, replace=False)
        p0, p1, p2 = pts[idx[0]], pts[idx[1]], pts[idx[2]]
        n = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(n))
        if norm < 1e-5:
            continue
        n /= norm
        dists = np.abs((pts - p0) @ n)
        inliers = dists <= inlier_thresh_m
        cnt = int(inliers.sum())
        if cnt > best_count:
            best_count = cnt
            best_inliers = inliers

    if best_inliers is None or best_count < 8:
        return None

    inlier_pts = pts[best_inliers]
    centroid = inlier_pts.mean(axis=0)
    centered = inlier_pts - centroid
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    normal = vt[-1]
    normal /= max(float(np.linalg.norm(normal)), 1e-12)

    # Enforce outward normal facing the camera (-centroid)
    if float(np.dot(normal, -centroid)) < 0.0:
        normal = -normal

    residuals = np.abs(centered @ normal)
    rmse = float(np.sqrt(np.mean(residuals * residuals)))
    inlier_ratio = float(best_count) / float(n_pts)
    return centroid, normal, inlier_ratio, rmse


def _intersect_ray_plane(
    u: float,
    v: float,
    intrinsics: CameraIntrinsics,
    centroid: np.ndarray,
    normal: np.ndarray,
) -> np.ndarray | None:
    ray = np.array([(u - intrinsics.cx) / intrinsics.fx, (v - intrinsics.cy) / intrinsics.fy, 1.0], dtype=np.float64)
    denom = float(np.dot(normal, ray))
    if abs(denom) < 1e-6:
        return None
    lam = float(np.dot(normal, centroid)) / denom
    if lam <= 0.05:
        return None
    return lam * ray


def _project_rim_from_root(
    R_opt_from_local: np.ndarray,
    p_root_opt: np.ndarray,
    intrinsics: CameraIntrinsics,
    physical: PhysicalConfig,
    n_ring: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project 3D rim ring, net, mounting bracket, rim center & axes anchored at rim root on backboard."""
    d_rim = float(physical.rim_center_offset_m)
    r_rim = float(physical.rim_radius_m)

    def to_opt(pts_local: np.ndarray) -> np.ndarray:
        return (pts_local @ R_opt_from_local.T) + p_root_opt.reshape(1, 3)

    angles = np.linspace(0.0, 2.0 * math.pi, n_ring, endpoint=False)
    rim_local = np.stack(
        [d_rim + r_rim * np.cos(angles), r_rim * np.sin(angles), np.zeros_like(angles)],
        axis=1,
    )

    net_r = 0.62 * r_rim
    net_drop = min(0.40, 1.65 * r_rim)
    net_local = np.stack(
        [d_rim + net_r * np.cos(angles), net_r * np.sin(angles), np.full_like(angles, -net_drop)],
        axis=1,
    )

    back_x = max(0.0, d_rim - r_rim)
    bw_bar = 0.25 * r_rim
    bracket_local = np.array(
        [[0.0, -bw_bar, 0.0], [back_x, -bw_bar, 0.0], [0.0, bw_bar, 0.0], [back_x, bw_bar, 0.0]],
        dtype=np.float64,
    )

    rim_center_local = np.array([[d_rim, 0.0, 0.0]], dtype=np.float64)
    axis_len = 0.28
    axes_local = np.array(
        [
            [d_rim, 0.0, 0.0],
            [d_rim + axis_len, 0.0, 0.0],
            [d_rim, axis_len, 0.0],
            [d_rim, 0.0, axis_len],
        ],
        dtype=np.float64,
    )

    return (
        intrinsics.project_optical(to_opt(rim_local)),
        intrinsics.project_optical(to_opt(net_local)),
        intrinsics.project_optical(to_opt(bracket_local)).reshape(2, 2, 2),
        intrinsics.project_optical(to_opt(rim_center_local))[0],
        intrinsics.project_optical(to_opt(axes_local)),
    )


def solve_backboard_depth(
    det: HoopDetection,
    depth_m: np.ndarray,
    intrinsics: CameraIntrinsics,
    physical: PhysicalConfig,
    solver_cfg: SolverConfig | None = None,
    *,
    body_id: int = 1,
    name: str = "basket",
) -> tuple[RigidBody3D | None, float]:
    """Pure-depth 6-DoF hoop solver (no dependency on backboard width/height config).

    Returns `(RigidBody3D | None, inlier_ratio)`.
    """
    min_d = solver_cfg.min_depth_m if solver_cfg is not None else 0.35
    max_d = solver_cfg.max_depth_m if solver_cfg is not None else 15.0

    pts = _sample_backboard_depth_points(
        det.corners_xy, det.hoop_target_geom_xy, depth_m, intrinsics, min_d, max_d
    )
    fit = _fit_plane_ransac_svd(pts)
    if fit is None:
        return None, 0.0

    centroid, n_opt, inlier_ratio, _rmse = fit
    if centroid[2] < min_d or centroid[2] > max_d:
        return None, 0.0

    # Intersect 4 corners & hoop root pixel onto the fitted 3D backboard plane
    corners_3d = []
    for u, v in det.corners_xy[:4]:
        p3 = _intersect_ray_plane(float(u), float(v), intrinsics, centroid, n_opt)
        if p3 is None or not (min_d <= p3[2] <= max_d):
            return None, 0.0
        corners_3d.append(p3)
    tl_3d, tr_3d, br_3d, bl_3d = corners_3d

    p_root_opt = _intersect_ray_plane(
        float(det.hoop_target_geom_xy[0]),
        float(det.hoop_target_geom_xy[1]),
        intrinsics,
        centroid,
        n_opt,
    )
    if p_root_opt is None:
        return None, 0.0

    # Build orthonormal right-handed local axes (+X_b normal, +Y_b horiz TL->TR, +Z_b up)
    x_b = n_opt / max(float(np.linalg.norm(n_opt)), 1e-12)
    y_raw = 0.5 * ((tr_3d - tl_3d) + (br_3d - bl_3d))
    y_proj = y_raw - float(np.dot(y_raw, x_b)) * x_b
    y_norm = float(np.linalg.norm(y_proj))
    if y_norm < 1e-5:
        return None, 0.0
    y_b = y_proj / y_norm
    z_b = np.cross(x_b, y_b)
    z_b /= max(float(np.linalg.norm(z_b)), 1e-12)
    # Verify +Z_b points upward (optical -Y is up)
    if float(-z_b[1]) < 0.25:
        return None, 0.0

    R_opt_from_local = np.column_stack([x_b, y_b, z_b])
    p_rim_opt = p_root_opt + float(physical.rim_center_offset_m) * x_b

    pos_robot = optical_to_robot_point(p_rim_opt)
    R_robot_from_local = T_OPT_TO_ROBOT @ R_opt_from_local
    quat_wxyz = rot_matrix_to_quat_wxyz(R_robot_from_local)

    rim_2d, net_2d, bracket_2d, center_2d, axes_2d = _project_rim_from_root(
        R_opt_from_local, p_root_opt, intrinsics, physical
    )

    rb = RigidBody3D(
        id=int(det.track_id) if det.track_id is not None else body_id,
        name=name,
        valid=True,
        position_m=pos_robot,
        orientation_wxyz=quat_wxyz,
        conf=float(det.conf),
        solver_used="depth_ransac",
        rim_ring_2d_px=rim_2d,
        net_ring_2d_px=net_2d,
        bracket_2d_px=bracket_2d,
        rim_center_2d_px=center_2d,
        axes_2d_px=axes_2d,
    )
    return rb, inlier_ratio


def solve_backboard_3d(
    det: HoopDetection,
    depth_m: np.ndarray | None,
    intrinsics: CameraIntrinsics,
    physical: PhysicalConfig,
    solver_cfg: SolverConfig,
    *,
    left_bgr: np.ndarray | None = None,
    right_bgr: np.ndarray | None = None,
    baseline_m: float | None = None,
    gravity_opt: np.ndarray | None = None,
    size_override_wh: tuple[float, float] | None = None,
    out_meta: dict[str, object] | None = None,
    body_id: int = 1,
    name: str = "basket",
) -> RigidBody3D | None:
    """Unified backboard 3D solver routing across auto / stereo_pnp / pnp_only / depth_only / hybrid modes."""
    mode = (solver_cfg.mode or "auto").strip().lower()
    has_depth = depth_m is not None and solver_cfg.depth_enabled
    has_stereo = (
        bool(solver_cfg.use_stereo_matching)
        and left_bgr is not None
        and right_bgr is not None
        and baseline_m is not None
        and baseline_m > 1e-4
    )
    has_gravity = bool(solver_cfg.use_imu_gravity) and gravity_opt is not None

    if mode == "auto":
        if solver_cfg.pnp_enabled and (has_stereo or has_gravity) and (
            solver_cfg.use_physical_size_prior or has_stereo or size_override_wh is not None
        ):
            # Prefer transparent-glass-safe Stereo/Gravity PnP whenever IMU or stereo right eye is present
            mode = "stereo_pnp"
        elif has_depth:
            mode = "hybrid" if (solver_cfg.pnp_enabled and solver_cfg.use_physical_size_prior) else "depth_only"
        elif solver_cfg.pnp_enabled:
            mode = "pnp_only"
        else:
            return None

    if mode == "stereo_pnp":
        if not solver_cfg.pnp_enabled:
            return None
        rb_st, est_wh = solve_backboard_stereo_pnp(
            det,
            intrinsics,
            physical,
            solver_cfg,
            left_bgr=left_bgr,
            right_bgr=right_bgr,
            baseline_m=baseline_m,
            gravity_opt=gravity_opt,
            size_override_wh=size_override_wh,
            body_id=body_id,
            name=name,
        )
        if out_meta is not None and est_wh is not None:
            out_meta["estimated_board_wh"] = est_wh
        return rb_st

    if mode == "pnp_only":
        if has_gravity:
            rb_g, _ = solve_backboard_stereo_pnp(
                det,
                intrinsics,
                physical,
                solver_cfg,
                left_bgr=None,
                right_bgr=None,
                baseline_m=None,
                gravity_opt=gravity_opt,
                body_id=body_id,
                name=name,
            )
            return rb_g
        return solve_backboard_pnp(det, intrinsics, physical, solver_cfg, body_id=body_id, name=name)

    if mode == "depth_only":
        if depth_m is None:
            return None
        rb_depth, _ = solve_backboard_depth(
            det, depth_m, intrinsics, physical, solver_cfg, body_id=body_id, name=name
        )
        return rb_depth

    # Hybrid mode: fuse Depth RANSAC + (Stereo/Gravity) PnP with transparent-glass see-through guard
    rb_pnp: RigidBody3D | None = None
    if solver_cfg.pnp_enabled:
        if has_gravity or has_stereo:
            rb_pnp, est_wh = solve_backboard_stereo_pnp(
                det,
                intrinsics,
                physical,
                solver_cfg,
                left_bgr=left_bgr,
                right_bgr=right_bgr,
                baseline_m=baseline_m,
                gravity_opt=gravity_opt,
                size_override_wh=size_override_wh,
                body_id=body_id,
                name=name,
            )
            if out_meta is not None and est_wh is not None:
                out_meta["estimated_board_wh"] = est_wh
        else:
            rb_pnp = solve_backboard_pnp(det, intrinsics, physical, solver_cfg, body_id=body_id, name=name)
    rb_depth, inlier_ratio = (
        solve_backboard_depth(det, depth_m, intrinsics, physical, solver_cfg, body_id=body_id, name=name)
        if depth_m is not None
        else (None, 0.0)
    )

    if rb_depth is None:
        return rb_pnp
    if rb_pnp is None:
        return rb_depth

    # Guard against stereo see-through to a distant background wall behind transparent glass
    z_depth = float(rb_depth.position_m[0])
    z_pnp = float(rb_pnp.position_m[0])
    disagreement = abs(z_depth - z_pnp)
    if disagreement > max(0.55, 0.25 * z_pnp):
        # Depth likely locked onto background wall/fence; prefer PnP when size prior is trusted
        if solver_cfg.use_physical_size_prior and z_depth > z_pnp:
            rb_pnp.solver_used = "hybrid_pnp_guard"
            return rb_pnp

    # Consistent depth + PnP: fuse depth translation (scale truth) with PnP-stabilized orientation
    w_depth_pos = float(np.clip(0.55 + 0.30 * inlier_ratio, 0.55, 0.85))
    w_depth_rot = float(np.clip(0.35 + 0.35 * inlier_ratio, 0.35, 0.70))

    fused_pos = w_depth_pos * rb_depth.position_m + (1.0 - w_depth_pos) * rb_pnp.position_m
    fused_quat = _quat_slerp_wxyz(rb_pnp.orientation_wxyz, rb_depth.orientation_wxyz, w_depth_rot)

    # Re-project 3D rim graphic from the fused pose
    R_robot = quat_wxyz_to_rot_matrix(fused_quat)
    R_opt = T_OPT_TO_ROBOT.T @ R_robot
    rim_opt = robot_to_optical_point(fused_pos)
    p_root_opt = rim_opt - float(physical.rim_center_offset_m) * R_opt[:, 0]
    rim_2d, net_2d, bracket_2d, center_2d, axes_2d = _project_rim_from_root(
        R_opt, p_root_opt, intrinsics, physical
    )

    return RigidBody3D(
        id=rb_depth.id,
        name=name,
        valid=True,
        position_m=fused_pos,
        orientation_wxyz=fused_quat,
        conf=rb_depth.conf,
        solver_used="hybrid",
        reproj_error_px=rb_pnp.reproj_error_px,
        rim_ring_2d_px=rim_2d,
        net_ring_2d_px=net_2d,
        bracket_2d_px=bracket_2d,
        rim_center_2d_px=center_2d,
        axes_2d_px=axes_2d,
    )


def solve_ball_depth(
    det: BallDetection,
    depth_m: np.ndarray,
    intrinsics: CameraIntrinsics,
    physical: PhysicalConfig,
    solver_cfg: SolverConfig | None = None,
    *,
    marker_id: int = 101,
    name: str = "ball",
) -> Marker3D | None:
    """Estimate 3-DoF basketball center in robot Z-up frame using inner-core surface depth + ray radius offset."""
    fh, fw = depth_m.shape[:2]
    cx, cy = float(det.center_xy[0]), float(det.center_xy[1])
    r_px = float(det.radius_px)
    if r_px < 3.0:
        return None

    min_d = solver_cfg.min_depth_m if solver_cfg is not None else 0.25
    max_d = solver_cfg.max_depth_m if solver_cfg is not None else 15.0
    use_size_prior = solver_cfg.use_physical_size_prior if solver_cfg is not None else True

    # Sample ONLY inner 45% core of circle to avoid background depth bleed at edges
    core_r = max(2.0, 0.45 * r_px)
    x1 = max(0, int(math.floor(cx - core_r)))
    y1 = max(0, int(math.floor(cy - core_r)))
    x2 = min(fw, int(math.ceil(cx + core_r)) + 1)
    y2 = min(fh, int(math.ceil(cy + core_r)) + 1)
    if x2 <= x1 or y2 <= y1:
        return None

    patch = depth_m[y1:y2, x1:x2].astype(np.float64)
    yy, xx = np.mgrid[y1:y2, x1:x2]
    inside = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (core_r * core_r)
    vals = patch[inside]
    vals = vals[np.isfinite(vals) & (vals >= min_d) & (vals <= max_d)]
    if len(vals) < 3:
        return None

    # 30th percentile favors the protruding front surface of the sphere & rejects any edge background bleed
    z_surf = float(np.percentile(vals, 30))

    pts_norm = cv2.undistortPoints(
        np.array([[[cx, cy]]], dtype=np.float64), intrinsics.K, intrinsics.dist_array
    ).reshape(2)
    ray = np.array([pts_norm[0], pts_norm[1], 1.0], dtype=np.float64)
    ray_unit = ray / float(np.linalg.norm(ray))

    # Surface 3D point along viewing ray where optical Z = z_surf
    dist_surf = z_surf / max(float(ray_unit[2]), 1e-6)
    f_eff = math.sqrt(max(intrinsics.fx * intrinsics.fy, 1.0))

    if use_size_prior and physical.ball_radius_m > 0.01:
        radius_m = float(physical.ball_radius_m)
    else:
        # Size-free estimation directly from measured surface depth & pixel radius:
        # sin(alpha) = R / (d_surf + R) => R = d_surf * sin(alpha) / (1 - sin(alpha))
        sin_a = r_px / math.sqrt(f_eff * f_eff + r_px * r_px)
        radius_m = float(np.clip(dist_surf * sin_a / max(1.0 - sin_a, 0.05), 0.04, 0.25))

    dist_center = dist_surf + radius_m
    if not (min_d <= dist_center <= max_d):
        return None

    pos_opt = ray_unit * dist_center
    pos_robot = optical_to_robot_point(pos_opt)

    # When occluded & physical size prior is enabled, update completed 2D radius from true 3D depth!
    if det.occluded and use_size_prior and (solver_cfg is None or solver_cfg.occlusion_completion):
        ratio = radius_m / max(dist_center, radius_m + 1e-3)
        if 0.0 < ratio < 0.95:
            det.radius_px = f_eff * ratio / math.sqrt(1.0 - ratio * ratio)

    return Marker3D(
        id=int(det.track_id) if det.track_id is not None else marker_id,
        name=name,
        valid=True,
        position_m=pos_robot,
        radius_m=radius_m,
        conf=float(det.conf),
        occluded=bool(det.occluded),
        solver_used="depth_ray",
        center_2d_px=det.center_xy.copy(),
    )


def solve_ball_3d(
    det: BallDetection,
    depth_m: np.ndarray | None,
    intrinsics: CameraIntrinsics,
    physical: PhysicalConfig,
    solver_cfg: SolverConfig,
    *,
    left_bgr: np.ndarray | None = None,
    right_bgr: np.ndarray | None = None,
    baseline_m: float | None = None,
    marker_id: int = 101,
    name: str = "ball",
) -> Marker3D | None:
    """Unified basketball 3D solver routing across auto / stereo_pnp / depth_only / pnp_only / hybrid modes."""
    mode = (solver_cfg.mode or "auto").strip().lower()
    has_depth = depth_m is not None and solver_cfg.depth_enabled
    has_stereo = (
        bool(solver_cfg.use_stereo_matching)
        and left_bgr is not None
        and right_bgr is not None
        and baseline_m is not None
        and baseline_m > 1e-4
    )

    if mode == "pnp_only":
        if not solver_cfg.pnp_enabled:
            return None
        return solve_ball_monocular(det, intrinsics, physical, solver_cfg, marker_id=marker_id, name=name)

    # In stereo_pnp mode (or when ZED DEPTH_MODE.NONE disables depth), prefer sparse stereo epipolar ranging
    if mode == "stereo_pnp" or (not has_depth and has_stereo):
        if has_stereo and left_bgr is not None and right_bgr is not None and baseline_m is not None:
            mk_st = solve_ball_stereo(
                det, left_bgr, right_bgr, intrinsics, baseline_m, physical, solver_cfg, marker_id=marker_id, name=name
            )
            if mk_st is not None:
                return mk_st
        if solver_cfg.pnp_enabled and solver_cfg.use_physical_size_prior:
            mk_mono = solve_ball_monocular(det, intrinsics, physical, solver_cfg, marker_id=marker_id, name=name)
            if mk_mono is not None and has_stereo:
                mk_mono.solver_used = "monocular_fallback"
            return mk_mono
        return None

    if not has_depth:
        if not solver_cfg.pnp_enabled:
            return None
        return solve_ball_monocular(det, intrinsics, physical, solver_cfg, marker_id=marker_id, name=name)

    mk_depth = solve_ball_depth(det, depth_m, intrinsics, physical, solver_cfg, marker_id=marker_id, name=name)
    if mode == "depth_only":
        return mk_depth

    # auto / hybrid: depth primary -> sparse stereo fallback -> monocular size fallback
    if mk_depth is not None:
        return mk_depth
    if has_stereo and left_bgr is not None and right_bgr is not None and baseline_m is not None:
        mk_st = solve_ball_stereo(
            det, left_bgr, right_bgr, intrinsics, baseline_m, physical, solver_cfg, marker_id=marker_id, name=name
        )
        if mk_st is not None:
            return mk_st
    if solver_cfg.pnp_enabled and solver_cfg.use_physical_size_prior:
        mk_mono = solve_ball_monocular(det, intrinsics, physical, solver_cfg, marker_id=marker_id, name=name)
        if mk_mono is not None:
            mk_mono.solver_used = "monocular_fallback"
        return mk_mono
    return None
