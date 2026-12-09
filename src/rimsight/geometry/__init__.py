"""3D coordinate transforms, monocular PnP, RGB-D plane/ray solving, and 3D temporal trackers."""

from .depth import (
    solve_backboard_3d,
    solve_backboard_depth,
    solve_ball_3d,
    solve_ball_depth,
)
from .pnp import (
    IDENTITY_QUAT_WXYZ,
    T_OPT_TO_ROBOT,
    Marker3D,
    RigidBody3D,
    draw_3d_overlays,
    optical_to_robot_point,
    quat_wxyz_to_rot_matrix,
    robot_to_optical_point,
    rot_matrix_to_quat_wxyz,
    solve_backboard_pnp,
    solve_ball_monocular,
)
from .tracker3d import Ball3DKalmanConfig, Ball3DKalmanTracker, RigidBody3DTracker

__all__ = [
    "IDENTITY_QUAT_WXYZ",
    "T_OPT_TO_ROBOT",
    "Ball3DKalmanConfig",
    "Ball3DKalmanTracker",
    "Marker3D",
    "RigidBody3D",
    "RigidBody3DTracker",
    "draw_3d_overlays",
    "optical_to_robot_point",
    "quat_wxyz_to_rot_matrix",
    "robot_to_optical_point",
    "rot_matrix_to_quat_wxyz",
    "solve_backboard_3d",
    "solve_backboard_depth",
    "solve_backboard_pnp",
    "solve_ball_3d",
    "solve_ball_depth",
    "solve_ball_monocular",
]
