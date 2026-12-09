"""Real-time webcam / video / replay backboard & basketball 2D/3D detection (macOS / Linux)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from .ball import (
    BallDetection,
    BallDetector,
    BallKalmanConfig,
    BallKalmanTracker,
    draw_ball_detections,
)
from .camera import format_camera_list, list_cameras
from .config import load_config, resolve_default_config_path
from .detector import (
    HoopDetection,
    HoopDetector,
    describe_device,
    draw_detections,
)
from .geometry3d import (
    Marker3D,
    RigidBody3D,
    draw_3d_overlays,
    solve_backboard_pnp,
    solve_ball_monocular,
)
from .sources import OpenCVSource, create_camera_source
from .tracker import HoopTracker


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Real-time YOLO26 backboard & basketball 2D/3D PnP detection."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to editable YAML config (defaults to configs/rimsight.yaml if present)",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=("opencv", "zed", "replay"),
        default=None,
        help="CameraProvider backend override (default from config: opencv)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=("both", "hoop", "ball"),
        default=None,
        help="Detection target(s): 'both', 'hoop', or 'ball'",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Camera selection: 'auto', explicit index (e.g. '0'), or video/replay path",
    )
    parser.add_argument(
        "--camera-name",
        type=str,
        default=None,
        help="Select camera by case-insensitive name substring (e.g. 'FaceTime', 'USB')",
    )
    parser.add_argument(
        "--prefer",
        type=str,
        choices=("builtin", "external"),
        default=None,
        help="Auto-selection priority between built-in and external USB cameras",
    )
    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="List all detected cameras with index and type (builtin/external/continuity/virtual), then exit",
    )
    parser.add_argument("--weights", type=str, default=None, help="Backboard YOLO26-Pose weights path")
    parser.add_argument("--ball-weights", type=str, default=None, help="Basketball YOLO26 weights path")
    parser.add_argument("--device", type=str, default=None, help="Device: 'auto', '0', 'mps', or 'cpu'")
    parser.add_argument("--conf", type=float, default=None, help="Backboard confidence threshold")
    parser.add_argument("--ball-conf", type=float, default=None, help="Basketball confidence threshold")
    parser.add_argument("--min-kpt-conf", type=float, default=None, help="Min backboard corner kpt conf")
    parser.add_argument("--imgsz", type=int, default=None, help="Inference image size")
    parser.add_argument("--offset-ratio", type=float, default=None, help="Backboard hoop upward offset ratio")
    parser.add_argument("--no-pnp", action="store_true", help="Disable monocular 3D PnP / size estimation")
    parser.add_argument("--no-smooth", action="store_true", help="Disable backboard One-Euro smoothing")
    parser.add_argument("--no-ball-kalman", action="store_true", help="Disable basketball Kalman filter")
    parser.add_argument("--ball-gravity", type=float, default=None, help="Optional 2D gravity (px/s^2) for ball KF")
    parser.add_argument("--min-hits", type=int, default=None, help="Consecutive hits to confirm hoop track")
    parser.add_argument("--max-missed", type=int, default=None, help="Dropped frames tolerated before clearing track")
    parser.add_argument("--width", type=int, default=None, help="Requested webcam width")
    parser.add_argument("--height", type=int, default=None, help="Requested webcam height")
    parser.add_argument("--mirror", action="store_true", help="Horizontally mirror webcam preview")
    parser.add_argument("--save-video", type=str, default=None, help="Optional output video path")
    parser.add_argument("--no-show", action="store_true", help="Run headless without GUI window")
    args = parser.parse_args()

    if args.list_cameras:
        cams = list_cameras()
        print("[rimsight-live] Detected cameras:")
        print(format_camera_list(cams))
        return

    cfg_path = resolve_default_config_path(args.config)
    cfg = load_config(args.config)

    # Apply explicit CLI overrides cleanly on top of YAML config
    if args.backend is not None:
        cfg.camera.backend = args.backend
    if args.source is not None:
        cfg.camera.source = args.source
    if args.camera_name is not None:
        cfg.camera.camera_name = args.camera_name
    if args.prefer is not None:
        cfg.camera.prefer = args.prefer
    if args.width is not None:
        cfg.camera.width = args.width
    if args.height is not None:
        cfg.camera.height = args.height
    if args.mirror:
        cfg.camera.mirror = True

    if args.mode is not None:
        cfg.detection.mode = args.mode
    if args.weights is not None:
        cfg.detection.hoop_weights = args.weights
    if args.ball_weights is not None:
        cfg.detection.ball_weights = args.ball_weights
    if args.device is not None:
        cfg.detection.device = args.device
    if args.conf is not None:
        cfg.detection.hoop_conf = args.conf
    if args.ball_conf is not None:
        cfg.detection.ball_conf = args.ball_conf
    if args.min_kpt_conf is not None:
        cfg.detection.hoop_min_kpt_conf = args.min_kpt_conf
    if args.imgsz is not None:
        cfg.detection.imgsz = args.imgsz

    if args.offset_ratio is not None:
        cfg.physical.hoop_offset_ratio = args.offset_ratio
        cfg.physical.rim_height_from_bottom_m = None
    if args.no_pnp:
        cfg.solver.pnp_enabled = False
    if args.no_smooth:
        cfg.tracking.hoop_smooth_enabled = False
    if args.no_ball_kalman:
        cfg.tracking.ball_kalman_enabled = False
    if args.ball_gravity is not None:
        cfg.tracking.ball_gravity_px_s2 = args.ball_gravity
    if args.min_hits is not None:
        cfg.tracking.hoop_min_hits = args.min_hits
    if args.max_missed is not None:
        cfg.tracking.hoop_max_missed = args.max_missed

    hoop_detector: HoopDetector | None = None
    ball_detector: BallDetector | None = None
    active_device = cfg.detection.device

    if cfg.detection.mode in ("both", "hoop"):
        hoop_detector = HoopDetector(
            weights=cfg.detection.hoop_weights,
            device=cfg.detection.device,
            conf=cfg.detection.hoop_conf,
            imgsz=cfg.detection.imgsz,
            offset_ratio=cfg.physical.effective_hoop_offset_ratio,
            min_kpt_conf=cfg.detection.hoop_min_kpt_conf,
        )
        active_device = hoop_detector.device

    if cfg.detection.mode in ("both", "ball"):
        ball_detector = BallDetector(
            weights=cfg.detection.ball_weights,
            device=cfg.detection.device,
            conf=cfg.detection.ball_conf,
            imgsz=cfg.detection.imgsz,
            occlusion_completion=cfg.solver.occlusion_completion,
        )
        active_device = ball_detector.device

    hoop_tracker = HoopTracker(
        min_hits=cfg.tracking.hoop_min_hits,
        max_missed=cfg.tracking.hoop_max_missed,
    )
    ball_tracker = BallKalmanTracker(
        BallKalmanConfig(
            enabled=cfg.tracking.ball_kalman_enabled,
            min_hits=cfg.tracking.ball_min_hits,
            max_missed=cfg.tracking.ball_max_missed,
            process_noise_pos=cfg.tracking.ball_process_noise_pos,
            measurement_noise_pos=cfg.tracking.ball_measurement_noise_pos,
            gravity_px_s2=cfg.tracking.ball_gravity_px_s2,
            adaptive_accel_boost=cfg.tracking.ball_adaptive_accel_boost,
            occlusion_completion=cfg.solver.occlusion_completion,
        )
    )

    provider = create_camera_source(cfg.camera)
    provider.open()

    dev_label = describe_device(active_device)
    print(f"[rimsight-live] config  : {cfg_path if cfg_path else '(built-in defaults)'}")
    print(f"[rimsight-live] mode    : {cfg.detection.mode} | pnp={'ON' if cfg.solver.pnp_enabled else 'OFF'}")
    print(
        f"[rimsight-live] board   : {cfg.physical.backboard_width_m:.2f}m x {cfg.physical.backboard_height_m:.2f}m "
        f"| rim_h={cfg.physical.effective_rim_height_m:.3f}m | rim_out={cfg.physical.rim_center_offset_m:.3f}m "
        f"| ball_R={cfg.physical.ball_radius_m:.3f}m"
    )
    if hoop_detector is not None:
        print(f"[rimsight-live] hoop wt : {hoop_detector.weights_path}")
    if ball_detector is not None:
        print(f"[rimsight-live] ball wt : {ball_detector.weights_path}")
    print(f"[rimsight-live] device  : {dev_label}")
    print(f"[rimsight-live] source  : {provider.label}")
    if isinstance(provider, OpenCVSource) and provider.is_live and provider.all_cameras:
        print("[rimsight-live] cameras :")
        print(format_camera_list(provider.all_cameras))
        if provider.cam_info is not None and provider.cam_info.kind in ("continuity", "virtual"):
            print(
                f"[rimsight-live] warning : Selected a {provider.cam_info.kind} camera ({provider.cam_info.name}). "
                "Use --camera-name <name> or --source <index> to pick a different device."
            )

    writer = None
    offset_ratio = cfg.physical.effective_hoop_offset_ratio
    conf_thresh = cfg.detection.hoop_conf
    ball_conf_thresh = cfg.detection.ball_conf
    smooth_enabled = cfg.tracking.hoop_smooth_enabled
    pnp_enabled = cfg.solver.pnp_enabled
    paused = False
    smooth_fps = 0.0
    win_name = "RimSight 3D | q:quit +/-:off [/]:conf p:PnP t:smooth k:ball-KF c:cam m:mirror s:snap"

    if not args.no_show:
        print(
            "[rimsight-live] Controls: [q/ESC] quit | [+/-] offset | [[/]] conf | "
            "[p] 3D PnP | [t] hoop smooth | [k] ball KF | [c] switch camera | [m] mirror | [s] snapshot"
        )

    last_vis = None
    try:
        while True:
            if not paused:
                t0 = time.perf_counter()
                rgbd = provider.read()
                if rgbd is None:
                    if provider.is_live:
                        continue
                    break

                frame = rgbd.color_bgr
                cfg.physical.hoop_offset_ratio = offset_ratio
                if cfg.physical.rim_height_from_bottom_m is not None:
                    cfg.physical.rim_height_from_bottom_m = round(
                        offset_ratio * cfg.physical.backboard_height_m, 4
                    )

                hoop_dets: list[HoopDetection] = []
                if hoop_detector is not None:
                    raw_hoops = hoop_detector.detect(frame, conf=conf_thresh, offset_ratio=offset_ratio)
                    hoop_dets = (
                        hoop_tracker.update(raw_hoops, offset_ratio=offset_ratio, timestamp=t0)
                        if smooth_enabled
                        else raw_hoops
                    )

                ball_dets: list[BallDetection] = []
                if ball_detector is not None:
                    raw_balls = ball_detector.detect(frame, conf=ball_conf_thresh)
                    ball_dets = ball_tracker.update(
                        raw_balls, frame_shape=frame.shape[:2], timestamp=t0
                    )

                rigid_bodies: list[RigidBody3D] = []
                markers: list[Marker3D] = []
                if pnp_enabled:
                    for idx, hd in enumerate(hoop_dets):
                        rb = solve_backboard_pnp(
                            hd,
                            rgbd.intrinsics,
                            cfg.physical,
                            cfg.solver,
                            body_id=idx + 1,
                            name="basket" if idx == 0 else f"basket_{idx}",
                        )
                        if rb is not None:
                            rigid_bodies.append(rb)
                    for idx, bd in enumerate(ball_dets):
                        mk = solve_ball_monocular(
                            bd,
                            rgbd.intrinsics,
                            cfg.physical,
                            cfg.solver,
                            marker_id=101 + idx,
                            name="ball" if idx == 0 else f"ball_{idx}",
                        )
                        if mk is not None:
                            markers.append(mk)

                vis = draw_detections(frame, hoop_dets, copy=True)
                vis = draw_ball_detections(vis, ball_dets, copy=False)
                if pnp_enabled:
                    vis = draw_3d_overlays(vis, rigid_bodies, markers, copy=False)

                dt = max(time.perf_counter() - t0, 1e-6)
                inst_fps = 1.0 / dt
                smooth_fps = inst_fps if smooth_fps == 0.0 else 0.85 * smooth_fps + 0.15 * inst_fps

                smooth_tag = "ON" if smooth_enabled else "RAW"
                kf_tag = "ON" if ball_tracker.enabled else "OFF"
                pnp_tag = "3D" if pnp_enabled else "2D"
                hud = (
                    f"FPS:{smooth_fps:4.1f} | {provider.ascii_label} | {pnp_tag} | "
                    f"H:{len(hoop_dets)}({smooth_tag}) B:{len(ball_dets)}(KF:{kf_tag}) | "
                    f"conf:{conf_thresh:.2f}/{ball_conf_thresh:.2f} | off:{offset_ratio:.2f}"
                )
                cv2.rectangle(vis, (8, 8), (min(vis.shape[1] - 8, 1020), 38), (20, 20, 20), -1)
                cv2.putText(
                    vis,
                    hud,
                    (16, 29),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (0, 255, 180),
                    2,
                    cv2.LINE_AA,
                )
                last_vis = vis

                if args.save_video:
                    if writer is None:
                        out_path = Path(args.save_video)
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        h_in, w_in = vis.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(str(out_path), fourcc, provider.fps, (w_in, h_in))
                    writer.write(vis)

                if args.no_show and (rigid_bodies or markers or hoop_dets or ball_dets):
                    parts = []
                    for rb in rigid_bodies:
                        p3 = rb.position_m
                        q = rb.orientation_wxyz
                        parts.append(
                            f"{rb.name}=({p3[0]:+.2f},{p3[1]:+.2f},{p3[2]:+.2f})m q=({q[0]:+.2f},{q[1]:+.2f},{q[2]:+.2f},{q[3]:+.2f})"
                        )
                    for mk in markers:
                        p3 = mk.position_m
                        parts.append(f"{mk.name}=({p3[0]:+.2f},{p3[1]:+.2f},{p3[2]:+.2f})m")
                    if parts:
                        print(f"[rimsight-live] FPS={smooth_fps:.1f} | {' | '.join(parts)}")

            if args.no_show:
                continue

            if last_vis is not None:
                cv2.imshow(win_name, last_vis)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in (ord("+"), ord("=")):
                offset_ratio = min(0.80, round(offset_ratio + 0.02, 2))
            elif key in (ord("-"), ord("_")):
                offset_ratio = max(0.00, round(offset_ratio - 0.02, 2))
            elif key == ord("]"):
                conf_thresh = min(0.95, round(conf_thresh + 0.05, 2))
                ball_conf_thresh = min(0.95, round(ball_conf_thresh + 0.05, 2))
            elif key == ord("["):
                conf_thresh = max(0.10, round(conf_thresh - 0.05, 2))
                ball_conf_thresh = max(0.10, round(ball_conf_thresh - 0.05, 2))
            elif key == ord("p"):
                pnp_enabled = not pnp_enabled
                print(f"[rimsight-live] 3D PnP / monocular solver: {'ON' if pnp_enabled else 'OFF'}")
            elif key == ord("t"):
                smooth_enabled = not smooth_enabled
                hoop_tracker.reset()
                print(f"[rimsight-live] Hoop temporal smoothing: {'ON' if smooth_enabled else 'OFF (RAW)'}")
            elif key == ord("k"):
                ball_tracker.enabled = not ball_tracker.enabled
                print(f"[rimsight-live] Ball Kalman filter: {'ON' if ball_tracker.enabled else 'OFF (RAW)'}")
            elif key == ord("c") and isinstance(provider, OpenCVSource):
                next_cam = provider.switch_next_camera()
                if next_cam is not None:
                    hoop_tracker.reset()
                    ball_tracker.reset()
                    print(f"[rimsight-live] Switched camera -> {next_cam.label()}")
            elif key == ord("m"):
                cfg.camera.mirror = not cfg.camera.mirror
                hoop_tracker.reset()
                ball_tracker.reset()
            elif key == ord(" "):
                paused = not paused
            elif key == ord("s") and last_vis is not None:
                snap_dir = Path("snapshots")
                snap_dir.mkdir(exist_ok=True)
                snap_path = snap_dir / f"rimsight_{int(time.time())}.jpg"
                cv2.imwrite(str(snap_path), last_vis)
                print(f"[rimsight-live] Saved snapshot: {snap_path}")
    finally:
        provider.close()
        if writer is not None:
            writer.release()
        if not args.no_show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
