"""Real-time webcam / ZED 2i / replay backboard & basketball 2D/3D detection (macOS / Linux)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from ..config import load_config, resolve_default_config_path
from ..geometry.pnp import draw_3d_overlays
from ..perception.ball import draw_ball_detections
from ..perception.hoop import describe_device, draw_detections
from ..pipeline import Scene3DPipeline, colorize_depth_m
from ..sources import OpenCVSource, create_camera_source
from ..sources.discovery import format_camera_list, list_cameras


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Real-time YOLO26 backboard & basketball 2D/3D detection (OpenCV / ZED 2i / Replay)."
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
        "--solver-mode",
        type=str,
        choices=("auto", "stereo_pnp", "pnp_only", "depth_only", "hybrid"),
        default=None,
        help="3D solver mode override (default from config: auto)",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Camera selection: 'auto', index, ZED serial/SVO2/stream, or video/replay path",
    )
    parser.add_argument(
        "--camera-name",
        type=str,
        default=None,
        help="Select OpenCV camera by case-insensitive name substring (e.g. 'FaceTime', 'USB')",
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
    parser.add_argument("--weights", type=str, default=None, help="Backboard YOLO26-Pose weights (.pt/.engine)")
    parser.add_argument("--ball-weights", type=str, default=None, help="Basketball YOLO26 weights (.pt/.engine)")
    parser.add_argument("--device", type=str, default=None, help="Device: 'auto', '0', 'mps', or 'cpu'")
    parser.add_argument("--conf", type=float, default=None, help="Backboard confidence threshold")
    parser.add_argument("--ball-conf", type=float, default=None, help="Basketball confidence threshold")
    parser.add_argument("--min-kpt-conf", type=float, default=None, help="Min backboard corner kpt conf")
    parser.add_argument("--imgsz", type=int, default=None, help="Inference image size")
    parser.add_argument("--offset-ratio", type=float, default=None, help="Backboard hoop upward offset ratio")
    parser.add_argument("--no-pnp", action="store_true", help="Disable monocular PnP solver")
    parser.add_argument("--no-depth", action="store_true", help="Disable depth-based 3D solver")
    parser.add_argument(
        "--no-size-prior",
        action="store_true",
        help="Disable physical board/ball size prior in depth mode (pure size-free depth)",
    )
    parser.add_argument("--no-smooth", action="store_true", help="Disable backboard smoothing")
    parser.add_argument("--no-ball-kalman", action="store_true", help="Disable basketball Kalman filters (2D & 3D)")
    parser.add_argument("--ball-gravity", type=float, default=None, help="Optional 2D gravity (px/s^2) for ball KF")
    parser.add_argument("--min-hits", type=int, default=None, help="Consecutive hits to confirm hoop track")
    parser.add_argument("--max-missed", type=int, default=None, help="Dropped frames tolerated before clearing track")
    parser.add_argument("--width", type=int, default=None, help="Requested camera width")
    parser.add_argument("--height", type=int, default=None, help="Requested camera height")
    parser.add_argument("--mirror", action="store_true", help="Horizontally mirror preview")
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
    if args.solver_mode is not None:
        cfg.solver.mode = args.solver_mode
    if args.no_pnp:
        cfg.solver.pnp_enabled = False
    if args.no_depth:
        cfg.solver.depth_enabled = False
    if args.no_size_prior:
        cfg.solver.use_physical_size_prior = False
    if args.no_smooth:
        cfg.tracking.hoop_smooth_enabled = False
        cfg.tracking.hoop_3d_smooth_enabled = False
    if args.no_ball_kalman:
        cfg.tracking.ball_kalman_enabled = False
        cfg.tracking.ball_3d_kalman_enabled = False
    if args.ball_gravity is not None:
        cfg.tracking.ball_gravity_px_s2 = args.ball_gravity
    if args.min_hits is not None:
        cfg.tracking.hoop_min_hits = args.min_hits
    if args.max_missed is not None:
        cfg.tracking.hoop_max_missed = args.max_missed

    pipeline = Scene3DPipeline(cfg)
    provider = create_camera_source(cfg.camera)
    provider.open()

    dev_label = describe_device(pipeline.active_device)
    print(f"[rimsight-live] config  : {cfg_path if cfg_path else '(built-in defaults)'}")
    print(
        f"[rimsight-live] mode    : {cfg.detection.mode} | solver={cfg.solver.mode} "
        f"(depth={'ON' if cfg.solver.depth_enabled else 'OFF'}, pnp={'ON' if cfg.solver.pnp_enabled else 'OFF'}, "
        f"size_prior={'ON' if cfg.solver.use_physical_size_prior else 'OFF'})"
    )
    print(
        f"[rimsight-live] board   : {cfg.physical.backboard_width_m:.2f}m x {cfg.physical.backboard_height_m:.2f}m "
        f"| rim_h={cfg.physical.effective_rim_height_m:.3f}m | rim_out={cfg.physical.rim_center_offset_m:.3f}m "
        f"| ball_R={cfg.physical.ball_radius_m:.3f}m"
    )
    if pipeline.hoop_detector is not None:
        print(f"[rimsight-live] hoop wt : {pipeline.hoop_detector.weights_path}")
    if pipeline.ball_detector is not None:
        print(f"[rimsight-live] ball wt : {pipeline.ball_detector.weights_path}")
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
    show_depth_pip = True
    paused = False
    smooth_fps = 0.0
    win_name = "RimSight 3D | q:quit +/-:off [/]:conf p:PnP d:depth t:smooth k:ball-KF c:cam m:mirror s:snap"

    if not args.no_show:
        print(
            "[rimsight-live] Controls: [q/ESC] quit | [+/-] offset | [[/]] conf | [p] PnP | "
            "[d] depth view | [t] hoop smooth | [k] ball KF | [c] switch cam | [m] mirror | [s] snap"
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

                cfg.physical.hoop_offset_ratio = offset_ratio
                if cfg.physical.rim_height_from_bottom_m is not None:
                    cfg.physical.rim_height_from_bottom_m = round(
                        offset_ratio * cfg.physical.backboard_height_m, 4
                    )

                scene = pipeline.process(rgbd, timestamp_mono=t0)

                vis = draw_detections(rgbd.color_bgr, scene.hoops_2d, copy=True)
                vis = draw_ball_detections(vis, scene.balls_2d, copy=False)
                if scene.rigid_bodies or scene.markers:
                    vis = draw_3d_overlays(vis, scene.rigid_bodies, scene.markers, copy=False)

                # Depth Picture-in-Picture preview (bottom-right) when depth map is available
                if show_depth_pip and rgbd.depth_m is not None:
                    h, w = vis.shape[:2]
                    pip_w = max(200, w // 4)
                    pip_h = max(120, int(round(pip_w * h / max(w, 1))))
                    depth_vis = colorize_depth_m(
                        rgbd.depth_m,
                        cfg.solver.min_depth_m,
                        min(cfg.solver.max_depth_m, 10.0),
                        colormap=cfg.solver.depth_colormap,
                    )
                    pip = cv2.resize(depth_vis, (pip_w, pip_h), interpolation=cv2.INTER_NEAREST)
                    y0, x0 = h - pip_h - 10, w - pip_w - 10
                    if y0 > 44 and x0 > 10:
                        vis[y0 : y0 + pip_h, x0 : x0 + pip_w] = pip
                        cv2.rectangle(vis, (x0, y0), (x0 + pip_w, y0 + pip_h), (0, 220, 255), 1)
                        cv2.putText(
                            vis, "DEPTH", (x0 + 6, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA
                        )

                dt = max(time.perf_counter() - t0, 1e-6)
                inst_fps = 1.0 / dt
                smooth_fps = inst_fps if smooth_fps == 0.0 else 0.85 * smooth_fps + 0.15 * inst_fps

                smooth_tag = "ON" if cfg.tracking.hoop_smooth_enabled else "RAW"
                kf_tag = "ON" if cfg.tracking.ball_kalman_enabled else "OFF"
                hud = (
                    f"FPS:{smooth_fps:4.1f} | {provider.ascii_label} | {scene.solver_mode} | "
                    f"H:{len(scene.hoops_2d)}({smooth_tag}) B:{len(scene.balls_2d)}(KF:{kf_tag}) | "
                    f"conf:{cfg.detection.hoop_conf:.2f}/{cfg.detection.ball_conf:.2f}"
                )
                cv2.rectangle(vis, (8, 8), (min(vis.shape[1] - 8, 1040), 38), (20, 20, 20), -1)
                cv2.putText(
                    vis, hud, (16, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 180), 2, cv2.LINE_AA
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

                if args.no_show and (scene.rigid_bodies or scene.markers):
                    parts = []
                    for rb in scene.rigid_bodies:
                        p3, q = rb.position_m, rb.orientation_wxyz
                        parts.append(
                            f"{rb.name}({rb.solver_used})=({p3[0]:+.2f},{p3[1]:+.2f},{p3[2]:+.2f})m "
                            f"q=({q[0]:+.2f},{q[1]:+.2f},{q[2]:+.2f},{q[3]:+.2f})"
                        )
                    for mk in scene.markers:
                        p3 = mk.position_m
                        parts.append(f"{mk.name}({mk.solver_used})=({p3[0]:+.2f},{p3[1]:+.2f},{p3[2]:+.2f})m")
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
                cfg.detection.hoop_conf = min(0.95, round(cfg.detection.hoop_conf + 0.05, 2))
                cfg.detection.ball_conf = min(0.95, round(cfg.detection.ball_conf + 0.05, 2))
            elif key == ord("["):
                cfg.detection.hoop_conf = max(0.10, round(cfg.detection.hoop_conf - 0.05, 2))
                cfg.detection.ball_conf = max(0.10, round(cfg.detection.ball_conf - 0.05, 2))
            elif key == ord("p"):
                cfg.solver.pnp_enabled = not cfg.solver.pnp_enabled
                print(f"[rimsight-live] PnP solver: {'ON' if cfg.solver.pnp_enabled else 'OFF'}")
            elif key == ord("d"):
                show_depth_pip = not show_depth_pip
                print(f"[rimsight-live] Depth PiP overlay: {'ON' if show_depth_pip else 'OFF'}")
            elif key == ord("t"):
                cfg.tracking.hoop_smooth_enabled = not cfg.tracking.hoop_smooth_enabled
                cfg.tracking.hoop_3d_smooth_enabled = cfg.tracking.hoop_smooth_enabled
                pipeline.sync_from_config()
                pipeline.hoop_tracker.reset()
                pipeline.rb_tracker.reset()
                print(f"[rimsight-live] Hoop smoothing: {'ON' if cfg.tracking.hoop_smooth_enabled else 'OFF'}")
            elif key == ord("k"):
                cfg.tracking.ball_kalman_enabled = not cfg.tracking.ball_kalman_enabled
                cfg.tracking.ball_3d_kalman_enabled = cfg.tracking.ball_kalman_enabled
                pipeline.sync_from_config()
                print(f"[rimsight-live] Ball Kalman (2D+3D): {'ON' if cfg.tracking.ball_kalman_enabled else 'OFF'}")
            elif key == ord("c") and isinstance(provider, OpenCVSource):
                next_cam = provider.switch_next_camera()
                if next_cam is not None:
                    pipeline.reset_trackers()
                    print(f"[rimsight-live] Switched camera -> {next_cam.label()}")
            elif key == ord("m"):
                cfg.camera.mirror = not cfg.camera.mirror
                pipeline.reset_trackers()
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
