"""Real-time webcam / video stream backboard & basketball detection (macOS / Linux)."""

from __future__ import annotations

import argparse
import platform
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
from .camera import (
    CameraInfo,
    format_camera_list,
    list_cameras,
    open_video_capture,
    rank_cameras,
    resolve_camera_source,
)
from .detector import (
    DEFAULT_OFFSET_RATIO,
    HoopDetection,
    HoopDetector,
    describe_device,
    draw_detections,
)
from .tracker import HoopTracker


def _ascii_hud_label(cam_info: CameraInfo | None, resolved_source: int | str) -> str:
    """Format an ASCII-safe camera name for OpenCV cv2.putText (which renders non-ASCII as '?')."""
    if cam_info is None:
        raw = str(resolved_source)
        cleaned = "".join(ch for ch in raw if 32 <= ord(ch) < 127).strip()
        return (cleaned or "video")[:20]
    cleaned = "".join(ch for ch in cam_info.name if 32 <= ord(ch) < 127).strip()
    cleaned = " ".join(cleaned.split())
    if cleaned:
        return f"{cleaned[:14]} #{cam_info.index}"
    return f"{cam_info.kind} #{cam_info.index}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Real-time YOLO26 backboard & basketball detection on webcam or video."
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=("both", "hoop", "ball"),
        default="both",
        help="Detection target(s): 'both' (hoop + basketball), 'hoop' only, or 'ball' only (default: both)",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="auto",
        help=(
            "Camera selection: 'auto' (prefers built-in/physical camera, skips iPhone Continuity & OBS), "
            "explicit index (e.g. '0', '1'), or video/RTSP path (default: 'auto')"
        ),
    )
    parser.add_argument(
        "--camera-name",
        type=str,
        default=None,
        help="Select camera by case-insensitive name substring (e.g. 'FaceTime', 'MacBook', 'USB')",
    )
    parser.add_argument(
        "--prefer",
        type=str,
        choices=("builtin", "external"),
        default="builtin",
        help="Auto-selection priority between built-in and external USB cameras (default: builtin)",
    )
    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="List all detected cameras with index and type (builtin/external/continuity/virtual), then exit",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Path to fine-tuned backboard YOLO26-Pose weights (defaults to bundled rimsight-yolo26s-pose.pt)",
    )
    parser.add_argument(
        "--ball-weights",
        type=str,
        default=None,
        help="Path to fine-tuned basketball YOLO26 weights (defaults to bundled rimsight-ball-yolo26n.pt)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Inference device: 'auto' (CUDA -> MPS -> CPU), '0', 'mps', or 'cpu'",
    )
    parser.add_argument("--conf", type=float, default=0.45, help="Backboard detection confidence threshold")
    parser.add_argument("--ball-conf", type=float, default=0.35, help="Basketball detection confidence threshold")
    parser.add_argument(
        "--min-kpt-conf",
        type=float,
        default=0.40,
        help="Minimum corner keypoint confidence required to accept a backboard detection",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument(
        "--offset-ratio",
        type=float,
        default=DEFAULT_OFFSET_RATIO,
        help="Initial upward offset ratio from backboard bottom center (adjustable live with +/-)",
    )
    parser.add_argument(
        "--no-smooth",
        action="store_true",
        help="Disable backboard One-Euro temporal smoothing",
    )
    parser.add_argument(
        "--no-ball-kalman",
        action="store_true",
        help="Disable basketball 2D Kalman filter tracking",
    )
    parser.add_argument(
        "--ball-gravity",
        type=float,
        default=0.0,
        help="Optional 2D downward gravity prior (px/s^2) for basketball Kalman filter (default: 0.0)",
    )
    parser.add_argument(
        "--min-hits",
        type=int,
        default=2,
        help="Consecutive frames required to confirm a target before displaying (default: 2)",
    )
    parser.add_argument(
        "--max-missed",
        type=int,
        default=5,
        help="Dropped frames tolerated before clearing a confirmed target (default: 5)",
    )
    parser.add_argument("--width", type=int, default=1280, help="Requested webcam width (0=default)")
    parser.add_argument("--height", type=int, default=720, help="Requested webcam height (0=default)")
    parser.add_argument("--mirror", action="store_true", help="Horizontally mirror webcam preview")
    parser.add_argument(
        "--save-video",
        type=str,
        default=None,
        help="Optional output video path (e.g. output.mp4) to record annotated stream",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Run without GUI window (useful on headless servers or robots)",
    )
    args = parser.parse_args()

    if args.list_cameras:
        cams = list_cameras()
        print("[rimsight-live] Detected cameras:")
        print(format_camera_list(cams))
        return

    resolved_source, cam_info, all_cameras = resolve_camera_source(
        args.source,
        camera_name=args.camera_name,
        prefer=args.prefer,
    )
    is_camera_stream = isinstance(resolved_source, int)

    hoop_detector: HoopDetector | None = None
    ball_detector: BallDetector | None = None
    active_device = args.device

    if args.mode in ("both", "hoop"):
        hoop_detector = HoopDetector(
            weights=args.weights,
            device=args.device,
            conf=args.conf,
            imgsz=args.imgsz,
            offset_ratio=args.offset_ratio,
            min_kpt_conf=args.min_kpt_conf,
        )
        active_device = hoop_detector.device

    if args.mode in ("both", "ball"):
        ball_detector = BallDetector(
            weights=args.ball_weights,
            device=args.device,
            conf=args.ball_conf,
            imgsz=args.imgsz,
        )
        active_device = ball_detector.device

    hoop_tracker = HoopTracker(min_hits=args.min_hits, max_missed=args.max_missed)
    ball_tracker = BallKalmanTracker(
        BallKalmanConfig(
            enabled=not args.no_ball_kalman,
            min_hits=args.min_hits,
            max_missed=max(args.max_missed, 6),
            gravity_px_s2=args.ball_gravity,
        )
    )

    dev_label = describe_device(active_device)
    cam_label = cam_info.label() if cam_info is not None else str(resolved_source)
    print(f"[rimsight-live] mode    : {args.mode}")
    if hoop_detector is not None:
        print(f"[rimsight-live] hoop wt : {hoop_detector.weights_path}")
    if ball_detector is not None:
        print(f"[rimsight-live] ball wt : {ball_detector.weights_path}")
    print(f"[rimsight-live] device  : {dev_label}")
    print(f"[rimsight-live] source  : {cam_label}")
    if is_camera_stream and all_cameras:
        print("[rimsight-live] cameras :")
        print(format_camera_list(all_cameras))
        if cam_info is not None and cam_info.kind in ("continuity", "virtual"):
            print(
                f"[rimsight-live] warning : Selected a {cam_info.kind} camera ({cam_info.name}). "
                "Use --camera-name <name> or --source <index> to pick a different device."
            )

    cap = open_video_capture(resolved_source, args.width, args.height)
    if not cap.isOpened():
        hint = ""
        if platform.system() == "Darwin" and is_camera_stream:
            hint = (
                "\nmacOS tip: Ensure Camera permission is enabled for Terminal / iTerm / IDE in "
                "System Settings -> Privacy & Security -> Camera.\n"
                "Run `uv run rimsight-live --list-cameras` to inspect available devices."
            )
        raise RuntimeError(f"Failed to open video source '{cam_label}'.{hint}")

    cycle_cameras: list[CameraInfo] = rank_cameras(all_cameras, prefer=args.prefer)
    if not cycle_cameras and all_cameras:
        cycle_cameras = list(all_cameras)

    writer = None
    if args.save_video:
        out_path = Path(args.save_video)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w_in = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h_in = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps_in, (w_in, h_in))

    offset_ratio = args.offset_ratio
    conf_thresh = args.conf
    ball_conf_thresh = args.ball_conf
    mirror = args.mirror
    smooth_enabled = not args.no_smooth
    paused = False
    smooth_fps = 0.0
    win_name = "RimSight (YOLO26) | q:quit +/-:off [/]:conf t:smooth k:ball-KF c:cam m:mirror s:snap"

    if not args.no_show:
        print(
            "[rimsight-live] Controls: [q/ESC] quit | [+/-] offset | [[/]] conf | "
            "[t] hoop smooth | [k] ball Kalman | [c] switch camera | [m] mirror | [s] snapshot | [space] pause"
        )

    last_vis = None
    try:
        while True:
            if not paused:
                t0 = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    if is_camera_stream:
                        continue
                    break

                if mirror:
                    frame = cv2.flip(frame, 1)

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

                vis = draw_detections(frame, hoop_dets, copy=True)
                vis = draw_ball_detections(vis, ball_dets, copy=False)

                dt = max(time.perf_counter() - t0, 1e-6)
                inst_fps = 1.0 / dt
                smooth_fps = inst_fps if smooth_fps == 0.0 else 0.85 * smooth_fps + 0.15 * inst_fps

                smooth_tag = "ON" if smooth_enabled else "RAW"
                kf_tag = "ON" if ball_tracker.enabled else "OFF"
                short_cam = _ascii_hud_label(cam_info, resolved_source)
                hud = (
                    f"FPS:{smooth_fps:4.1f} | {short_cam} | H:{len(hoop_dets)}({smooth_tag}) "
                    f"B:{len(ball_dets)}(KF:{kf_tag}) | conf:{conf_thresh:.2f}/{ball_conf_thresh:.2f} | off:{offset_ratio:.2f}"
                )
                cv2.rectangle(vis, (8, 8), (min(vis.shape[1] - 8, 980), 38), (20, 20, 20), -1)
                cv2.putText(
                    vis,
                    hud,
                    (16, 29),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (0, 255, 180),
                    2,
                    cv2.LINE_AA,
                )
                last_vis = vis

                if writer is not None:
                    writer.write(vis)

                if args.no_show and (hoop_dets or ball_dets):
                    parts = []
                    if hoop_dets:
                        parts.append(
                            "hoops="
                            + ", ".join(
                                f"({d.hoop_target[0]:.1f},{d.hoop_target[1]:.1f},c={d.conf:.2f})"
                                for d in hoop_dets
                            )
                        )
                    if ball_dets:
                        parts.append(
                            "balls="
                            + ", ".join(
                                f"({d.center_xy[0]:.1f},{d.center_xy[1]:.1f},r={d.radius_px:.1f},c={d.conf:.2f})"
                                for d in ball_dets
                            )
                        )
                    print(f"[rimsight-live] FPS={smooth_fps:.1f} {' | '.join(parts)}")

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
            elif key == ord("t"):
                smooth_enabled = not smooth_enabled
                hoop_tracker.reset()
                print(f"[rimsight-live] Hoop temporal smoothing: {'ON' if smooth_enabled else 'OFF (RAW)'}")
            elif key == ord("k"):
                ball_tracker.enabled = not ball_tracker.enabled
                print(f"[rimsight-live] Ball Kalman filter: {'ON' if ball_tracker.enabled else 'OFF (RAW)'}")
            elif key == ord("c") and is_camera_stream and len(cycle_cameras) > 1:
                cur_idx = next(
                    (i for i, c in enumerate(cycle_cameras) if c.index == resolved_source),
                    -1,
                )
                next_cam = cycle_cameras[(cur_idx + 1) % len(cycle_cameras)]
                new_cap = open_video_capture(next_cam.index, args.width, args.height)
                if new_cap.isOpened():
                    cap.release()
                    cap = new_cap
                    resolved_source = next_cam.index
                    cam_info = next_cam
                    hoop_tracker.reset()
                    ball_tracker.reset()
                    print(f"[rimsight-live] Switched camera -> {next_cam.label()}")
                else:
                    new_cap.release()
                    print(f"[rimsight-live] Failed to open {next_cam.label()}")
            elif key == ord("m"):
                mirror = not mirror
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
        cap.release()
        if writer is not None:
            writer.release()
        if not args.no_show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
