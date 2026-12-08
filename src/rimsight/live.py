"""Real-time webcam / video stream hoop & backboard pose detection (macOS / Linux / Windows)."""

from __future__ import annotations

import argparse
import platform
import time
from pathlib import Path

import cv2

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
        return f"{cleaned[:16]} #{cam_info.index}"
    return f"{cam_info.kind} #{cam_info.index}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Real-time YOLO26-Pose backboard & hoop target detection on webcam or video."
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
        help="Path to fine-tuned YOLO26-Pose weights (defaults to bundled rimsight-yolo26s-pose.pt)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Inference device: 'auto' (CUDA -> MPS -> CPU), '0', 'mps', or 'cpu'",
    )
    parser.add_argument("--conf", type=float, default=0.45, help="Detection confidence threshold")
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
        help="Disable multi-frame confirmation & One-Euro corner smoothing",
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

    detector = HoopDetector(
        weights=args.weights,
        device=args.device,
        conf=args.conf,
        imgsz=args.imgsz,
        offset_ratio=args.offset_ratio,
        min_kpt_conf=args.min_kpt_conf,
    )
    tracker = HoopTracker(min_hits=args.min_hits, max_missed=args.max_missed)

    dev_label = describe_device(detector.device)
    cam_label = cam_info.label() if cam_info is not None else str(resolved_source)
    print(f"[rimsight-live] weights : {detector.weights_path}")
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

    # Candidate physical cameras for live 'c' hotkey cycling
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
    mirror = args.mirror
    smooth_enabled = not args.no_smooth
    paused = False
    smooth_fps = 0.0
    win_name = "RimSight (YOLO26-Pose) | q:quit +/-:off [/]:conf t:smooth c:cam m:mirror s:snap"

    if not args.no_show:
        print(
            "[rimsight-live] Controls: [q/ESC] quit | [+/-] offset | [[/]] conf | "
            "[t] toggle smooth | [c] switch camera | [m] mirror | [s] snapshot | [space] pause"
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

                raw_dets = detector.detect(frame, conf=conf_thresh, offset_ratio=offset_ratio)
                dets = (
                    tracker.update(raw_dets, offset_ratio=offset_ratio, timestamp=t0)
                    if smooth_enabled
                    else raw_dets
                )
                vis = draw_detections(frame, dets)

                dt = max(time.perf_counter() - t0, 1e-6)
                inst_fps = 1.0 / dt
                smooth_fps = inst_fps if smooth_fps == 0.0 else 0.85 * smooth_fps + 0.15 * inst_fps

                smooth_tag = "ON" if smooth_enabled else "RAW"
                short_cam = _ascii_hud_label(cam_info, resolved_source)
                hud = (
                    f"FPS: {smooth_fps:4.1f} | {short_cam} | {smooth_tag} | "
                    f"conf: {conf_thresh:.2f} | off: {offset_ratio:.2f} | hoops: {len(dets)}"
                )
                cv2.rectangle(vis, (8, 8), (min(vis.shape[1] - 8, 840), 38), (20, 20, 20), -1)
                cv2.putText(
                    vis,
                    hud,
                    (16, 29),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 180),
                    2,
                    cv2.LINE_AA,
                )
                last_vis = vis

                if writer is not None:
                    writer.write(vis)

                if args.no_show and dets:
                    coords = [
                        f"({d.hoop_target[0]:.1f}, {d.hoop_target[1]:.1f}, conf={d.conf:.2f})"
                        for d in dets
                    ]
                    print(f"[rimsight-live] FPS={smooth_fps:.1f} targets={', '.join(coords)}")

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
            elif key == ord("["):
                conf_thresh = max(0.10, round(conf_thresh - 0.05, 2))
            elif key == ord("t"):
                smooth_enabled = not smooth_enabled
                tracker.reset()
                print(f"[rimsight-live] Temporal smoothing: {'ON' if smooth_enabled else 'OFF (RAW)'}")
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
                    tracker.reset()
                    print(f"[rimsight-live] Switched camera -> {next_cam.label()}")
                else:
                    new_cap.release()
                    print(f"[rimsight-live] Failed to open {next_cam.label()}")
            elif key == ord("m"):
                mirror = not mirror
                tracker.reset()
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
