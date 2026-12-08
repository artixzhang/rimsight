"""Real-time webcam / video stream hoop & backboard pose detection (macOS / Linux / Windows)."""

from __future__ import annotations

import argparse
import platform
import time
from pathlib import Path

import cv2

from .detector import (
    DEFAULT_OFFSET_RATIO,
    HoopDetector,
    describe_device,
    draw_detections,
)


def _open_capture(source: str, width: int, height: int) -> cv2.VideoCapture:
    """Open a webcam index (with AVFoundation on macOS) or video file / RTSP URL."""
    is_camera_idx = source.isdigit()
    if is_camera_idx:
        idx = int(source)
        if platform.system() == "Darwin":
            cap = cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
            if not cap.isOpened():
                cap = cv2.VideoCapture(idx)
        else:
            cap = cv2.VideoCapture(idx)
        if width > 0:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height > 0:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        return cap
    return cv2.VideoCapture(source)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Real-time YOLO26-Pose backboard & hoop target detection on webcam or video."
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Camera index (e.g. '0', '1') or path/URL to video/RTSP stream (default: '0')",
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
    parser.add_argument("--conf", type=float, default=0.50, help="Detection confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument(
        "--offset-ratio",
        type=float,
        default=DEFAULT_OFFSET_RATIO,
        help="Initial upward offset ratio from backboard bottom center (adjustable live with +/-)",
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

    detector = HoopDetector(
        weights=args.weights,
        device=args.device,
        conf=args.conf,
        imgsz=args.imgsz,
        offset_ratio=args.offset_ratio,
    )
    dev_label = describe_device(detector.device)
    print(f"[rimsight-live] weights : {detector.weights_path}")
    print(f"[rimsight-live] device  : {dev_label}")
    print(f"[rimsight-live] source  : {args.source}")

    cap = _open_capture(args.source, args.width, args.height)
    if not cap.isOpened():
        hint = ""
        if platform.system() == "Darwin" and args.source.isdigit():
            hint = (
                "\nmacOS tip: Ensure Camera permission is enabled for Terminal / iTerm / IDE in "
                "System Settings -> Privacy & Security -> Camera, or try --source 1."
            )
        raise RuntimeError(f"Failed to open video source '{args.source}'.{hint}")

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
    mirror = args.mirror
    paused = False
    smooth_fps = 0.0
    win_name = "RimSight (YOLO26-Pose) | q:quit +/-:offset m:mirror s:snap space:pause"

    if not args.no_show:
        print("[rimsight-live] Controls: [q/ESC] quit | [+/-] adjust offset | [m] mirror | [s] snapshot | [space] pause")

    last_vis = None
    try:
        while True:
            if not paused:
                t0 = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    if args.source.isdigit():
                        continue
                    break

                if mirror:
                    frame = cv2.flip(frame, 1)

                dets = detector.detect(frame, offset_ratio=offset_ratio)
                vis = draw_detections(frame, dets)

                dt = max(time.perf_counter() - t0, 1e-6)
                inst_fps = 1.0 / dt
                smooth_fps = inst_fps if smooth_fps == 0.0 else 0.85 * smooth_fps + 0.15 * inst_fps

                hud = f"FPS: {smooth_fps:5.1f} | {dev_label} | offset: {offset_ratio:.2f} | hoops: {len(dets)}"
                cv2.rectangle(vis, (8, 8), (min(vis.shape[1] - 8, 640), 38), (20, 20, 20), -1)
                cv2.putText(
                    vis,
                    hud,
                    (16, 29),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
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
            elif key == ord("m"):
                mirror = not mirror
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
