"""Batch image/directory prediction CLI with annotated visualizations and JSON export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from ..perception.ball import BallDetector, draw_ball_detections
from ..perception.hoop import DEFAULT_OFFSET_RATIO, HoopDetector, describe_device, draw_detections

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _collect_images(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    if source.is_dir():
        return sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    raise FileNotFoundError(f"Source not found: {source}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run YOLO26 backboard & basketball inference on an image or directory of images."
    )
    parser.add_argument("--source", type=str, required=True, help="Image file or directory")
    parser.add_argument(
        "--mode",
        type=str,
        choices=("both", "hoop", "ball"),
        default="both",
        help="Detection target(s): 'both' (hoop + basketball), 'hoop' only, or 'ball' only (default: both)",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Path to fine-tuned backboard YOLO26-Pose weights (defaults to bundled hoop-yolo26s-pose.pt)",
    )
    parser.add_argument(
        "--ball-weights",
        type=str,
        default=None,
        help="Path to fine-tuned basketball YOLO26 weights (defaults to bundled ball-yolo26n.pt)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="runs/pose/predictions",
        help="Output directory for annotated images and predictions.json",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Inference device: 'auto' (CUDA -> MPS -> CPU), '0', 'mps', or 'cpu'",
    )
    parser.add_argument(
        "--offset-ratio",
        type=float,
        default=DEFAULT_OFFSET_RATIO,
        help="Upward offset ratio from bottom center toward top center (default: 0.20)",
    )
    parser.add_argument("--conf", type=float, default=0.45, help="Backboard confidence threshold")
    parser.add_argument("--ball-conf", type=float, default=0.35, help="Basketball confidence threshold")
    parser.add_argument(
        "--min-kpt-conf",
        type=float,
        default=0.40,
        help="Minimum corner keypoint confidence required to accept a backboard detection",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    hoop_detector = (
        HoopDetector(
            weights=args.weights,
            device=args.device,
            conf=args.conf,
            imgsz=args.imgsz,
            offset_ratio=args.offset_ratio,
            min_kpt_conf=args.min_kpt_conf,
        )
        if args.mode in ("both", "hoop")
        else None
    )
    ball_detector = (
        BallDetector(
            weights=args.ball_weights,
            device=args.device,
            conf=args.ball_conf,
            imgsz=args.imgsz,
        )
        if args.mode in ("both", "ball")
        else None
    )
    active_dev = hoop_detector.device if hoop_detector is not None else ball_detector.device  # type: ignore[union-attr]
    if hoop_detector is not None:
        print(f"[rimsight-predict] hoop wt : {hoop_detector.weights_path}")
    if ball_detector is not None:
        print(f"[rimsight-predict] ball wt : {ball_detector.weights_path}")
    print(f"[rimsight-predict] device  : {describe_device(active_dev)}")

    img_paths = _collect_images(Path(args.source))
    all_preds = []
    for img_path in img_paths:
        frame = cv2.imread(str(img_path))
        if frame is None:
            print(f"[rimsight-predict] Skipping unreadable image: {img_path}")
            continue
        hoops = hoop_detector.detect(frame) if hoop_detector is not None else []
        balls = ball_detector.detect(frame) if ball_detector is not None else []
        vis = draw_detections(frame, hoops, copy=True)
        vis = draw_ball_detections(vis, balls, copy=False)
        cv2.imwrite(str(out_dir / img_path.name), vis)
        all_preds.append(
            {
                "image": img_path.name,
                "detections": [d.to_dict() for d in hoops],
                "balls": [b.to_dict() for b in balls],
            }
        )

    json_path = out_dir / "predictions.json"
    with open(json_path, "w", encoding="utf-8") as fp:
        json.dump(all_preds, fp, indent=2, ensure_ascii=False)

    print(f"[rimsight-predict] Processed {len(all_preds)} image(s) -> {out_dir}")
    print(f"[rimsight-predict] JSON saved -> {json_path}")


if __name__ == "__main__":
    main()
