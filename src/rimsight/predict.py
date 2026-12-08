"""Batch image/directory prediction CLI with annotated visualizations and JSON export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from .detector import DEFAULT_OFFSET_RATIO, HoopDetector, describe_device, draw_detections

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _collect_images(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    if source.is_dir():
        return sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    raise FileNotFoundError(f"Source not found: {source}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run YOLO26-Pose inference on an image or directory of images."
    )
    parser.add_argument("--source", type=str, required=True, help="Image file or directory")
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Path to fine-tuned YOLO26-Pose weights (defaults to bundled rimsight-yolo26s-pose.pt)",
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
    parser.add_argument("--conf", type=float, default=0.45, help="Confidence threshold")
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

    detector = HoopDetector(
        weights=args.weights,
        device=args.device,
        conf=args.conf,
        imgsz=args.imgsz,
        offset_ratio=args.offset_ratio,
        min_kpt_conf=args.min_kpt_conf,
    )
    print(f"[rimsight-predict] weights : {detector.weights_path}")
    print(f"[rimsight-predict] device  : {describe_device(detector.device)}")

    img_paths = _collect_images(Path(args.source))
    all_preds = []
    for img_path in img_paths:
        frame = cv2.imread(str(img_path))
        if frame is None:
            print(f"[rimsight-predict] Skipping unreadable image: {img_path}")
            continue
        dets = detector.detect(frame)
        vis = draw_detections(frame, dets)
        cv2.imwrite(str(out_dir / img_path.name), vis)
        all_preds.append({"image": img_path.name, "detections": [d.to_dict() for d in dets]})

    json_path = out_dir / "predictions.json"
    with open(json_path, "w", encoding="utf-8") as fp:
        json.dump(all_preds, fp, indent=2, ensure_ascii=False)

    print(f"[rimsight-predict] Processed {len(all_preds)} image(s) -> {out_dir}")
    print(f"[rimsight-predict] JSON saved -> {json_path}")


if __name__ == "__main__":
    main()
