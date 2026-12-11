"""Fine-tune lightweight YOLO26n/s for real-time basketball detection (>=50 Hz target)."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

from ..perception.hoop import describe_device, select_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO26 for basketball detection.")
    parser.add_argument(
        "--model",
        type=str,
        default="yolo26n.pt",
        help="Pretrained YOLO26 detection model name or path (default: yolo26n.pt for >=50Hz)",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="datasets/ball_det/data.yaml",
        help="Path to basketball detection data.yaml",
    )
    parser.add_argument("--epochs", type=int, default=90, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--batch", type=int, default=32, help="Batch size")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Training device: 'auto' (CUDA -> MPS -> CPU), '0', 'mps', or 'cpu'",
    )
    parser.add_argument("--lr0", type=float, default=1e-3, help="Initial learning rate")
    parser.add_argument("--patience", type=int, default=25, help="Early stopping patience")
    parser.add_argument(
        "--hsv-h",
        type=float,
        default=0.015,
        help="Hue jitter fraction (tightened to 0.015 so orange balls don't drift into yellow/skin-tone)",
    )
    parser.add_argument(
        "--hsv-s",
        type=float,
        default=0.52,
        help="Saturation jitter fraction (0.52 preserves muted indoor/outdoor orange balls while curbing skin-tone FPs)",
    )
    parser.add_argument("--hsv-v", type=float, default=0.52, help="Value/brightness jitter fraction")
    parser.add_argument("--scale", type=float, default=0.65, help="Random scale gain (0.65 preserves distant small balls)")
    parser.add_argument("--close-mosaic", type=int, default=15, help="Disable mosaic for final N epochs")
    parser.add_argument("--project", type=str, default="runs/detect", help="Output project directory")
    parser.add_argument("--name", type=str, default="rimsight_ball_yolo26n", help="Run name")
    args = parser.parse_args()

    device = select_device(args.device)
    print(f"[rimsight-train-ball] model  : {args.model}")
    print(f"[rimsight-train-ball] data   : {args.data}")
    print(f"[rimsight-train-ball] device : {describe_device(device)}")

    model = YOLO(args.model)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        optimizer="AdamW",
        lr0=args.lr0,
        lrf=0.01,
        cos_lr=True,
        warmup_epochs=3.0,
        patience=args.patience,
        fliplr=0.5,
        flipud=0.0,
        degrees=15.0,
        translate=0.15,
        scale=args.scale,
        shear=2.0,
        hsv_h=args.hsv_h,
        hsv_s=args.hsv_s,
        hsv_v=args.hsv_v,
        erasing=0.15,
        mosaic=0.75,
        close_mosaic=args.close_mosaic,
        project=str(Path(args.project).resolve()),
        name=args.name,
        exist_ok=True,
        plots=True,
        save=True,
        workers=4,
        seed=42,
    )

    save_dir = Path(results.save_dir)
    print(f"\n[rimsight-train-ball] Done! Checkpoints saved under: {save_dir / 'weights'}")
    print(
        f"  Tip: copy {save_dir / 'weights' / 'best.pt'} -> weights/ball-yolo26n.pt "
        "to update default basketball weights."
    )


if __name__ == "__main__":
    main()
