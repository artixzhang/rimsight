"""Fine-tune YOLO26-Pose on the backboard + hoop target keypoint dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

from ..perception.hoop import describe_device, select_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO26-Pose for hoop detection.")
    parser.add_argument(
        "--model",
        type=str,
        default="yolo26s-pose.pt",
        help="Pretrained YOLO26-pose model name or path (auto-downloaded if not local)",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="datasets/hoop_pose/data.yaml",
        help="Path to YOLO26-Pose dataset data.yaml",
    )
    parser.add_argument("--epochs", type=int, default=160, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Training device: 'auto' (CUDA -> MPS -> CPU), '0', 'mps', or 'cpu'",
    )
    parser.add_argument("--lr0", type=float, default=8e-4, help="Initial learning rate")
    parser.add_argument(
        "--patience",
        type=int,
        default=0,
        help="Early stopping patience (0 disables early stopping so close_mosaic finishes cleanly)",
    )
    parser.add_argument("--project", type=str, default="runs/pose", help="Output project directory")
    parser.add_argument("--name", type=str, default="rimsight_yolo26s_pose", help="Run name")
    args = parser.parse_args()

    device = select_device(args.device)
    print(f"[rimsight-train-hoop] model  : {args.model}")
    print(f"[rimsight-train-hoop] data   : {args.data}")
    print(f"[rimsight-train-hoop] device : {describe_device(device)}")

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
        warmup_epochs=5.0,
        patience=args.patience,
        # Stronger corner localization with balanced recall/precision classification
        pose=20.0,
        cls=0.5,
        box=7.5,
        # Geometry-preserving & color/lighting-robust augmentations (tight perspective to prevent top-edge drift!)
        fliplr=0.5,
        flipud=0.0,
        degrees=15.0,
        translate=0.15,
        scale=0.55,
        shear=2.5,
        perspective=0.0005,
        hsv_h=0.04,
        hsv_s=0.80,
        hsv_v=0.55,
        erasing=0.0,
        mosaic=0.4,
        close_mosaic=min(25, max(10, args.epochs // 5)),
        project=str(Path(args.project).resolve()),
        name=args.name,
        exist_ok=True,
        plots=True,
        save=True,
        workers=8,
        seed=42,
    )

    save_dir = Path(results.save_dir)
    print(f"\n[rimsight-train-hoop] Done! Checkpoints saved under: {save_dir / 'weights'}")
    print(
        f"  Tip: copy {save_dir / 'weights' / 'best.pt'} -> weights/hoop-yolo26s-pose.pt "
        "to update default weights."
    )


if __name__ == "__main__":
    main()
