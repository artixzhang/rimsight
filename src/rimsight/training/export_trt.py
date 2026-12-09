"""Export RimSight YOLO26 models to TensorRT FP16 (.engine) or ONNX for >=50 Hz Orin/Linux deployment."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

from ..perception.ball import resolve_default_ball_weights
from ..perception.hoop import describe_device, resolve_default_weights, select_device


def export_model(
    weights_path: Path,
    *,
    fmt: str = "engine",
    imgsz: int = 640,
    half: bool = True,
    device: str = "0",
    workspace: int = 4,
) -> Path:
    print(f"[rimsight-export] Exporting {weights_path} -> format={fmt}, imgsz={imgsz}, fp16={half}, device={device}")
    model = YOLO(str(weights_path))
    out = model.export(
        format=fmt,
        imgsz=imgsz,
        half=half,
        device=device,
        workspace=workspace,
        simplify=(fmt == "onnx"),
    )
    out_path = Path(str(out))
    print(f"[rimsight-export] Exported -> {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export RimSight backboard & basketball models to TensorRT FP16 (.engine) or ONNX."
    )
    parser.add_argument(
        "--target",
        type=str,
        choices=("both", "hoop", "ball"),
        default="both",
        help="Which model(s) to export (default: both)",
    )
    parser.add_argument(
        "--format",
        type=str,
        choices=("engine", "onnx"),
        default="engine",
        help="Target format: 'engine' (TensorRT FP16 on Orin/CUDA) or 'onnx' (default: engine)",
    )
    parser.add_argument("--weights", type=str, default=None, help="Explicit backboard .pt weights path")
    parser.add_argument("--ball-weights", type=str, default=None, help="Explicit basketball .pt weights path")
    parser.add_argument("--imgsz", type=int, default=640, help="Export input resolution (default: 640)")
    parser.add_argument("--fp32", action="store_true", help="Disable FP16 and export in FP32")
    parser.add_argument("--device", type=str, default="auto", help="CUDA device for export (default: auto)")
    parser.add_argument("--workspace", type=int, default=4, help="TensorRT workspace size in GiB (default: 4)")
    args = parser.parse_args()

    device = select_device(args.device)
    if args.format == "engine" and device in ("cpu", "mps"):
        raise RuntimeError(
            f"TensorRT (.engine) export requires an NVIDIA CUDA GPU (Jetson Orin / Linux CUDA), got '{device}'. "
            "Use --format onnx on CPU/macOS."
        )
    print(f"[rimsight-export] device: {describe_device(device)}")

    exported: list[Path] = []
    if args.target in ("both", "hoop"):
        hw = resolve_default_weights(args.weights)
        exported.append(
            export_model(hw, fmt=args.format, imgsz=args.imgsz, half=not args.fp32, device=device, workspace=args.workspace)
        )
    if args.target in ("both", "ball"):
        bw = resolve_default_ball_weights(args.ball_weights)
        exported.append(
            export_model(bw, fmt=args.format, imgsz=args.imgsz, half=not args.fp32, device=device, workspace=args.workspace)
        )

    print("\n[rimsight-export] Done! Pass exported paths in configs/rimsight.yaml:")
    for p in exported:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
