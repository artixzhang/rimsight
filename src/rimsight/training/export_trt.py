"""Export & compile RimSight YOLO26 models to portable ONNX and native TensorRT FP16 (.engine).

Supports zero-PyTorch-CUDA deployment on Unitree G1 (JetPack 5.1.1 / CUDA 11.4 / TensorRT 8.5)
as well as TensorRT 10.x Linux CUDA PCs:
  1. Export portable ONNX (works on CPU/GPU):
       rimsight export --format onnx --target all
  2. Compile host-native TensorRT FP16 engines + C-ABI runtime shim on target Jetson/PC:
       rimsight export --from-onnx --target all
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO

from ..inference.trt_runtime import (
    build_trt_library,
    compile_onnx_to_engine,
    discover_trt_toolchain,
    is_native_trt_available,
    write_engine_metadata,
)
from ..perception.ball import resolve_default_ball_weights
from ..perception.hoop import describe_device, resolve_default_weights, select_device


def export_to_onnx(
    weights_path: Path,
    *,
    imgsz: int = 640,
    opset: int = 13,
) -> Path:
    """Export a PyTorch .pt model to static FP32 ONNX (opset 13 is compatible with TensorRT 8.5 & 10.x).

    Uses fused PyTorch `torch.onnx.export` directly so `uv` venvs never trigger runtime `pip install` calls.
    """
    out_path = weights_path.with_suffix(".onnx")
    print(f"[rimsight-export] Exporting {weights_path} -> {out_path.name} (imgsz={imgsz}, opset={opset})...")
    yolo = YOLO(str(weights_path))
    model = yolo.model.float().cpu().eval()
    if hasattr(model, "fuse"):
        model.fuse()
    head = model.model[-1]
    prev_export = getattr(head, "export", False)
    head.export = True
    dummy = torch.zeros(1, 3, int(imgsz), int(imgsz), dtype=torch.float32)
    try:
        with torch.no_grad():
            # Warmup pass to initialize stride/anchor buffers before tracing
            _ = model(dummy)
            torch.onnx.export(
                model,
                dummy,
                str(out_path),
                opset_version=int(opset),
                do_constant_folding=True,
                input_names=["images"],
                output_names=["output0"],
                dynamo=False,
            )
    finally:
        head.export = prev_export
    print(f"[rimsight-export] Exported ONNX -> {out_path} ({out_path.stat().st_size / (1024 * 1024):.1f} MB)")
    return out_path


def _resolve_target_paths(args: argparse.Namespace) -> list[Path]:
    paths: list[Path] = []
    if args.target in ("all", "hoop"):
        paths.append(resolve_default_weights(args.weights))
    if args.target in ("all", "ball"):
        paths.append(resolve_default_ball_weights(args.ball_weights))
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export RimSight YOLO26 models to portable ONNX and host-native TensorRT FP16 (.engine)."
    )
    parser.add_argument(
        "--target",
        type=str,
        choices=("all", "hoop", "ball"),
        default="all",
        help="Which model(s) to export/compile (default: all)",
    )
    parser.add_argument(
        "--format",
        type=str,
        choices=("trt-native", "onnx", "engine"),
        default="trt-native",
        help=(
            "'trt-native' (default): export ONNX (if needed) + compile .engine via host trtexec + build C-ABI shim; "
            "'onnx': export portable static ONNX only; "
            "'engine': Ultralytics direct TensorRT export (requires PyTorch CUDA)"
        ),
    )
    parser.add_argument(
        "--from-onnx",
        action="store_true",
        help="Skip PyTorch ONNX export and compile existing sibling .onnx files directly with host trtexec",
    )
    parser.add_argument(
        "--build-lib-only",
        action="store_true",
        help="Only compile and verify the native C-ABI libtrt_runner.so shim against host TensorRT/CUDA",
    )
    parser.add_argument("--weights", type=str, default=None, help="Explicit hoop .pt or .onnx path")
    parser.add_argument("--ball-weights", type=str, default=None, help="Explicit ball .pt or .onnx path")
    parser.add_argument("--imgsz", type=int, default=640, help="Export input resolution (default: 640)")
    parser.add_argument("--opset", type=int, default=13, help="ONNX opset version (default: 13, TRT 8.5+ safe)")
    parser.add_argument("--fp32", action="store_true", help="Disable FP16 and build FP32 TensorRT engines")
    parser.add_argument("--workspace-mb", type=int, default=2048, help="TensorRT workspace size in MiB (default: 2048)")
    parser.add_argument("--device", type=str, default="auto", help="Device for Ultralytics direct export")
    args = parser.parse_args()

    if args.build_lib_only:
        tc = discover_trt_toolchain()
        print("[rimsight-export] Detected toolchain:", {k: str(v) for k, v in tc.items()})
        so = build_trt_library(force=True)
        print(f"[rimsight-export] Built native TensorRT shim -> {so}")
        return

    targets = _resolve_target_paths(args)
    produced: list[Path] = []

    if args.format == "onnx":
        for pt in targets:
            produced.append(export_to_onnx(pt, imgsz=args.imgsz, opset=args.opset))
    elif args.format == "trt-native" or args.from_onnx:
        if not is_native_trt_available():
            tc = discover_trt_toolchain()
            raise RuntimeError(
                "Host TensorRT/CUDA C++ toolchain is incomplete for native TensorRT build.\n"
                f"Detected: { {k: str(v) for k, v in tc.items()} }\n"
                "On Jetson Orin / JetPack 5: sudo apt-get install tensorrt libnvinfer-dev\n"
                "Or export portable ONNX here with: rimsight export --format onnx --target all"
            )
        so_path = build_trt_library()
        print(f"[rimsight-export] Native TensorRT C-ABI shim ready -> {so_path}")
        for pt in targets:
            onnx_path = pt if pt.suffix.lower() == ".onnx" else pt.with_suffix(".onnx")
            meta_pt: Path | None = pt if pt.suffix.lower() == ".pt" else None
            if not args.from_onnx or not onnx_path.exists():
                onnx_path = export_to_onnx(pt, imgsz=args.imgsz, opset=args.opset)
            elif meta_pt is not None and meta_pt.exists():
                if meta_pt.stat().st_mtime > onnx_path.stat().st_mtime + 1.0:
                    print(
                        f"[rimsight-export][WARNING] {onnx_path.name} is older than {meta_pt.name}! "
                        "Run without --from-onnx to re-export ONNX from the updated .pt weights."
                    )
                    # Do not stamp the newer .pt hash onto an engine built from an older .onnx
                    meta_pt = None
            eng_path = compile_onnx_to_engine(
                onnx_path,
                onnx_path.with_suffix(".engine"),
                fp16=not args.fp32,
                workspace_mb=args.workspace_mb,
                pt_path=meta_pt,
                imgsz=args.imgsz,
            )
            produced.append(eng_path)
    else:
        device = select_device(args.device)
        if not torch.cuda.is_available() or device in ("cpu", "mps", "tensorrt"):
            raise RuntimeError(
                "Ultralytics direct '--format engine' requires working PyTorch CUDA. "
                "Use '--format trt-native' instead on Unitree G1 / JetPack 5.1.1."
            )
        print(f"[rimsight-export] device: {describe_device(device)}")
        for pt in targets:
            model = YOLO(str(pt))
            out = model.export(
                format="engine",
                imgsz=args.imgsz,
                half=not args.fp32,
                device=device,
                workspace=max(1, args.workspace_mb // 1024),
            )
            out_path = Path(str(out))
            write_engine_metadata(
                out_path,
                pt_path=pt if pt.suffix.lower() == ".pt" else None,
                imgsz=args.imgsz,
                fp16=not args.fp32,
            )
            produced.append(out_path)

    print("\n[rimsight-export] Done! Generated deployment artifacts:")
    for p in produced:
        print(f"  - {p}")
    if any(p.suffix == ".engine" for p in produced):
        print(
            "\nRimSight will automatically prefer sibling .engine files via native TensorRT "
            "(or pass --device tensorrt explicitly)."
        )


if __name__ == "__main__":
    main()
