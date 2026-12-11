"""Decoupled native TensorRT C-ABI runtime (zero PyTorch CUDA or Python-version binding dependency).

Automatically builds and caches `libtrt_runner.so` from `native/trt_runner.cpp` against the host's
native TensorRT (`libnvinfer.so`) and CUDA (`libcudart.so`) — enabling full Orin GPU FP16 inference
on Unitree G1 (JetPack 5.1.1 / CUDA 11.4 / TensorRT 8.5) with Python 3.12 as well as TensorRT 10.x PCs.
"""

from __future__ import annotations

import ctypes
import dataclasses
import datetime
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

NATIVE_SRC_PATH = Path(__file__).resolve().parent / "native" / "trt_runner.cpp"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "rimsight" / "trt"


def _find_first_dir(candidates: list[Path], filename: str) -> Path | None:
    for d in candidates:
        if d.is_dir() and (d / filename).exists():
            return d
    return None


def _find_first_lib_dir(candidates: list[Path], lib_glob: str) -> Path | None:
    for d in candidates:
        if d.is_dir() and any(d.glob(lib_glob)):
            return d
    return None


def discover_trt_toolchain() -> dict[str, Path | None]:
    """Locate host TensorRT headers/libs, CUDA headers/libs, g++, and trtexec."""
    arch = platform.machine().lower()
    gnu_triplet = f"{arch}-linux-gnu"

    env_trt = Path(os.environ["TENSORRT_ROOT"]).expanduser() if os.environ.get("TENSORRT_ROOT") else None
    env_cuda = Path(os.environ["CUDA_HOME"]).expanduser() if os.environ.get("CUDA_HOME") else None

    trt_inc_cands = [
        *([] if env_trt is None else [env_trt / "include"]),
        Path(f"/usr/include/{gnu_triplet}"),
        Path("/usr/include"),
        Path("/usr/local/include"),
        Path("/usr/local/tensorrt/include"),
    ]
    trt_lib_cands = [
        *([] if env_trt is None else [env_trt / "lib", env_trt / "lib64"]),
        Path(f"/usr/lib/{gnu_triplet}"),
        Path("/usr/lib64"),
        Path("/usr/lib"),
        Path("/usr/local/lib"),
        Path("/usr/local/tensorrt/lib"),
    ]

    cuda_roots = [
        *([] if env_cuda is None else [env_cuda]),
        Path("/usr/local/cuda"),
        *sorted(Path("/usr/local").glob("cuda-*"), reverse=True),
    ]
    cuda_inc_cands = [r / "include" for r in cuda_roots] + [
        Path(f"/usr/include/{gnu_triplet}"),
        Path("/usr/include"),
    ]
    cuda_lib_cands = []
    for r in cuda_roots:
        cuda_lib_cands.extend([r / "lib64", r / "lib", r / "targets" / f"{arch}-linux" / "lib"])
    cuda_lib_cands.extend([Path(f"/usr/lib/{gnu_triplet}"), Path("/usr/lib64"), Path("/usr/lib")])

    trtexec_bin: Path | None = None
    which_trt = shutil.which("trtexec")
    if which_trt:
        trtexec_bin = Path(which_trt)
    else:
        for cand in [
            *([] if env_trt is None else [env_trt / "bin" / "trtexec"]),
            Path("/usr/src/tensorrt/bin/trtexec"),
            Path("/usr/local/tensorrt/bin/trtexec"),
            Path("/usr/bin/trtexec"),
        ]:
            if cand.exists():
                trtexec_bin = cand
                break

    gxx = shutil.which("g++")
    return {
        "gxx": Path(gxx) if gxx else None,
        "trtexec": trtexec_bin,
        "trt_include": _find_first_dir(trt_inc_cands, "NvInfer.h"),
        "trt_lib": _find_first_lib_dir(trt_lib_cands, "libnvinfer.so*"),
        "cuda_include": _find_first_dir(cuda_inc_cands, "cuda_runtime_api.h"),
        "cuda_lib": _find_first_lib_dir(cuda_lib_cands, "libcudart.so*"),
    }


def is_native_trt_available() -> bool:
    """Return True if host has TensorRT + CUDA headers/libraries and g++ to build/run native TRT."""
    if platform.system() != "Linux":
        return False
    tc = discover_trt_toolchain()
    return all(tc[k] is not None for k in ("gxx", "trt_include", "trt_lib", "cuda_include", "cuda_lib"))


def build_trt_library(*, force: bool = False, cache_dir: Path | None = None) -> Path:
    """Compile (or reuse cached) `libtrt_runner.so` matched to this machine's TensorRT & CUDA."""
    if not NATIVE_SRC_PATH.exists():
        raise FileNotFoundError(f"Missing native TensorRT source: {NATIVE_SRC_PATH}")

    src_hash = hashlib.sha256(NATIVE_SRC_PATH.read_bytes()).hexdigest()[:12]
    arch = platform.machine().lower()
    out_dir = cache_dir if cache_dir is not None else DEFAULT_CACHE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    so_path = out_dir / f"libtrt_runner_{arch}_{src_hash}.so"

    if so_path.exists() and not force:
        return so_path

    tc = discover_trt_toolchain()
    missing = [k for k in ("gxx", "trt_include", "trt_lib", "cuda_include", "cuda_lib") if tc[k] is None]
    if missing:
        raise RuntimeError(
            f"Cannot build native TensorRT runner — missing toolchain components: {', '.join(missing)}.\n"
            f"Detected: { {k: str(v) for k, v in tc.items()} }\n"
            "On Jetson Orin / JetPack, install TensorRT dev headers if missing: sudo apt-get install libnvinfer-dev"
        )

    tmp_so = so_path.with_suffix(".so.tmp")
    cmd = [
        str(tc["gxx"]),
        "-O3",
        "-std=c++17",
        "-shared",
        "-fPIC",
        str(NATIVE_SRC_PATH),
        f"-I{tc['trt_include']}",
        f"-I{tc['cuda_include']}",
        f"-L{tc['trt_lib']}",
        f"-L{tc['cuda_lib']}",
        f"-Wl,-rpath,{tc['trt_lib']}",
        f"-Wl,-rpath,{tc['cuda_lib']}",
        "-lnvinfer",
        "-lcudart",
        "-o",
        str(tmp_so),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        if tmp_so.exists():
            tmp_so.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed to compile native TensorRT shim ({' '.join(cmd)}):\n{res.stderr or res.stdout}"
        )
    tmp_so.replace(so_path)
    return so_path


def engine_meta_path(engine_path: str | Path) -> Path:
    """Return the sidecar metadata path `<engine>.meta.json` for a compiled TensorRT engine."""
    p = Path(engine_path)
    return p.with_name(p.name + ".meta.json")


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Compute hex SHA-256 checksum of a file using chunked reads."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _format_mtime(ts: float | None) -> str:
    if ts is None:
        return "unknown"
    return datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def write_engine_metadata(
    engine_path: str | Path,
    *,
    pt_path: str | Path | None = None,
    onnx_path: str | Path | None = None,
    imgsz: int | None = None,
    fp16: bool | None = None,
) -> Path:
    """Write `<engine>.meta.json` recording source `.pt`/`.onnx` hashes and build metadata."""
    eng = Path(engine_path).expanduser().resolve()
    meta: dict[str, object] = {
        "engine_name": eng.name,
        "built_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if eng.exists():
        meta["engine_mtime"] = eng.stat().st_mtime
        meta["engine_size"] = eng.stat().st_size
    if imgsz is not None:
        meta["imgsz"] = int(imgsz)
    if fp16 is not None:
        meta["fp16"] = bool(fp16)

    if pt_path is not None:
        pt = Path(pt_path).expanduser().resolve()
        if pt.exists():
            st = pt.stat()
            meta["pt_name"] = pt.name
            meta["pt_sha256"] = sha256_file(pt)
            meta["pt_size"] = st.st_size
            meta["pt_mtime"] = st.st_mtime

    if onnx_path is not None:
        ox = Path(onnx_path).expanduser().resolve()
        if ox.exists():
            st = ox.stat()
            meta["onnx_name"] = ox.name
            meta["onnx_sha256"] = sha256_file(ox)
            meta["onnx_size"] = st.st_size
            meta["onnx_mtime"] = st.st_mtime

    meta_file = engine_meta_path(eng)
    tmp_file = meta_file.with_suffix(".json.tmp")
    tmp_file.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_file.replace(meta_file)
    return meta_file


@dataclasses.dataclass
class EngineFreshness:
    stale: bool
    reason: str
    engine_path: Path
    source_path: Path | None = None
    engine_mtime: float | None = None
    source_mtime: float | None = None
    has_metadata: bool = False


def check_engine_freshness(
    engine_path: str | Path,
    pt_path: str | Path | None = None,
    *,
    mtime_tolerance_s: float = 1.0,
) -> EngineFreshness:
    """Check whether a compiled TensorRT `.engine` is outdated relative to its `.pt` (or `.onnx`) source.

    Uses SHA-256 recorded in `<engine>.meta.json` when available (catches content updates even when
    timestamps are preserved by rsync/git), and falls back to file mtime comparison for legacy engines
    built before metadata tracking was added.
    """
    eng = Path(engine_path).expanduser().resolve()
    if not eng.exists():
        return EngineFreshness(stale=False, reason="engine not found", engine_path=eng)

    eng_mtime = eng.stat().st_mtime
    meta: dict[str, object] | None = None
    meta_file = engine_meta_path(eng)
    if meta_file.exists():
        try:
            loaded = json.loads(meta_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                meta = loaded
        except Exception:
            meta = None

    resolved_pt: Path | None = None
    if pt_path is not None:
        cand = Path(pt_path).expanduser().resolve()
        if cand.suffix.lower() == ".pt" and cand.exists():
            resolved_pt = cand
    if resolved_pt is None:
        sib_pt = eng.with_suffix(".pt")
        if sib_pt.exists():
            resolved_pt = sib_pt

    if resolved_pt is not None:
        pt_mtime = resolved_pt.stat().st_mtime
        meta_pt_sha = meta.get("pt_sha256") if meta else None
        if isinstance(meta_pt_sha, str) and meta_pt_sha:
            cur_sha = sha256_file(resolved_pt)
            if cur_sha != meta_pt_sha:
                return EngineFreshness(
                    stale=True,
                    reason=(
                        f".pt checkpoint checksum differs from the .pt used to build .engine "
                        f"(current={cur_sha[:10]} != engine={meta_pt_sha[:10]})"
                    ),
                    engine_path=eng,
                    source_path=resolved_pt,
                    engine_mtime=eng_mtime,
                    source_mtime=pt_mtime,
                    has_metadata=True,
                )
            return EngineFreshness(
                stale=False,
                reason="up to date (.pt sha256 matches)",
                engine_path=eng,
                source_path=resolved_pt,
                engine_mtime=eng_mtime,
                source_mtime=pt_mtime,
                has_metadata=True,
            )

        if pt_mtime > eng_mtime + float(mtime_tolerance_s):
            return EngineFreshness(
                stale=True,
                reason=".pt checkpoint is newer than .engine",
                engine_path=eng,
                source_path=resolved_pt,
                engine_mtime=eng_mtime,
                source_mtime=pt_mtime,
                has_metadata=meta is not None,
            )
        return EngineFreshness(
            stale=False,
            reason="up to date (mtime check)",
            engine_path=eng,
            source_path=resolved_pt,
            engine_mtime=eng_mtime,
            source_mtime=pt_mtime,
            has_metadata=meta is not None,
        )

    # No .pt present (e.g. ONNX-only deploy): compare against sibling .onnx if available.
    sib_onnx = eng.with_suffix(".onnx")
    if sib_onnx.exists():
        onnx_mtime = sib_onnx.stat().st_mtime
        meta_onnx_sha = meta.get("onnx_sha256") if meta else None
        if isinstance(meta_onnx_sha, str) and meta_onnx_sha:
            cur_sha = sha256_file(sib_onnx)
            if cur_sha != meta_onnx_sha:
                return EngineFreshness(
                    stale=True,
                    reason=(
                        f".onnx model checksum differs from the .onnx used to build .engine "
                        f"(current={cur_sha[:10]} != engine={meta_onnx_sha[:10]})"
                    ),
                    engine_path=eng,
                    source_path=sib_onnx,
                    engine_mtime=eng_mtime,
                    source_mtime=onnx_mtime,
                    has_metadata=True,
                )
        elif onnx_mtime > eng_mtime + float(mtime_tolerance_s):
            return EngineFreshness(
                stale=True,
                reason=".onnx model is newer than .engine",
                engine_path=eng,
                source_path=sib_onnx,
                engine_mtime=eng_mtime,
                source_mtime=onnx_mtime,
                has_metadata=meta is not None,
            )

    return EngineFreshness(
        stale=False,
        reason="no newer source weights found",
        engine_path=eng,
        engine_mtime=eng_mtime,
        has_metadata=meta is not None,
    )


def _infer_export_target(engine_path: Path, target_hint: str | None = None) -> str:
    if target_hint in ("hoop", "ball", "all"):
        return target_hint
    name = engine_path.name.lower()
    if "hoop" in name:
        return "hoop"
    if "ball" in name:
        return "ball"
    return "all"


def warn_if_engine_stale(
    engine_path: str | Path,
    pt_path: str | Path | None = None,
    *,
    target_hint: str | None = None,
    stream=None,
) -> EngineFreshness:
    """Emit a prominent terminal warning if `.engine` is older/different than its `.pt` weights."""
    status = check_engine_freshness(engine_path, pt_path=pt_path)
    if not status.stale:
        return status

    out = sys.stderr if stream is None else stream
    target = _infer_export_target(status.engine_path, target_hint)
    use_color = bool(hasattr(out, "isatty") and out.isatty() and not os.environ.get("NO_COLOR"))
    c_warn = "\033[1;33m" if use_color else ""
    c_cmd = "\033[1;36m" if use_color else ""
    c_reset = "\033[0m" if use_color else ""

    src_label = str(status.source_path) if status.source_path is not None else "(unknown)"
    src_ext = status.source_path.suffix if status.source_path is not None else ".pt"
    lines = [
        f"{c_warn}{'=' * 76}",
        f"[rimsight][WARNING] TensorRT .engine is OUTDATED compared to {src_ext} weights!",
        f"  Engine : {status.engine_path}  (mtime: {_format_mtime(status.engine_mtime)})",
        f"  Weights: {src_label}  (mtime: {_format_mtime(status.source_mtime)})",
        f"  Reason : {status.reason}",
        "  Notice : Continuing with the existing .engine (auto-rebuild is disabled).",
        f"  Update : {c_cmd}rimsight export --format trt-native --target {target}{c_warn}",
        f"           (Jetson/uv: {c_cmd}uv run --frozen --extra zed-sdk-5-0 rimsight export --format trt-native --target {target}{c_warn})",
        f"{'=' * 76}{c_reset}",
    ]
    print("\n".join(lines), file=out, flush=True)
    return status


def compile_onnx_to_engine(
    onnx_path: str | Path,
    engine_path: str | Path | None = None,
    *,
    fp16: bool = True,
    workspace_mb: int = 2048,
    pt_path: str | Path | None = None,
    imgsz: int | None = None,
    write_meta: bool = True,
) -> Path:
    """Compile a portable .onnx model into a host-optimized TensorRT .engine using `trtexec`."""
    src = Path(onnx_path).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"ONNX model not found: {src}")

    dst = Path(engine_path).expanduser().resolve() if engine_path else src.with_suffix(".engine")
    dst.parent.mkdir(parents=True, exist_ok=True)

    tc = discover_trt_toolchain()
    trtexec = tc["trtexec"]
    if trtexec is None:
        raise RuntimeError(
            "Could not locate `trtexec` binary (checked PATH and /usr/src/tensorrt/bin/trtexec).\n"
            "On Jetson Orin / JetPack, install it with: sudo apt-get install tensorrt"
        )

    # Detect whether this trtexec supports --memPoolSize (TRT >= 8.4), --timingCacheFile, or legacy --workspace
    help_txt = subprocess.run([str(trtexec), "--help"], capture_output=True, text=True).stdout
    cmd = [str(trtexec), f"--onnx={src}", f"--saveEngine={dst}"]
    if fp16:
        cmd.append("--fp16")
    if "--memPoolSize" in help_txt:
        cmd.append(f"--memPoolSize=workspace:{int(workspace_mb)}M")
    elif "--workspace" in help_txt:
        cmd.append(f"--workspace={int(workspace_mb)}")
    if "--timingCacheFile" in help_txt:
        DEFAULT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_file = DEFAULT_CACHE_DIR / "trt_timing.cache"
        cmd.append(f"--timingCacheFile={cache_file}")

    print(
        f"[rimsight-trt] Compiling {src.name} -> {dst.name} ({'FP16' if fp16 else 'FP32'})...\n"
        "[rimsight-trt] Note: On Jetson Orin, first-time TensorRT tactic auto-tuning takes ~5-10 min per model "
        "(this only runs once; subsequent launches load .engine in <1s)."
    )
    res = subprocess.run(cmd)
    if res.returncode != 0 or not dst.exists():
        raise RuntimeError(f"trtexec failed with exit code {res.returncode}")
    if write_meta:
        write_engine_metadata(
            dst,
            pt_path=pt_path,
            onnx_path=src,
            imgsz=imgsz,
            fp16=fp16,
        )
    print(f"[rimsight-trt] Engine ready -> {dst} ({dst.stat().st_size / (1024 * 1024):.1f} MB)")
    return dst


class TensorRTRunner:
    """Zero-PyTorch-CUDA ctypes wrapper around a compiled TensorRT `.engine` file."""

    def __init__(
        self,
        engine_path: str | Path,
        *,
        lib_path: Path | None = None,
        pt_path: str | Path | None = None,
        target_hint: str | None = None,
        warn_stale: bool = True,
    ) -> None:
        self.engine_path = Path(engine_path).expanduser().resolve()
        if not self.engine_path.exists():
            raise FileNotFoundError(f"TensorRT engine not found: {self.engine_path}")

        if warn_stale:
            warn_if_engine_stale(self.engine_path, pt_path=pt_path, target_hint=target_hint)

        self.lib_path = lib_path if lib_path is not None else build_trt_library()
        self._lib = ctypes.CDLL(str(self.lib_path))
        self._configure_signatures()

        self.trt_version: int = int(self._lib.trt_version())
        err_buf = ctypes.create_string_buffer(512)
        handle = self._lib.trt_create(str(self.engine_path).encode("utf-8"), err_buf, len(err_buf))
        if not handle:
            raise RuntimeError(f"TensorRTRunner failed to load {self.engine_path}: {err_buf.value.decode('utf-8', 'replace')}")
        self._handle: ctypes.c_void_p | None = ctypes.c_void_p(handle)

        dims_arr = (ctypes.c_int * 8)()
        n_in = self._lib.trt_get_input_shape(self._handle, dims_arr, 8)
        self.input_shape: tuple[int, ...] = tuple(int(dims_arr[i]) for i in range(n_in))
        n_out = self._lib.trt_get_output_shape(self._handle, dims_arr, 8)
        self.output_shape: tuple[int, ...] = tuple(int(dims_arr[i]) for i in range(n_out))

        self._input_elems = int(np.prod(self.input_shape))
        self._output_elems = int(np.prod(self.output_shape))
        self._output_buf = np.empty(self.output_shape, dtype=np.float32)

    def _configure_signatures(self) -> None:
        self._lib.trt_version.argtypes = []
        self._lib.trt_version.restype = ctypes.c_int

        self._lib.trt_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        self._lib.trt_create.restype = ctypes.c_void_p

        self._lib.trt_get_input_shape.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        self._lib.trt_get_input_shape.restype = ctypes.c_int

        self._lib.trt_get_output_shape.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        self._lib.trt_get_output_shape.restype = ctypes.c_int

        self._lib.trt_infer_submit.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        self._lib.trt_infer_submit.restype = ctypes.c_int

        self._lib.trt_infer_wait.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        self._lib.trt_infer_wait.restype = ctypes.c_int

        self._lib.trt_infer.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        self._lib.trt_infer.restype = ctypes.c_int

        self._lib.trt_destroy.argtypes = [ctypes.c_void_p]
        self._lib.trt_destroy.restype = None

    @property
    def input_hw(self) -> tuple[int, int]:
        if len(self.input_shape) >= 4:
            return (int(self.input_shape[2]), int(self.input_shape[3]))
        return (640, 640)

    def submit(self, input_tensor: np.ndarray) -> None:
        """Asynchronously submit H2D + TensorRT enqueue + D2H on this runner's CUDA stream."""
        if self._handle is None:
            raise RuntimeError("TensorRTRunner has been closed")
        inp = np.ascontiguousarray(input_tensor, dtype=np.float32)
        if inp.size != self._input_elems:
            raise ValueError(f"Expected input size {self._input_elems} ({self.input_shape}), got {inp.shape}")
        err_buf = ctypes.create_string_buffer(512)
        rc = self._lib.trt_infer_submit(
            self._handle,
            inp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._input_elems,
            err_buf,
            len(err_buf),
        )
        if rc != 0:
            raise RuntimeError(f"trt_infer_submit failed (rc={rc}): {err_buf.value.decode('utf-8', 'replace')}")

    def wait(self, *, copy: bool = False) -> np.ndarray:
        """Synchronize this runner's CUDA stream and return the float32 output array."""
        if self._handle is None:
            raise RuntimeError("TensorRTRunner has been closed")
        err_buf = ctypes.create_string_buffer(512)
        rc = self._lib.trt_infer_wait(
            self._handle,
            self._output_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._output_elems,
            err_buf,
            len(err_buf),
        )
        if rc != 0:
            raise RuntimeError(f"trt_infer_wait failed (rc={rc}): {err_buf.value.decode('utf-8', 'replace')}")
        return self._output_buf.copy() if copy else self._output_buf

    def infer(self, input_tensor: np.ndarray, *, copy: bool = False) -> np.ndarray:
        """Run single-call synchronous GPU inference directly on cached host buffers."""
        if self._handle is None:
            raise RuntimeError("TensorRTRunner has been closed")
        inp = np.ascontiguousarray(input_tensor, dtype=np.float32)
        if inp.size != self._input_elems:
            raise ValueError(f"Expected input size {self._input_elems} ({self.input_shape}), got {inp.shape}")
        err_buf = ctypes.create_string_buffer(512)
        rc = self._lib.trt_infer(
            self._handle,
            inp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._input_elems,
            self._output_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._output_elems,
            err_buf,
            len(err_buf),
        )
        if rc != 0:
            raise RuntimeError(f"trt_infer failed (rc={rc}): {err_buf.value.decode('utf-8', 'replace')}")
        return self._output_buf.copy() if copy else self._output_buf

    def close(self) -> None:
        if self._handle is not None:
            try:
                self._lib.trt_destroy(self._handle)
            finally:
                self._handle = None

    def __del__(self) -> None:
        self.close()
