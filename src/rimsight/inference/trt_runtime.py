"""Decoupled native TensorRT C-ABI runtime (zero PyTorch CUDA or Python-version binding dependency).

Automatically builds and caches `libtrt_runner.so` from `native/trt_runner.cpp` against the host's
native TensorRT (`libnvinfer.so`) and CUDA (`libcudart.so`) — enabling full Orin GPU FP16 inference
on Unitree G1 (JetPack 5.1.1 / CUDA 11.4 / TensorRT 8.5) with Python 3.12 as well as TensorRT 10.x PCs.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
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


def compile_onnx_to_engine(
    onnx_path: str | Path,
    engine_path: str | Path | None = None,
    *,
    fp16: bool = True,
    workspace_mb: int = 2048,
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
    print(f"[rimsight-trt] Engine ready -> {dst} ({dst.stat().st_size / (1024 * 1024):.1f} MB)")
    return dst


class TensorRTRunner:
    """Zero-PyTorch-CUDA ctypes wrapper around a compiled TensorRT `.engine` file."""

    def __init__(self, engine_path: str | Path, *, lib_path: Path | None = None) -> None:
        self.engine_path = Path(engine_path).expanduser().resolve()
        if not self.engine_path.exists():
            raise FileNotFoundError(f"TensorRT engine not found: {self.engine_path}")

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
