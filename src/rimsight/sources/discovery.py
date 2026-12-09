"""Cross-platform camera discovery and smart selection (macOS AVFoundation / Linux V4L2).

Prevents macOS deployments from accidentally grabbing an iPhone Continuity Camera
or OBS Virtual Camera when OpenCV device indices shift dynamically.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import platform
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2

VIRTUAL_KEYWORDS = (
    "obs",
    "virtual",
    "loom",
    "snap camera",
    "camo",
    "manycam",
    "epoccam",
    "mmhmm",
    "ndi",
    "iriun",
    "droidcam",
    "webcamoid",
    "v4l2loopback",
    "loopback",
    "dummy",
    "prism",
    "reincubate",
    "finecam",
    "xsplit",
)

CONTINUITY_KEYWORDS = (
    "iphone",
    "ipad",
    "continuity",
    "desk view",
    "桌上视角",
    "隔空",
)

BUILTIN_KEYWORDS = (
    "facetime",
    "macbook",
    "built-in",
    "builtin",
    "integrated",
    "internal",
    "isight",
    "studio display",
    "pro display",
)


@dataclass(frozen=True)
class CameraInfo:
    """Metadata describing a single video capture device."""

    index: int
    name: str
    kind: str  # "builtin" | "external" | "continuity" | "virtual" | "unknown"
    unique_id: str = ""
    model_id: str = ""

    def label(self) -> str:
        return f"[{self.index}] {self.name} ({self.kind})"


def classify_camera(
    name: str,
    model_id: str = "",
    *,
    is_continuity: bool = False,
    is_virtual: bool = False,
    device_type: str = "",
) -> str:
    """Classify a camera into builtin / external / continuity / virtual / unknown."""
    haystack = f"{name} {model_id} {device_type}".lower()

    if is_virtual or any(kw in haystack for kw in VIRTUAL_KEYWORDS):
        return "virtual"
    if is_continuity or "continuity" in device_type.lower() or any(
        kw in haystack for kw in CONTINUITY_KEYWORDS
    ):
        return "continuity"
    if "builtin" in device_type.lower() or any(kw in haystack for kw in BUILTIN_KEYWORDS):
        return "builtin"
    if name.strip():
        return "external"
    return "unknown"


def _list_macos_cameras_pyobjc() -> list[CameraInfo] | None:
    """Enumerate macOS cameras via PyObjC AVFoundation (matches OpenCV CAP_AVFOUNDATION order)."""
    try:
        import AVFoundation  # type: ignore[import-not-found]
    except Exception:
        return None

    try:
        video_devs = list(
            AVFoundation.AVCaptureDevice.devicesWithMediaType_(AVFoundation.AVMediaTypeVideo) or []
        )
        muxed_devs = list(
            AVFoundation.AVCaptureDevice.devicesWithMediaType_(AVFoundation.AVMediaTypeMuxed) or []
        )
        devices = video_devs + muxed_devs
        # CRITICAL: Match OpenCV cap_avfoundation_mac.mm exact device ordering!
        # OpenCV sorts (AVMediaTypeVideo + AVMediaTypeMuxed) by `uniqueID` ascending
        # before indexing `devices[cameraNum]`. Without this sort, FaceTime and iPhone
        # Continuity Camera indices are often swapped.
        devices.sort(key=lambda d: str(d.uniqueID() or ""))

        out: list[CameraInfo] = []
        for idx, dev in enumerate(devices):
            name = str(dev.localizedName() or f"Camera {idx}")
            model_id = str(dev.modelID() or "")
            unique_id = str(dev.uniqueID() or "")
            device_type = str(dev.deviceType() or "") if hasattr(dev, "deviceType") else ""
            is_cont = bool(dev.isContinuityCamera()) if hasattr(dev, "isContinuityCamera") else False
            is_virt = bool(dev.isVirtualDevice()) if hasattr(dev, "isVirtualDevice") else False
            kind = classify_camera(
                name,
                model_id,
                is_continuity=is_cont,
                is_virtual=is_virt,
                device_type=device_type,
            )
            out.append(
                CameraInfo(
                    index=idx,
                    name=name,
                    kind=kind,
                    unique_id=unique_id,
                    model_id=model_id,
                )
            )
        return out
    except Exception:
        return None


def _list_macos_cameras_ctypes() -> list[CameraInfo] | None:
    """Zero-dependency macOS AVFoundation camera enumeration via Objective-C runtime."""
    if platform.system() != "Darwin":
        return None
    try:
        objc = ctypes.cdll.LoadLibrary("/usr/lib/libobjc.A.dylib")
        ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/Foundation.framework/Foundation"
        )
        ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/AVFoundation.framework/AVFoundation"
        )

        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p

        msg_ptr = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", objc)
        )
        msg_ptr_ptr = ctypes.CFUNCTYPE(
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
        )(("objc_msgSend", objc))
        msg_ptr_str = ctypes.CFUNCTYPE(
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p
        )(("objc_msgSend", objc))
        msg_ptr_ulong = ctypes.CFUNCTYPE(
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong
        )(("objc_msgSend", objc))
        msg_ulong = ctypes.CFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", objc)
        )
        msg_cstr = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", objc)
        )
        msg_bool = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", objc)
        )
        msg_bool_sel = ctypes.CFUNCTYPE(
            ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
        )(("objc_msgSend", objc))

        ns_string_cls = objc.objc_getClass(b"NSString")
        av_dev_cls = objc.objc_getClass(b"AVCaptureDevice")
        if not ns_string_cls or not av_dev_cls:
            return None

        sel_str_utf8 = objc.sel_registerName(b"stringWithUTF8String:")
        sel_utf8 = objc.sel_registerName(b"UTF8String")
        sel_devs = objc.sel_registerName(b"devicesWithMediaType:")
        sel_count = objc.sel_registerName(b"count")
        sel_obj_at = objc.sel_registerName(b"objectAtIndex:")
        sel_loc_name = objc.sel_registerName(b"localizedName")
        sel_model_id = objc.sel_registerName(b"modelID")
        sel_unique_id = objc.sel_registerName(b"uniqueID")
        sel_dev_type = objc.sel_registerName(b"deviceType")
        sel_is_cont = objc.sel_registerName(b"isContinuityCamera")
        sel_is_virt = objc.sel_registerName(b"isVirtualDevice")
        sel_responds = objc.sel_registerName(b"respondsToSelector:")

        def to_py_str(ns_obj: int | None) -> str:
            if not ns_obj:
                return ""
            raw = msg_cstr(ns_obj, sel_utf8)
            return raw.decode("utf-8", errors="replace") if raw else ""

        raw_devs: list[tuple[str, int]] = []
        for fourcc in (b"vide", b"muxx"):
            media_type = msg_ptr_str(ns_string_cls, sel_str_utf8, fourcc)
            arr = msg_ptr_ptr(av_dev_cls, sel_devs, media_type)
            if not arr:
                continue
            cnt = msg_ulong(arr, sel_count)
            for i in range(cnt):
                dev = msg_ptr_ulong(arr, sel_obj_at, i)
                if not dev:
                    continue
                uid = to_py_str(msg_ptr(dev, sel_unique_id))
                raw_devs.append((uid, dev))

        # Match OpenCV cap_avfoundation_mac.mm sorting by uniqueID ascending
        raw_devs.sort(key=lambda item: item[0])

        out: list[CameraInfo] = []
        for idx, (unique_id, dev) in enumerate(raw_devs):
            name = to_py_str(msg_ptr(dev, sel_loc_name)) or f"Camera {idx}"
            model_id = to_py_str(msg_ptr(dev, sel_model_id))
            dev_type = (
                to_py_str(msg_ptr(dev, sel_dev_type))
                if msg_bool_sel(dev, sel_responds, sel_dev_type)
                else ""
            )
            is_cont = (
                bool(msg_bool(dev, sel_is_cont))
                if msg_bool_sel(dev, sel_responds, sel_is_cont)
                else False
            )
            is_virt = (
                bool(msg_bool(dev, sel_is_virt))
                if msg_bool_sel(dev, sel_responds, sel_is_virt)
                else False
            )
            kind = classify_camera(
                name,
                model_id,
                is_continuity=is_cont,
                is_virtual=is_virt,
                device_type=dev_type,
            )
            out.append(
                CameraInfo(
                    index=idx,
                    name=name,
                    kind=kind,
                    unique_id=unique_id,
                    model_id=model_id,
                )
            )
        return out
    except Exception:
        return None


def _is_v4l2_video_capture(dev_path: str) -> bool:
    """Check V4L2 device capabilities to skip metadata-only /dev/videoN nodes."""
    import fcntl

    # VIDIOC_QUERYCAP = _IOR('V', 0, struct v4l2_capability[104 bytes]) = 0x80685600
    vidioc_querycap = 0x80685600
    v4l2_cap_video_capture = 0x00000001
    v4l2_cap_device_caps = 0x80000000
    try:
        fd = os.open(dev_path, os.O_RDWR | os.O_NONBLOCK)
    except OSError:
        try:
            fd = os.open(dev_path, os.O_RDONLY | os.O_NONBLOCK)
        except OSError:
            return False
    try:
        buf = bytearray(104)
        fcntl.ioctl(fd, vidioc_querycap, buf)
        # struct v4l2_capability: driver[16], card[32], bus_info[32], version(u32), capabilities(u32), device_caps(u32)
        capabilities, device_caps = struct.unpack_from("<II", buf, 84)
        caps = device_caps if (capabilities & v4l2_cap_device_caps) else capabilities
        return bool(caps & v4l2_cap_video_capture)
    except OSError:
        return False
    finally:
        os.close(fd)


def _list_linux_cameras() -> list[CameraInfo]:
    """Enumerate V4L2 video capture devices on Linux."""
    v4l_root = Path("/sys/class/video4linux")
    if not v4l_root.exists():
        return []

    nodes: list[tuple[int, Path]] = []
    for entry in v4l_root.iterdir():
        if entry.name.startswith("video") and entry.name[5:].isdigit():
            nodes.append((int(entry.name[5:]), entry))
    nodes.sort(key=lambda item: item[0])

    out: list[CameraInfo] = []
    for idx, entry in nodes:
        dev_path = f"/dev/video{idx}"
        if not os.path.exists(dev_path) or not _is_v4l2_video_capture(dev_path):
            continue
        name_file = entry / "name"
        name = name_file.read_text(encoding="utf-8", errors="replace").strip() if name_file.exists() else f"Camera {idx}"
        kind = classify_camera(name)
        out.append(CameraInfo(index=idx, name=name, kind=kind, unique_id=dev_path))
    return out


def _probe_opencv_cameras(max_probe: int = 6) -> list[CameraInfo]:
    """Fallback OpenCV index probe for platforms without native enumeration."""
    out: list[CameraInfo] = []
    backend = cv2.CAP_AVFOUNDATION if platform.system() == "Darwin" else cv2.CAP_ANY
    for idx in range(max_probe):
        cap = cv2.VideoCapture(idx, backend)
        if cap.isOpened():
            out.append(CameraInfo(index=idx, name=f"Camera {idx}", kind="unknown"))
        cap.release()
    return out


def list_cameras(max_probe: int = 6) -> list[CameraInfo]:
    """Return available cameras in OpenCV-compatible index order."""
    sys_name = platform.system()
    if sys_name == "Darwin":
        cams = _list_macos_cameras_pyobjc()
        if cams is not None:
            return cams
        cams = _list_macos_cameras_ctypes()
        if cams is not None:
            return cams
        return _probe_opencv_cameras(max_probe=max_probe)
    if sys_name == "Linux":
        return _list_linux_cameras()
    return _probe_opencv_cameras(max_probe=max_probe)


def rank_cameras(
    cameras: Sequence[CameraInfo],
    *,
    prefer: str = "builtin",
    allow_continuity: bool = False,
    allow_virtual: bool = False,
) -> list[CameraInfo]:
    """Filter and sort cameras by deployment preference."""
    filtered = [
        cam
        for cam in cameras
        if (allow_continuity or cam.kind != "continuity")
        and (allow_virtual or cam.kind != "virtual")
    ]
    if prefer == "external":
        priority = {"external": 0, "builtin": 1, "unknown": 2, "continuity": 3, "virtual": 4}
    else:
        priority = {"builtin": 0, "external": 1, "unknown": 2, "continuity": 3, "virtual": 4}
    return sorted(filtered, key=lambda c: (priority.get(c.kind, 9), c.index))


def format_camera_list(cameras: Sequence[CameraInfo]) -> str:
    if not cameras:
        return "  (no cameras detected)"
    return "\n".join(f"  {cam.label()}" for cam in cameras)


def resolve_camera_source(
    source: str = "auto",
    *,
    camera_name: str | None = None,
    prefer: str = "builtin",
    allow_continuity: bool = False,
    allow_virtual: bool = False,
) -> tuple[int | str, CameraInfo | None, list[CameraInfo]]:
    """Resolve CLI --source / --camera-name into an OpenCV source, selected CameraInfo, and full list."""
    if camera_name:
        cameras = list_cameras()
        needle = camera_name.strip().lower()
        for cam in cameras:
            if needle in cam.name.lower() or needle in cam.model_id.lower():
                return cam.index, cam, cameras
        raise RuntimeError(
            f"No camera matching '{camera_name}' was found.\nAvailable cameras:\n{format_camera_list(cameras)}"
        )

    if source.strip().lower() == "auto":
        cameras = list_cameras()
        ranked = rank_cameras(
            cameras,
            prefer=prefer,
            allow_continuity=allow_continuity,
            allow_virtual=allow_virtual,
        )
        if ranked:
            return ranked[0].index, ranked[0], cameras
        if cameras:
            # All detected cameras were Continuity/Virtual; warn caller via CameraInfo.kind
            fallback = rank_cameras(
                cameras, prefer=prefer, allow_continuity=True, allow_virtual=True
            )[0]
            return fallback.index, fallback, cameras
        return 0, None, cameras

    if source.isdigit():
        idx = int(source)
        cameras = list_cameras()
        match = next((c for c in cameras if c.index == idx), None)
        return idx, match, cameras

    # Video file path or RTSP/HTTP URL
    return source, None, []


def open_video_capture(source: int | str, width: int = 1280, height: int = 720) -> cv2.VideoCapture:
    """Open an OpenCV VideoCapture using the optimal platform backend."""
    if isinstance(source, int):
        if platform.system() == "Darwin":
            cap = cv2.VideoCapture(source, cv2.CAP_AVFOUNDATION)
            if not cap.isOpened():
                cap = cv2.VideoCapture(source)
        elif platform.system() == "Linux":
            cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
            if not cap.isOpened():
                cap = cv2.VideoCapture(source)
        else:
            cap = cv2.VideoCapture(source)
        if width > 0:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height > 0:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        return cap
    return cv2.VideoCapture(source)
