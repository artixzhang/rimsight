"""Non-blocking asynchronous recorder for 3D JSONL telemetry, MP4 video, and ReplaySource RGB-D .npz."""

from __future__ import annotations

import json
import queue
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..config import RecordingConfig
from ..sources.base import CameraIntrinsics


def _sanitize_tag(tag: str | None) -> str:
    if not tag:
        return ""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", tag.strip()).strip("_")
    return cleaned[:40]


@dataclass
class _RecordItem:
    payload: dict[str, Any]
    color_bgr: np.ndarray | None
    right_bgr: np.ndarray | None
    depth_m: np.ndarray | None
    intrinsics: CameraIntrinsics | None
    stereo_baseline_m: float | None
    gravity_opt: np.ndarray | None


class AsyncRecorder:
    """Background-thread session recorder engineered never to stall the >=50 Hz perception loop."""

    def __init__(self, cfg: RecordingConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else RecordingConfig()
        self._lock = threading.Lock()
        self._active: bool = False
        self._session_name: str | None = None
        self._session_dir: Path | None = None
        self._start_wall: float = 0.0
        self._frames_written: int = 0
        self._frames_enqueued: int = 0
        self._dropped_frames: int = 0
        self._record_video: bool = True
        self._record_stereo: bool = True
        self._record_annotated: bool = False
        self._record_rgbd: bool = False
        self._rgbd_stride: int = 1
        self._fps: float = 30.0
        self._config_snapshot: dict[str, Any] | None = None
        self._camera_label: str = ""
        self._queue: queue.Queue[_RecordItem | None] | None = None
        self._worker: threading.Thread | None = None

    @property
    def active(self) -> bool:
        with self._lock:
            return self._active

    @property
    def needs_annotated_frame(self) -> bool:
        with self._lock:
            return self._active and self._record_video and self._record_annotated

    @property
    def needs_raw_frame(self) -> bool:
        with self._lock:
            return self._active and ((self._record_video and not self._record_annotated) or self._record_rgbd)

    def status(self) -> dict[str, Any]:
        with self._lock:
            elapsed = (time.time() - self._start_wall) if self._active else 0.0
            return {
                "active": bool(self._active),
                "session": self._session_name,
                "session_dir": str(self._session_dir) if self._session_dir else None,
                "frames": int(self._frames_written),
                "dropped": int(self._dropped_frames),
                "elapsed_s": round(elapsed, 2),
                "record_video": bool(self._record_video),
                "record_stereo": bool(self._record_stereo),
                "record_rgbd": bool(self._record_rgbd),
            }

    def compact_status(self) -> dict[str, Any]:
        """Lightweight recording block embedded in high-frequency broadcast packets."""
        with self._lock:
            return {
                "active": bool(self._active),
                "session": self._session_name,
                "frames": int(self._frames_written),
            }

    def start(
        self,
        *,
        tag: str | None = None,
        output_dir: str | Path | None = None,
        record_video: bool | None = None,
        record_stereo: bool | None = None,
        record_annotated: bool | None = None,
        record_rgbd: bool | None = None,
        rgbd_stride: int | None = None,
        fps: float = 30.0,
        config_snapshot: dict[str, Any] | None = None,
        camera_label: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            if self._active:
                return {
                    "ok": True,
                    "already_active": True,
                    "session": self._session_name,
                    "session_dir": str(self._session_dir),
                }

            root = Path(output_dir if output_dir is not None else self.cfg.output_dir).expanduser()
            ts_str = time.strftime("%Y%m%d_%H%M%S")
            safe_tag = _sanitize_tag(tag)
            session_name = f"{ts_str}_{safe_tag}" if safe_tag else ts_str
            session_dir = root / session_name
            # Ensure uniqueness if restarted within the same second
            suffix = 1
            while session_dir.exists():
                session_name = f"{ts_str}_{safe_tag}_{suffix}" if safe_tag else f"{ts_str}_{suffix}"
                session_dir = root / session_name
                suffix += 1
            session_dir.mkdir(parents=True, exist_ok=True)

            self._record_video = self.cfg.record_video if record_video is None else bool(record_video)
            self._record_stereo = self.cfg.record_stereo if record_stereo is None else bool(record_stereo)
            self._record_annotated = (
                self.cfg.record_annotated if record_annotated is None else bool(record_annotated)
            )
            self._record_rgbd = self.cfg.record_rgbd if record_rgbd is None else bool(record_rgbd)
            self._rgbd_stride = max(1, int(self.cfg.rgbd_stride if rgbd_stride is None else rgbd_stride))
            self._fps = max(1.0, float(fps))
            self._config_snapshot = config_snapshot
            self._camera_label = camera_label

            if self._record_rgbd:
                (session_dir / "rgbd").mkdir(exist_ok=True)

            self._session_name = session_name
            self._session_dir = session_dir
            self._start_wall = time.time()
            self._frames_written = 0
            self._frames_enqueued = 0
            self._dropped_frames = 0
            self._queue = queue.Queue(maxsize=max(16, int(self.cfg.max_queue_size)))
            self._active = True

            meta = {
                "session": session_name,
                "started_at": self._start_wall,
                "started_iso": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(self._start_wall)),
                "camera": self._camera_label,
                "target_fps": self._fps,
                "record_video": self._record_video,
                "record_stereo": self._record_stereo,
                "record_annotated": self._record_annotated,
                "record_rgbd": self._record_rgbd,
                "rgbd_stride": self._rgbd_stride,
                "config": self._config_snapshot,
            }
            (session_dir / "session_meta.json").write_text(
                json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
            )

            q_ref = self._queue
            self._worker = threading.Thread(
                target=self._run_writer,
                args=(session_dir, q_ref),
                name=f"rimsight-rec-{session_name}",
                daemon=True,
            )
            self._worker.start()

            return {
                "ok": True,
                "already_active": False,
                "session": session_name,
                "session_dir": str(session_dir),
            }

    def push(
        self,
        payload: dict[str, Any],
        *,
        color_bgr: np.ndarray | None = None,
        right_bgr: np.ndarray | None = None,
        depth_m: np.ndarray | None = None,
        intrinsics: CameraIntrinsics | None = None,
        stereo_baseline_m: float | None = None,
        gravity_opt: np.ndarray | None = None,
    ) -> None:
        """Non-blocking frame submission; drops frame if disk queue saturates."""
        with self._lock:
            if not self._active or self._queue is None:
                return
            q_ref = self._queue
            need_img = self._record_video or self._record_rgbd
            need_right = (self._record_video and self._record_stereo) or self._record_rgbd
            need_rgbd = self._record_rgbd and (self._frames_enqueued % self._rgbd_stride == 0)
            self._frames_enqueued += 1

        item = _RecordItem(
            payload=dict(payload),
            color_bgr=color_bgr.copy() if (need_img and color_bgr is not None) else None,
            right_bgr=right_bgr.copy() if (need_right and right_bgr is not None) else None,
            depth_m=depth_m.copy() if (need_rgbd and depth_m is not None) else None,
            intrinsics=intrinsics,
            stereo_baseline_m=stereo_baseline_m,
            gravity_opt=np.asarray(gravity_opt, dtype=np.float64).copy() if gravity_opt is not None else None,
        )
        try:
            q_ref.put_nowait(item)
        except queue.Full:
            with self._lock:
                self._dropped_frames += 1

    def stop(self) -> dict[str, Any]:
        with self._lock:
            if not self._active:
                return {"ok": True, "was_active": False, "session": None}
            self._active = False
            q_ref = self._queue
            worker = self._worker
            session_name = self._session_name
            session_dir = self._session_dir
            start_wall = self._start_wall

        if q_ref is not None:
            # Sentinel to flush & exit worker cleanly
            while True:
                try:
                    q_ref.put(None, timeout=0.2)
                    break
                except queue.Full:
                    try:
                        q_ref.get_nowait()
                    except queue.Empty:
                        pass
        if worker is not None:
            worker.join(timeout=10.0)

        end_wall = time.time()
        duration_s = max(end_wall - start_wall, 1e-6)
        with self._lock:
            frames = self._frames_written
            dropped = self._dropped_frames
            self._queue = None
            self._worker = None

        if session_dir is not None and session_dir.exists():
            meta_path = session_dir / "session_meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
            meta.update(
                {
                    "stopped_at": end_wall,
                    "stopped_iso": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(end_wall)),
                    "duration_s": round(duration_s, 3),
                    "frames_written": frames,
                    "dropped_frames": dropped,
                    "avg_fps": round(frames / duration_s, 2),
                }
            )
            meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

        return {
            "ok": True,
            "was_active": True,
            "session": session_name,
            "session_dir": str(session_dir) if session_dir else None,
            "frames_written": frames,
            "dropped_frames": dropped,
            "duration_s": round(duration_s, 3),
            "avg_fps": round(frames / duration_s, 2),
        }

    def _run_writer(self, session_dir: Path, q_ref: queue.Queue[_RecordItem | None]) -> None:
        jsonl_path = session_dir / "frames.jsonl"
        video_writer: cv2.VideoWriter | None = None
        right_writer: cv2.VideoWriter | None = None
        root_intr_written = False
        rgbd_intr_written = False
        rgbd_idx = 0

        try:
            with jsonl_path.open("w", encoding="utf-8", buffering=1) as fp:
                while True:
                    item = q_ref.get()
                    if item is None:
                        break
                    fp.write(json.dumps(item.payload, separators=(",", ":"), ensure_ascii=False) + "\n")

                    if not root_intr_written and item.intrinsics is not None:
                        intr_dict = item.intrinsics.to_dict()
                        if item.stereo_baseline_m is not None:
                            intr_dict["stereo_baseline_m"] = round(float(item.stereo_baseline_m), 6)
                        (session_dir / "intrinsics.json").write_text(
                            json.dumps(intr_dict, indent=2), encoding="utf-8"
                        )
                        root_intr_written = True

                    if self._record_video and item.color_bgr is not None:
                        if video_writer is None:
                            h, w = item.color_bgr.shape[:2]
                            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                            video_writer = cv2.VideoWriter(
                                str(session_dir / "video.mp4"), fourcc, self._fps, (w, h)
                            )
                        video_writer.write(item.color_bgr)

                    if self._record_video and self._record_stereo and item.right_bgr is not None:
                        if right_writer is None:
                            rh, rw = item.right_bgr.shape[:2]
                            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                            right_writer = cv2.VideoWriter(
                                str(session_dir / "right.mp4"), fourcc, self._fps, (rw, rh)
                            )
                        right_writer.write(item.right_bgr)

                    if self._record_rgbd and item.color_bgr is not None and item.intrinsics is not None:
                        if not rgbd_intr_written:
                            intr_dict = item.intrinsics.to_dict()
                            if item.stereo_baseline_m is not None:
                                intr_dict["stereo_baseline_m"] = round(float(item.stereo_baseline_m), 6)
                            (session_dir / "rgbd" / "intrinsics.json").write_text(
                                json.dumps(intr_dict, indent=2), encoding="utf-8"
                            )
                            rgbd_intr_written = True
                        rgbd_idx += 1
                        out_npz = session_dir / "rgbd" / f"frame_{rgbd_idx:06d}.npz"
                        save_kwargs: dict[str, Any] = {
                            "color_bgr": item.color_bgr,
                            "K": item.intrinsics.K,
                            "timestamp_ns": np.int64(item.payload.get("timestamp_ns", 0)),
                        }
                        if item.depth_m is not None:
                            save_kwargs["depth_m"] = item.depth_m
                        if item.right_bgr is not None:
                            save_kwargs["right_bgr"] = item.right_bgr
                        if item.stereo_baseline_m is not None:
                            save_kwargs["stereo_baseline_m"] = np.float64(item.stereo_baseline_m)
                        if item.gravity_opt is not None:
                            save_kwargs["gravity_opt"] = item.gravity_opt.astype(np.float64)
                        np.savez(out_npz, **save_kwargs)

                    with self._lock:
                        self._frames_written += 1
        finally:
            if video_writer is not None:
                video_writer.release()
            if right_writer is not None:
                right_writer.release()
