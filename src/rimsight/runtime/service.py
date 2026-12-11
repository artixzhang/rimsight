"""Headless multi-threaded RimSight background publishing, recording, and remote-control service."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Callable

import zmq

from ..config import RimSightConfig, save_config
from ..geometry.pnp import draw_3d_overlays
from ..perception.ball import draw_ball_detections
from ..perception.hoop import describe_device, draw_detections
from ..pipeline import Scene3DPipeline, SceneFrame
from ..sources import CameraProvider, RGBDFrame, create_camera_source
from .publishers import PublisherHub
from .recorder import AsyncRecorder
from .target_selector import BroadcastTargetSelector


class RimSightService:
    """Decoupled >=50 Hz capture -> 3D perception -> ZMQ/UDP broadcast -> async record -> RPC control service."""

    def __init__(
        self,
        cfg: RimSightConfig,
        *,
        config_path: Path | None = None,
        provider: CameraProvider | None = None,
        pipeline: Scene3DPipeline | None = None,
        on_frame: Callable[[RGBDFrame, SceneFrame, dict[str, Any]], None] | None = None,
        on_restart_requested: Callable[[], None] | None = None,
        replay_loop: bool = False,
        replay_realtime: bool = False,
    ) -> None:
        self.cfg = cfg
        self.config_path = config_path
        self._external_provider = provider
        self.provider: CameraProvider | None = provider
        self.pipeline: Scene3DPipeline | None = pipeline
        self.publishers = PublisherHub(cfg.network)
        self.recorder = AsyncRecorder(cfg.recording)
        self.target_selector = BroadcastTargetSelector()
        self._on_frame = on_frame
        self._on_restart_requested = on_restart_requested
        self.replay_loop = bool(replay_loop)
        self.replay_realtime = bool(replay_realtime)

        self._stop_event = threading.Event()
        self._cfg_lock = threading.RLock()
        self._provider_lock = threading.Lock()
        self._cap_cmd_lock = threading.Lock()
        self._cap_cmd: tuple[str, Any, threading.Event, dict[str, Any]] | None = None
        self._mailbox_cond = threading.Condition()
        self._latest_rgbd: RGBDFrame | None = None
        self._capture_eof: bool = False

        self._state_lock = threading.Lock()
        self._latest_scene: SceneFrame | None = None
        self._latest_payload: dict[str, Any] | None = None
        self._latest_color_bgr: Any = None
        self._latest_depth_m: Any = None
        self._seq: int = 0
        self._smooth_fps: float = 0.0
        self._smooth_cap_ms: float = 0.0
        self._smooth_infer_ms: float = 0.0
        self._smooth_lat_source: str = "software"
        self._smooth_lat_total_ms: float = 0.0
        self._smooth_lat_cam_ms: float | None = None
        self._smooth_lat_queue_ms: float = 0.0
        self._smooth_lat_pre_ms: float = 0.0
        self._smooth_lat_hoop_ms: float = 0.0
        self._smooth_lat_ball_ms: float = 0.0
        self._smooth_lat_3d_ms: float = 0.0
        self._smooth_lat_pub_ms: float = 0.0
        self._started_at: float = 0.0

        self._capture_thread: threading.Thread | None = None
        self._infer_thread: threading.Thread | None = None
        self._control_thread: threading.Thread | None = None

    @property
    def control_endpoint(self) -> str | None:
        if not self.cfg.network.control_enabled:
            return None
        return f"zmq-rep+tcp://{self.cfg.network.control_bind}:{self.cfg.network.control_port}"

    def start(self) -> None:
        """Open camera, models, publishers, optional auto-recording, and start worker threads."""
        self._stop_event.clear()
        self._capture_eof = False
        self._latest_rgbd = None
        self._seq = 0
        self._smooth_fps = 0.0
        self._smooth_cap_ms = 0.0
        self._smooth_infer_ms = 0.0
        self._smooth_lat_source = "software"
        self._smooth_lat_total_ms = 0.0
        self._smooth_lat_cam_ms = None
        self._smooth_lat_queue_ms = 0.0
        self._smooth_lat_pre_ms = 0.0
        self._smooth_lat_hoop_ms = 0.0
        self._smooth_lat_ball_ms = 0.0
        self._smooth_lat_3d_ms = 0.0
        self._smooth_lat_pub_ms = 0.0
        self._started_at = time.time()
        self.target_selector.reset()

        if self.pipeline is None:
            self.pipeline = Scene3DPipeline(self.cfg)
        if self.provider is None:
            self.provider = create_camera_source(
                self.cfg.camera,
                replay_loop=self.replay_loop,
                replay_realtime=self.replay_realtime,
            )

        # Open & run the camera provider exclusively on ONE persistent capture thread
        # (strict single-thread affinity prevents ZED SDK / Jetson CUDA context crashes on reopen).
        init_done = threading.Event()
        init_err: list[BaseException] = []
        self._capture_thread = threading.Thread(
            target=self._capture_loop,
            args=(init_done, init_err),
            name="rimsight-capture",
            daemon=True,
        )
        self._capture_thread.start()
        init_done.wait()
        if init_err:
            self._stop_event.set()
            self._capture_thread.join(timeout=3.0)
            raise init_err[0]

        self.publishers.open()
        if self.cfg.recording.auto_start:
            self.start_recording()

        self._infer_thread = threading.Thread(
            target=self._infer_loop, name="rimsight-infer", daemon=True
        )
        self._infer_thread.start()

        if self.cfg.network.control_enabled:
            self._control_thread = threading.Thread(
                target=self._control_loop, name="rimsight-control", daemon=True
            )
            self._control_thread.start()

    def stop(self) -> None:
        """Gracefully stop all threads, flush active recordings, and release sockets/camera."""
        self._stop_event.set()
        with self._mailbox_cond:
            self._mailbox_cond.notify_all()

        for th in (self._capture_thread, self._infer_thread, self._control_thread):
            if th is not None and th.is_alive():
                th.join(timeout=4.0)

        if self.recorder.active:
            self.recorder.stop()
        self.publishers.close()
        if self.provider is not None:
            try:
                self.provider.close()
            except Exception:
                pass
            if self._external_provider is None:
                self.provider = None

    def wait_until_done(self) -> None:
        """Block until stopped via signal/stop() or finite replay stream reaches EOF."""
        while not self._stop_event.is_set():
            if self._infer_thread is not None and not self._infer_thread.is_alive():
                break
            time.sleep(0.1)

    def get_status(self) -> dict[str, Any]:
        with self._state_lock:
            seq = self._seq
            fps = self._smooth_fps
            cap_ms = self._smooth_cap_ms
            infer_ms = self._smooth_infer_ms
            latency = {
                "total_ms": round(self._smooth_lat_total_ms, 1),
                "source": self._smooth_lat_source,
                "cam_ms": round(self._smooth_lat_cam_ms, 1) if self._smooth_lat_cam_ms is not None else None,
                "queue_ms": round(self._smooth_lat_queue_ms, 1),
                "pre_ms": round(self._smooth_lat_pre_ms, 1),
                "hoop_ms": round(self._smooth_lat_hoop_ms, 1),
                "ball_ms": round(self._smooth_lat_ball_ms, 1),
                "solve_3d_ms": round(self._smooth_lat_3d_ms, 1),
                "infer_ms": round(infer_ms, 1),
                "pub_ms": round(self._smooth_lat_pub_ms, 1),
                "cap_ms": round(cap_ms, 1),
            }
            latest = self._latest_payload
        with self._cfg_lock:
            mode = self.cfg.detection.mode
            solver = self.cfg.solver.mode
        return {
            "ok": True,
            "running": not self._stop_event.is_set(),
            "uptime_s": round(max(0.0, time.time() - self._started_at), 2) if self._started_at else 0.0,
            "fps": round(fps, 2),
            "cap_ms": round(cap_ms, 1),
            "infer_ms": round(infer_ms, 1),
            "latency": latency,
            "seq": int(seq),
            "camera": self.provider.label if self.provider is not None else None,
            "device": describe_device(self.pipeline.active_device) if self.pipeline is not None else None,
            "detection_mode": mode,
            "solver_mode": solver,
            "endpoints": self.publishers.endpoints,
            "control_endpoint": self.control_endpoint,
            "recording": self.recorder.status(),
            "basket_status": latest.get("basket_status") if latest else "missing",
            "ball_status": latest.get("ball_status") if latest else "missing",
        }

    def get_latest_snapshot(self) -> tuple[Any, Any, SceneFrame | None, dict[str, Any] | None]:
        """Thread-safe snapshot of latest (color_bgr, depth_m, SceneFrame, payload) for Web UI."""
        with self._state_lock:
            return (
                self._latest_color_bgr,
                self._latest_depth_m,
                self._latest_scene,
                self._latest_payload,
            )

    def start_recording(
        self,
        *,
        tag: str | None = None,
        record_video: bool | None = None,
        record_stereo: bool | None = None,
        record_annotated: bool | None = None,
        record_rgbd: bool | None = None,
        rgbd_stride: int | None = None,
    ) -> dict[str, Any]:
        with self._cfg_lock:
            cfg_snap = self.cfg.to_dict()
        fps = self.provider.fps if self.provider is not None else float(self.cfg.camera.fps or 30.0)
        cam_label = self.provider.label if self.provider is not None else ""
        return self.recorder.start(
            tag=tag,
            record_video=record_video,
            record_stereo=record_stereo,
            record_annotated=record_annotated,
            record_rgbd=record_rgbd,
            rgbd_stride=rgbd_stride,
            fps=fps,
            config_snapshot=cfg_snap,
            camera_label=cam_label,
        )

    def stop_recording(self) -> dict[str, Any]:
        return self.recorder.stop()

    def patch_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(patch, dict):
            return {"ok": False, "error": "patch must be a JSON object"}
        with self._cfg_lock:
            self.cfg.apply_patch(patch)
            if self.provider is not None and hasattr(self.provider, "cfg"):
                self.provider.cfg = self.cfg.camera
            if self.pipeline is not None:
                self.pipeline.sync_from_config()
            updated = self.cfg.to_dict()
        return {"ok": True, "config": updated}

    def save_current_config(self, path: str | None = None) -> dict[str, Any]:
        target = Path(path).expanduser() if path else (self.config_path or Path("configs/rimsight.yaml"))
        with self._cfg_lock:
            saved = save_config(self.cfg, target)
        return {"ok": True, "path": str(saved)}

    def handle_control_request(self, req: dict[str, Any]) -> dict[str, Any]:
        """Dispatch a JSON control RPC request (shared by ZMQ REP and Phase 5 Web REST API)."""
        if not isinstance(req, dict):
            return {"ok": False, "error": "request must be a JSON object"}
        cmd = str(req.get("cmd", "")).strip().lower()

        if cmd == "ping":
            return {"ok": True, "pong": True, "timestamp": time.time()}
        if cmd == "status":
            return self.get_status()
        if cmd == "record_start":
            return self.start_recording(
                tag=req.get("tag"),
                record_video=req.get("record_video"),
                record_stereo=req.get("record_stereo"),
                record_annotated=req.get("record_annotated"),
                record_rgbd=req.get("record_rgbd"),
                rgbd_stride=req.get("rgbd_stride"),
            )
        if cmd == "record_stop":
            return self.stop_recording()
        if cmd == "get_config":
            with self._cfg_lock:
                return {"ok": True, "config": self.cfg.to_dict()}
        if cmd == "patch_config":
            return self.patch_config(req.get("patch") or {})
        if cmd == "save_config":
            return self.save_current_config(req.get("path"))
        if cmd == "reset_trackers":
            with self._cfg_lock:
                if self.pipeline is not None:
                    self.pipeline.reset_trackers()
                self.target_selector.reset()
            return {"ok": True}
        if cmd == "get_camera_settings":
            return self.get_camera_settings()
        if cmd == "patch_camera_settings":
            return self.patch_camera_settings(
                req.get("patch") or {}, reopen=bool(req.get("reopen", False))
            )
        if cmd == "reset_camera_settings":
            return self.reset_camera_settings(
                section=req.get("section"), reopen=bool(req.get("reopen", False))
            )
        if cmd == "save_camera_settings":
            return self.save_camera_settings(req.get("path"))
        return {"ok": False, "error": f"unknown command '{cmd}'"}

    def _dispatch_capture_cmd(self, action: str, payload: Any = None) -> dict[str, Any]:
        """Run a provider lifecycle command (reopen/switch) on the persistent capture thread."""
        if self._capture_thread is None or not self._capture_thread.is_alive():
            return {"ok": False, "error": "capture thread is not running"}
        done = threading.Event()
        result: dict[str, Any] = {}
        with self._cap_cmd_lock:
            self._cap_cmd = (action, payload, done, result)
        if not done.wait(timeout=30.0):
            return {"ok": False, "error": f"camera {action} timed out"}
        return result

    def _reopen_active_provider(self) -> dict[str, Any]:
        """Close and reopen the current provider on the same capture thread, serialized with GPU inference."""
        with self._provider_lock:
            if self.provider is None:
                return {"ok": False, "error": "no active camera provider"}
            res = self._dispatch_capture_cmd("reopen")
            if res.get("ok") and (self._infer_thread is None or not self._infer_thread.is_alive()):
                self._infer_thread = threading.Thread(
                    target=self._infer_loop, name="rimsight-infer", daemon=True
                )
                self._infer_thread.start()
            return res

    def get_camera_settings(self) -> dict[str, Any]:
        """Return backend-specific hardware settings schema & values (None if backend has none)."""
        prov = self.provider
        if prov is None:
            return {"ok": True, "backend": self.cfg.camera.backend, "schema": None}
        return {"ok": True, "backend": prov.backend_name, "schema": prov.get_settings_schema()}

    def patch_camera_settings(
        self, patch: dict[str, Any], *, reopen: bool = False
    ) -> dict[str, Any]:
        """Apply backend-specific settings live; optionally reopen camera in-place when init params changed."""
        if not isinstance(patch, dict):
            return {"ok": False, "error": "patch must be a JSON object"}
        prov = self.provider
        if prov is None:
            return {"ok": False, "error": "no active camera provider"}
        with self._cfg_lock:
            res = prov.apply_settings(patch)
        needs_reopen = bool(res.get("requires_reopen", False))
        reopened = False
        restarting = False
        if reopen and (needs_reopen or bool(res.get("changed"))):
            # ZED SDK 5.0.x on Jetson can SIGSEGV inside libsl_zed.so on in-process NEURAL reopen;
            # persist standalone profile and cleanly self-exec into a fresh CUDA/TensorRT process when available.
            if prov.backend_name == "zed" and self._on_restart_requested is not None:
                prov.save_settings()
                restarting = True
                needs_reopen = False
                cb = self._on_restart_requested
                threading.Timer(0.2, cb).start()
            else:
                rp = self._reopen_active_provider()
                if not rp.get("ok"):
                    return rp
                reopened = True
                needs_reopen = False
        return {
            "ok": True,
            "backend": prov.backend_name,
            "changed": res.get("changed", []),
            "requires_reopen": needs_reopen,
            "reopened": reopened,
            "restarting": restarting,
            "schema": prov.get_settings_schema(),
        }

    def reset_camera_settings(
        self, *, section: str | None = None, reopen: bool = False
    ) -> dict[str, Any]:
        """Reset backend-specific hardware settings (e.g. ISP image defaults)."""
        prov = self.provider
        if prov is None:
            return {"ok": False, "error": "no active camera provider"}
        with self._cfg_lock:
            res = prov.reset_settings(section)
        needs_reopen = bool(res.get("requires_reopen", False))
        reopened = False
        restarting = False
        if reopen and needs_reopen:
            if prov.backend_name == "zed" and self._on_restart_requested is not None:
                prov.save_settings()
                restarting = True
                needs_reopen = False
                cb = self._on_restart_requested
                threading.Timer(0.2, cb).start()
            else:
                rp = self._reopen_active_provider()
                if not rp.get("ok"):
                    return rp
                reopened = True
                needs_reopen = False
        return {
            "ok": True,
            "backend": prov.backend_name,
            "requires_reopen": needs_reopen,
            "reopened": reopened,
            "restarting": restarting,
            "schema": prov.get_settings_schema(),
        }

    def save_camera_settings(self, path: str | None = None) -> dict[str, Any]:
        """Persist backend-specific camera settings to its standalone YAML profile."""
        prov = self.provider
        if prov is None:
            return {"ok": False, "error": "no active camera provider"}
        saved = prov.save_settings(path)
        if saved is None:
            return {"ok": False, "error": f"backend '{prov.backend_name}' has no standalone settings file"}
        return {"ok": True, "backend": prov.backend_name, "path": saved}

    def switch_camera(self, camera_patch: dict[str, Any]) -> dict[str, Any]:
        """Hot-switch camera backend/source/resolution on the persistent capture thread."""
        if not isinstance(camera_patch, dict):
            return {"ok": False, "error": "camera_patch must be a dict"}
        with self._provider_lock:
            with self._cfg_lock:
                cand_cfg = RimSightConfig.from_dict(self.cfg.to_dict())
                cand_cfg.apply_patch({"camera": camera_patch})
            try:
                new_provider = create_camera_source(
                    cand_cfg.camera,
                    replay_loop=True,
                    replay_realtime=True,
                )
            except Exception as exc:
                return {"ok": False, "error": str(exc)}

            res = self._dispatch_capture_cmd("switch", (new_provider, cand_cfg.camera))
            if res.get("ok") and (self._infer_thread is None or not self._infer_thread.is_alive()):
                self._infer_thread = threading.Thread(
                    target=self._infer_loop, name="rimsight-infer", daemon=True
                )
                self._infer_thread.start()
            return res

    def _handle_capture_cmd(
        self, action: str, payload: Any, result: dict[str, Any]
    ) -> None:
        if action == "reopen":
            prov = self.provider
            if prov is None:
                result.update({"ok": False, "error": "no active camera provider"})
                return
            with self._cfg_lock:
                try:
                    prov.close()
                except Exception:
                    pass
                time.sleep(0.15)
                try:
                    prov.open()
                except Exception as exc:
                    result.update({"ok": False, "error": str(exc)})
                    return
                if self.pipeline is not None:
                    self.pipeline.reset_trackers()
                self.target_selector.reset()
            with self._mailbox_cond:
                self._latest_rgbd = None
                self._capture_eof = False
            result.update({"ok": True, "camera": prov.label})
            return

        if action == "switch":
            new_provider, new_cam_cfg = payload
            old_provider = self.provider
            with self._cfg_lock:
                if old_provider is not None:
                    try:
                        old_provider.close()
                    except Exception:
                        pass
                    time.sleep(0.15)
                try:
                    new_provider.open()
                except Exception as exc:
                    if old_provider is not None:
                        try:
                            old_provider.open()
                        except Exception:
                            pass
                    result.update({"ok": False, "error": str(exc)})
                    return
                self.cfg.camera = new_cam_cfg
                self.provider = new_provider
                self._external_provider = None
                if self.pipeline is not None:
                    self.pipeline.reset_trackers()
                self.target_selector.reset()
            with self._mailbox_cond:
                self._latest_rgbd = None
                self._capture_eof = False
            result.update(
                {
                    "ok": True,
                    "camera": new_provider.label,
                    "config": self.cfg.to_dict()["camera"],
                }
            )

    def _capture_loop(
        self, init_done: threading.Event, init_err: list[BaseException]
    ) -> None:
        try:
            assert self.provider is not None
            self.provider.open()
        except BaseException as exc:
            init_err.append(exc)
            init_done.set()
            return
        init_done.set()

        try:
            while not self._stop_event.is_set():
                # Check for pending lifecycle command (reopen / switch) to run on THIS thread
                cmd = None
                with self._cap_cmd_lock:
                    if self._cap_cmd is not None:
                        cmd = self._cap_cmd
                        self._cap_cmd = None
                if cmd is not None:
                    action, payload, done_ev, res_box = cmd
                    try:
                        self._handle_capture_cmd(action, payload, res_box)
                    except Exception as exc:
                        res_box.update({"ok": False, "error": str(exc)})
                    finally:
                        done_ev.set()
                    continue

                provider = self.provider
                if provider is None:
                    time.sleep(0.01)
                    continue

                tc0 = time.perf_counter()
                frame = provider.read()
                tc1 = time.perf_counter()
                cap_ms = (tc1 - tc0) * 1000.0
                if frame is None:
                    if provider.is_live:
                        time.sleep(0.002)
                        continue
                    with self._mailbox_cond:
                        self._capture_eof = True
                        self._mailbox_cond.notify_all()
                    # Stay alive briefly to service potential hot-switch commands, or exit if non-looping
                    time.sleep(0.05)
                    if not self.replay_loop:
                        break
                    continue

                frame.captured_mono_s = tc1
                frame.capture_ms = cap_ms
                with self._state_lock:
                    self._smooth_cap_ms = (
                        cap_ms if self._smooth_cap_ms == 0.0 else 0.85 * self._smooth_cap_ms + 0.15 * cap_ms
                    )
                with self._mailbox_cond:
                    self._latest_rgbd = frame
                    self._mailbox_cond.notify()
        finally:
            if self.provider is not None:
                try:
                    self.provider.close()
                except Exception:
                    pass

    def _infer_loop(self) -> None:
        assert self.pipeline is not None
        last_t = time.perf_counter()

        while not self._stop_event.is_set():
            with self._mailbox_cond:
                while self._latest_rgbd is None and not self._capture_eof and not self._stop_event.is_set():
                    self._mailbox_cond.wait(timeout=0.1)
                if self._stop_event.is_set():
                    break
                if self._latest_rgbd is None and self._capture_eof:
                    break
                rgbd = self._latest_rgbd
                self._latest_rgbd = None

            if rgbd is None:
                continue

            t0 = time.perf_counter()
            queue_ms = (
                max(0.0, (t0 - rgbd.captured_mono_s) * 1000.0) if rgbd.captured_mono_s > 0.0 else 0.0
            )
            with self._cfg_lock:
                scene = self.pipeline.process(rgbd, timestamp_mono=t0)
            t1 = time.perf_counter()
            infer_ms = (t1 - t0) * 1000.0

            rec_compact = self.recorder.compact_status()
            raw_payload = scene.to_mocap_payload(self._seq, recording=rec_compact)
            with self._cfg_lock:
                payload = self.target_selector.filter_payload(
                    raw_payload, self.cfg.network, now_s=t1
                )
            self.publishers.publish(payload)
            t2 = time.perf_counter()
            pub_ms = (t2 - t1) * 1000.0

            sw_total_ms = queue_ms + infer_ms + pub_ms
            lat_source = "software"
            cam_ms: float | None = None
            total_ms = sw_total_ms
            if rgbd.hw_timestamp and rgbd.timestamp_ns > 0:
                hw_e2e_ms = (time.time_ns() - rgbd.timestamp_ns) * 1e-6
                if 0.5 <= hw_e2e_ms <= 2000.0:
                    lat_source = "hw_image_ts"
                    total_ms = hw_e2e_ms
                    cam_ms = max(0.0, hw_e2e_ms - sw_total_ms)

            st_tm = scene.timings_ms
            pre_ms = float(st_tm.get("pre", 0.0))
            hoop_ms = float(st_tm.get("hoop", 0.0))
            ball_ms = float(st_tm.get("ball", 0.0))
            solve_3d_ms = float(st_tm.get("solve_3d", 0.0))

            if self.recorder.active:
                rec_color = None
                if self.recorder.needs_annotated_frame:
                    vis = draw_detections(rgbd.color_bgr, scene.hoops_2d, copy=True)
                    vis = draw_ball_detections(vis, scene.balls_2d, copy=False)
                    if scene.rigid_bodies or scene.markers:
                        vis = draw_3d_overlays(vis, scene.rigid_bodies, scene.markers, copy=False)
                    rec_color = vis
                elif self.recorder.needs_raw_frame:
                    rec_color = rgbd.color_bgr
                self.recorder.push(
                    payload,
                    color_bgr=rec_color,
                    right_bgr=rgbd.right_bgr,
                    depth_m=rgbd.depth_m,
                    intrinsics=rgbd.intrinsics,
                    stereo_baseline_m=rgbd.stereo_baseline_m,
                    gravity_opt=rgbd.gravity_opt,
                )

            now = time.perf_counter()
            dt = max(now - last_t, 1e-6)
            last_t = now
            inst_fps = 1.0 / dt
            with self._state_lock:
                ema = lambda prev, cur: cur if prev == 0.0 else 0.85 * prev + 0.15 * cur
                self._seq += 1
                self._smooth_fps = ema(self._smooth_fps, inst_fps)
                self._smooth_infer_ms = ema(self._smooth_infer_ms, infer_ms)
                self._smooth_lat_source = lat_source
                self._smooth_lat_total_ms = ema(self._smooth_lat_total_ms, total_ms)
                if cam_ms is not None:
                    self._smooth_lat_cam_ms = (
                        cam_ms
                        if self._smooth_lat_cam_ms is None
                        else 0.85 * self._smooth_lat_cam_ms + 0.15 * cam_ms
                    )
                else:
                    self._smooth_lat_cam_ms = None
                self._smooth_lat_queue_ms = ema(self._smooth_lat_queue_ms, queue_ms)
                self._smooth_lat_pre_ms = ema(self._smooth_lat_pre_ms, pre_ms)
                self._smooth_lat_hoop_ms = ema(self._smooth_lat_hoop_ms, hoop_ms)
                self._smooth_lat_ball_ms = ema(self._smooth_lat_ball_ms, ball_ms)
                self._smooth_lat_3d_ms = ema(self._smooth_lat_3d_ms, solve_3d_ms)
                self._smooth_lat_pub_ms = ema(self._smooth_lat_pub_ms, pub_ms)
                self._latest_scene = scene
                self._latest_payload = payload
                self._latest_color_bgr = rgbd.color_bgr
                self._latest_depth_m = rgbd.depth_m

            if self._on_frame is not None:
                try:
                    self._on_frame(rgbd, scene, payload)
                except Exception:
                    pass

    def _control_loop(self) -> None:
        ctx = zmq.Context()
        sock = ctx.socket(zmq.REP)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVTIMEO, 200)
        sock.bind(f"tcp://{self.cfg.network.control_bind}:{self.cfg.network.control_port}")
        try:
            while not self._stop_event.is_set():
                try:
                    raw = sock.recv()
                except zmq.Again:
                    continue
                except zmq.ZMQError:
                    break
                try:
                    req = json.loads(raw.decode("utf-8"))
                    reply = self.handle_control_request(req)
                except Exception as exc:
                    reply = {"ok": False, "error": str(exc)}
                try:
                    sock.send(json.dumps(reply, ensure_ascii=False).encode("utf-8"))
                except zmq.ZMQError:
                    break
        finally:
            sock.close(0)
            ctx.term()
