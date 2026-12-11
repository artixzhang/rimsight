"""Headless LAN FastAPI + WebSocket visualization & live configuration backend for RimSight."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import struct
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ..pipeline import colorize_depth_m
from ..sources.discovery import list_cameras
from .service import RimSightService

WEB_STATIC_DIR = Path(__file__).resolve().parent / "web_static"


def _encode_jpeg(frame_bgr: np.ndarray, quality: int = 82) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return buf.tobytes() if ok else b""


def _list_recordings(output_dir: Path, limit: int = 12) -> list[dict[str, Any]]:
    if not output_dir.exists():
        return []
    sessions: list[dict[str, Any]] = []
    dirs = sorted((p for p in output_dir.iterdir() if p.is_dir()), key=lambda p: p.name, reverse=True)
    for d in dirs[:limit]:
        meta_path = d / "session_meta.json"
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        else:
            meta = {}
        sessions.append(
            {
                "session": d.name,
                "path": str(d),
                "frames": meta.get("frames_written", 0),
                "duration_s": meta.get("duration_s", 0.0),
                "avg_fps": meta.get("avg_fps", 0.0),
                "has_video": (d / "video.mp4").exists(),
                "has_stereo": (d / "right.mp4").exists(),
                "has_rgbd": (d / "rgbd").is_dir(),
                "started_iso": meta.get("started_iso", ""),
            }
        )
    return sessions


def _detect_zed_available(service: RimSightService) -> tuple[bool, int]:
    """Return (zed_available, device_count) without hard-requiring pyzed."""
    if service.provider is not None and service.provider.backend_name == "zed":
        return True, 1
    if importlib.util.find_spec("pyzed") is None:
        return False, 0
    try:
        import pyzed.sl as sl  # type: ignore[import-not-found]

        devs = sl.Camera.get_device_list()
        return len(devs) > 0, len(devs)
    except Exception:
        return False, 0


def create_web_app(service: RimSightService) -> FastAPI:
    """Create the FastAPI application bound to a running RimSightService instance."""
    app = FastAPI(title="RimSight", docs_url=None, redoc_url=None)

    if WEB_STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(WEB_STATIC_DIR)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(str(WEB_STATIC_DIR / "index.html"))

    @app.get("/api/status")
    async def api_status() -> dict[str, Any]:
        return service.get_status()

    @app.get("/api/cameras")
    async def api_cameras() -> dict[str, Any]:
        cams = await asyncio.to_thread(list_cameras)
        zed_available, zed_count = await asyncio.to_thread(_detect_zed_available, service)
        return {
            "ok": True,
            "zed_available": zed_available,
            "zed_count": zed_count,
            "cameras": [
                {
                    "index": c.index,
                    "name": c.name,
                    "kind": c.kind,
                    "label": c.label(),
                }
                for c in cams
            ],
        }

    @app.get("/api/config")
    async def api_get_config() -> dict[str, Any]:
        return service.handle_control_request({"cmd": "get_config"})

    @app.patch("/api/config")
    async def api_patch_config(patch: dict[str, Any]) -> JSONResponse:
        res = service.patch_config(patch)
        return JSONResponse(res, status_code=200 if res.get("ok") else 400)

    @app.post("/api/config/save")
    async def api_save_config(body: dict[str, Any] | None = None) -> dict[str, Any]:
        path = body.get("path") if isinstance(body, dict) else None
        return service.save_current_config(path)

    @app.post("/api/camera/switch")
    async def api_switch_camera(body: dict[str, Any]) -> JSONResponse:
        res = await asyncio.to_thread(service.switch_camera, body)
        return JSONResponse(res, status_code=200 if res.get("ok") else 400)

    @app.get("/api/camera/settings")
    async def api_get_camera_settings() -> dict[str, Any]:
        return service.get_camera_settings()

    @app.patch("/api/camera/settings")
    async def api_patch_camera_settings(body: dict[str, Any]) -> JSONResponse:
        if "patch" in body and isinstance(body["patch"], dict):
            patch = body["patch"]
            reopen = bool(body.get("reopen", False))
        else:
            reopen = bool(body.pop("reopen", False)) if isinstance(body, dict) else False
            patch = body
        res = await asyncio.to_thread(service.patch_camera_settings, patch, reopen=reopen)
        return JSONResponse(res, status_code=200 if res.get("ok") else 400)

    @app.post("/api/camera/settings/reset")
    async def api_reset_camera_settings(body: dict[str, Any] | None = None) -> JSONResponse:
        b = body if isinstance(body, dict) else {}
        res = await asyncio.to_thread(
            service.reset_camera_settings,
            section=b.get("section"),
            reopen=bool(b.get("reopen", False)),
        )
        return JSONResponse(res, status_code=200 if res.get("ok") else 400)

    @app.post("/api/camera/settings/save")
    async def api_save_camera_settings(body: dict[str, Any] | None = None) -> JSONResponse:
        path = body.get("path") if isinstance(body, dict) else None
        res = await asyncio.to_thread(service.save_camera_settings, path)
        return JSONResponse(res, status_code=200 if res.get("ok") else 400)

    @app.post("/api/record/start")
    async def api_record_start(body: dict[str, Any] | None = None) -> dict[str, Any]:
        b = body if isinstance(body, dict) else {}
        return service.start_recording(
            tag=b.get("tag"),
            record_video=b.get("record_video"),
            record_stereo=b.get("record_stereo"),
            record_annotated=b.get("record_annotated"),
            record_rgbd=b.get("record_rgbd"),
            rgbd_stride=b.get("rgbd_stride"),
        )

    @app.post("/api/record/stop")
    async def api_record_stop() -> dict[str, Any]:
        return service.stop_recording()

    @app.get("/api/recordings")
    async def api_recordings() -> dict[str, Any]:
        out_dir = Path(service.cfg.recording.output_dir).expanduser()
        return {"ok": True, "recordings": _list_recordings(out_dir)}

    @app.post("/api/trackers/reset")
    async def api_reset_trackers() -> dict[str, Any]:
        return service.handle_control_request({"cmd": "reset_trackers"})

    @app.websocket("/ws/live")
    async def ws_live(websocket: WebSocket) -> None:
        await websocket.accept()
        active_view = (websocket.query_params.get("view") or "rgb").strip().lower()
        active_depth_cmap: str | None = (
            websocket.query_params.get("depth_colormap")
            or websocket.query_params.get("depth_style")
            or None
        )
        target_fps = max(5.0, min(60.0, float(websocket.query_params.get("fps") or 30.0)))
        jpeg_quality = max(40, min(95, int(websocket.query_params.get("quality") or 82)))
        min_period = 1.0 / target_fps

        async def _recv_controls() -> None:
            nonlocal active_view, active_depth_cmap, jpeg_quality
            try:
                while True:
                    msg = await websocket.receive_text()
                    data = json.loads(msg)
                    if isinstance(data, dict):
                        if data.get("view") in ("rgb", "depth", "split"):
                            active_view = str(data["view"])
                        cmap_val = data.get("depth_colormap") or data.get("depth_style")
                        if isinstance(cmap_val, str) and cmap_val.strip():
                            active_depth_cmap = cmap_val.strip().lower()
                        if isinstance(data.get("quality"), int):
                            jpeg_quality = max(40, min(95, data["quality"]))
            except (WebSocketDisconnect, Exception):
                pass

        recv_task = asyncio.create_task(_recv_controls())
        last_sent_seq = -1
        last_send_t = 0.0

        try:
            while not service._stop_event.is_set():
                now = time.perf_counter()
                wait_s = min_period - (now - last_send_t)
                if wait_s > 0.002:
                    await asyncio.sleep(min(wait_s, 0.03))
                    continue

                color_bgr, depth_m, scene, payload = service.get_latest_snapshot()
                if color_bgr is None or scene is None or payload is None:
                    await asyncio.sleep(0.03)
                    continue

                cur_seq = int(payload.get("seq", -1))
                if cur_seq == last_sent_seq:
                    await asyncio.sleep(0.01)
                    continue

                view = active_view
                depth_cmap = active_depth_cmap or service.cfg.solver.depth_colormap
                rng = service.provider.depth_preview_range() if service.provider is not None else None
                if rng is not None:
                    d_min, d_max = rng
                else:
                    d_min = float(service.cfg.solver.min_depth_m)
                    d_max = float(min(service.cfg.solver.max_depth_m, 10.0))

                if view == "depth" and depth_m is not None:
                    img_to_send = colorize_depth_m(
                        depth_m,
                        d_min,
                        d_max,
                        colormap=depth_cmap,
                    )
                elif view == "split" and depth_m is not None:
                    d_vis = colorize_depth_m(
                        depth_m,
                        d_min,
                        d_max,
                        colormap=depth_cmap,
                    )
                    if d_vis.shape[:2] != color_bgr.shape[:2]:
                        d_vis = cv2.resize(d_vis, (color_bgr.shape[1], color_bgr.shape[0]))
                    img_to_send = np.hstack([color_bgr, d_vis])
                else:
                    view = "rgb"
                    img_to_send = color_bgr

                st = service.get_status()
                overlay = scene.to_web_overlay(
                    cur_seq, fps=float(st["fps"]), recording=st["recording"]
                )
                # Keep Telemetry cards synchronized with the broadcast-selected primary basket & ball
                for k in ("basket", "basket_status", "ball", "ball_status"):
                    if k in payload:
                        overlay[k] = payload[k]
                overlay["view"] = view
                overlay["camera"] = st["camera"]
                overlay["device"] = st["device"]
                overlay["latency"] = st.get("latency")
                overlay["frame_size"] = [int(img_to_send.shape[1]), int(img_to_send.shape[0])]

                meta_bytes = json.dumps(overlay, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
                jpg_bytes = await asyncio.to_thread(_encode_jpeg, img_to_send, jpeg_quality)
                if not jpg_bytes:
                    continue

                # Synchronized binary packet: [4-byte big-endian meta length][UTF-8 JSON][JPEG bytes]
                packet = struct.pack(">I", len(meta_bytes)) + meta_bytes + jpg_bytes
                await websocket.send_bytes(packet)
                last_sent_seq = cur_seq
                last_send_t = time.perf_counter()
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            recv_task.cancel()

    return app


class WebServerRunner:
    """Runs FastAPI/Uvicorn cleanly inside a background daemon thread with graceful shutdown."""

    def __init__(self, service: RimSightService, *, host: str = "0.0.0.0", port: int = 8080) -> None:
        self.host = str(host)
        self.port = int(port)
        self.app = create_web_app(service)
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        display_host = "127.0.0.1" if self.host in ("0.0.0.0", "*") else self.host
        return f"http://{display_host}:{self.port}"

    def start(self) -> None:
        config = uvicorn.Config(
            self.app,
            host=self.host,
            port=self.port,
            log_level="warning",
            access_log=False,
        )
        self._server = uvicorn.Server(config)
        # Do not overwrite the main process SIGINT/SIGTERM handlers
        self._server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
        self._thread = threading.Thread(
            target=self._server.run, name="rimsight-web", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
