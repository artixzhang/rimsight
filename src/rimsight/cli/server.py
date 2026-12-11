"""Headless background data publishing, recording, and LAN Web visualization daemon (`rimsight-server`)."""

from __future__ import annotations

import argparse
import faulthandler
import os
import signal
import socket
import sys
import threading
import time

from ..config import load_config, resolve_default_config_path
from ..runtime.service import RimSightService
from ..runtime.web import WebServerRunner


def _detect_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return str(s.getsockname()[0])
    except OSError:
        return "127.0.0.1"


def main() -> None:
    faulthandler.enable()
    parser = argparse.ArgumentParser(
        description="Run RimSight headless 3D perception, ZMQ/UDP publisher, remote RPC, and LAN Web console."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config (defaults to configs/rimsight.yaml if present)",
    )
    parser.add_argument("--backend", type=str, choices=("opencv", "zed", "replay"), default=None)
    parser.add_argument("--source", type=str, default=None, help="Camera source, ZED serial/SVO2, or replay path")
    parser.add_argument("--camera-name", type=str, default=None)
    parser.add_argument("--mode", type=str, choices=("both", "hoop", "ball"), default=None)
    parser.add_argument(
        "--solver-mode",
        type=str,
        choices=("auto", "stereo_pnp", "pnp_only", "depth_only", "hybrid"),
        default=None,
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--zmq-port", type=int, default=None, help="ZMQ PUB port (default from config: 5560)")
    parser.add_argument("--no-zmq", action="store_true", help="Disable ZMQ PUB publisher")
    parser.add_argument("--control-port", type=int, default=None, help="ZMQ REP control port (default: 5561)")
    parser.add_argument("--no-control", action="store_true", help="Disable ZMQ REP remote control RPC")
    parser.add_argument("--udp", action="store_true", help="Enable optional raw UDP publisher")
    parser.add_argument("--udp-host", type=str, default=None, help="UDP target IP / broadcast / comma-separated list")
    parser.add_argument("--udp-port", type=int, default=None, help="UDP target port (default: 9000)")
    parser.add_argument("--web-host", type=str, default=None, help="Web UI bind host (default: 0.0.0.0)")
    parser.add_argument("--web-port", type=int, default=None, help="Web UI port (default from config: 8080)")
    parser.add_argument("--no-web", action="store_true", help="Disable LAN Web visualization console")
    parser.add_argument("--record", action="store_true", help="Start recording immediately on launch")
    parser.add_argument("--record-tag", type=str, default=None, help="Optional session tag when --record is used")
    parser.add_argument("--record-rgbd", action="store_true", help="Also record .npz RGB-D frames for offline replay")
    parser.add_argument(
        "--status-interval",
        type=float,
        default=0.5,
        help="In-place terminal status refresh interval in seconds (0 disables status line)",
    )
    args = parser.parse_args()

    cfg_path = resolve_default_config_path(args.config)
    cfg = load_config(args.config)

    if args.backend is not None:
        cfg.camera.backend = args.backend
    if args.source is not None:
        cfg.camera.source = args.source
    if args.camera_name is not None:
        cfg.camera.camera_name = args.camera_name
    if args.mode is not None:
        cfg.detection.mode = args.mode
    if args.solver_mode is not None:
        cfg.solver.mode = args.solver_mode
    if args.device is not None:
        cfg.detection.device = args.device
    if args.zmq_port is not None:
        cfg.network.zmq_port = args.zmq_port
    if args.no_zmq:
        cfg.network.zmq_enabled = False
    if args.control_port is not None:
        cfg.network.control_port = args.control_port
    if args.no_control:
        cfg.network.control_enabled = False
    if args.udp:
        cfg.network.udp_enabled = True
    if args.udp_host is not None:
        cfg.network.udp_host = args.udp_host
    if args.udp_port is not None:
        cfg.network.udp_port = args.udp_port
    if args.web_host is not None:
        cfg.network.web_host = args.web_host
    if args.web_port is not None:
        cfg.network.web_port = args.web_port
    if args.no_web:
        cfg.network.web_enabled = False
    if args.record_rgbd:
        cfg.recording.record_rgbd = True

    restart_requested = threading.Event()

    def _request_restart() -> None:
        restart_requested.set()
        service.stop()

    service = RimSightService(
        cfg,
        config_path=cfg_path,
        on_restart_requested=_request_restart,
        replay_loop=True,
        replay_realtime=True,
    )
    web_runner: WebServerRunner | None = None

    def _handle_sig(_sig, _frame) -> None:
        service.stop()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    service.start()
    if cfg.network.web_enabled:
        web_runner = WebServerRunner(
            service, host=cfg.network.web_host, port=cfg.network.web_port
        )
        web_runner.start()

    if args.record and not service.recorder.active:
        res = service.start_recording(tag=args.record_tag, record_rgbd=cfg.recording.record_rgbd)
        print(f"[rimsight-server] recording started -> {res.get('session_dir')}")

    st = service.get_status()
    lan_ip = _detect_lan_ip()
    print(f"[rimsight-server] config    : {cfg_path if cfg_path else '(defaults)'}")
    print(f"[rimsight-server] camera    : {st['camera']}")
    print(f"[rimsight-server] device    : {st['device']}")
    print(f"[rimsight-server] publish   : {', '.join(st['endpoints']) or '(none)'}")
    print(f"[rimsight-server] control   : {st['control_endpoint'] or '(disabled)'}")
    if web_runner is not None:
        print(f"[rimsight-server] web ui    : http://{lan_ip}:{cfg.network.web_port}  (local: {web_runner.url})")
    else:
        print("[rimsight-server] web ui    : (disabled)")
    print("[rimsight-server] running (Ctrl+C to stop)...")

    is_tty = sys.stdout.isatty()
    inline_printed = False
    try:
        while not service._stop_event.is_set():
            if service._infer_thread is not None and not service._infer_thread.is_alive():
                break
            if args.status_interval > 0:
                time.sleep(args.status_interval)
                if service._stop_event.is_set():
                    break
                cur = service.get_status()
                rec = cur["recording"]
                rec_str = f"REC({rec['session']}:{rec['frames']}f)" if rec["active"] else "idle"
                lat = cur.get("latency") or {}
                lat_ms = float(lat.get("total_ms", cur.get("infer_ms", 0.0)))
                lat_tag = "e2e" if lat.get("source") == "hw_image_ts" else "sw"
                line = (
                    f"[rimsight-server] FPS={cur['fps']:5.1f} | "
                    f"lat={lat_ms:5.1f}ms({lat_tag}) "
                    f"[cap={cur.get('cap_ms', 0.0):4.1f} inf={cur.get('infer_ms', 0.0):4.1f}] | "
                    f"seq={cur['seq']:<6d} | basket={cur['basket_status']:<7s} | "
                    f"ball={cur['ball_status']:<7s} | {rec_str}"
                )
                if is_tty:
                    sys.stdout.write(f"\r\033[K{line}")
                    sys.stdout.flush()
                    inline_printed = True
                else:
                    print(line, flush=True)
            else:
                time.sleep(0.2)
    finally:
        if inline_printed:
            sys.stdout.write("\n")
            sys.stdout.flush()
        if web_runner is not None:
            web_runner.stop()
        service.stop()
        if restart_requested.is_set():
            print("[rimsight-server] restarting cleanly with updated camera profile...", flush=True)
            time.sleep(0.25)
            os.execv(sys.executable, [sys.executable, "-m", "rimsight.cli.main", "server", *sys.argv[1:]])
        print("[rimsight-server] stopped cleanly.")


if __name__ == "__main__":
    main()
