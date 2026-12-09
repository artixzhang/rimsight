"""Headless background data publishing & recording daemon (`rimsight-server`)."""

from __future__ import annotations

import argparse
import signal
import time

from .config import load_config, resolve_default_config_path
from .service import RimSightService


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run RimSight headless 3D perception, ZMQ/UDP publisher, and remote-control daemon."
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
    parser.add_argument("--solver-mode", type=str, choices=("auto", "pnp_only", "depth_only", "hybrid"), default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--zmq-port", type=int, default=None, help="ZMQ PUB port (default from config: 5560)")
    parser.add_argument("--no-zmq", action="store_true", help="Disable ZMQ PUB publisher")
    parser.add_argument("--control-port", type=int, default=None, help="ZMQ REP control port (default: 5561)")
    parser.add_argument("--no-control", action="store_true", help="Disable ZMQ REP remote control RPC")
    parser.add_argument("--udp", action="store_true", help="Enable optional raw UDP publisher")
    parser.add_argument("--udp-host", type=str, default=None, help="UDP target IP / broadcast / comma-separated list")
    parser.add_argument("--udp-port", type=int, default=None, help="UDP target port (default: 9000)")
    parser.add_argument("--record", action="store_true", help="Start recording immediately on launch")
    parser.add_argument("--record-tag", type=str, default=None, help="Optional session tag when --record is used")
    parser.add_argument("--record-rgbd", action="store_true", help="Also record .npz RGB-D frames for offline replay")
    parser.add_argument(
        "--status-interval",
        type=float,
        default=2.0,
        help="Periodic terminal status log interval in seconds (0 disables periodic prints)",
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
    if args.record_rgbd:
        cfg.recording.record_rgbd = True

    service = RimSightService(cfg, config_path=cfg_path)

    def _handle_sig(_sig, _frame) -> None:
        service.stop()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    service.start()
    if args.record and not service.recorder.active:
        res = service.start_recording(tag=args.record_tag, record_rgbd=cfg.recording.record_rgbd)
        print(f"[rimsight-server] recording started -> {res.get('session_dir')}")

    st = service.get_status()
    print(f"[rimsight-server] config    : {cfg_path if cfg_path else '(defaults)'}")
    print(f"[rimsight-server] camera    : {st['camera']}")
    print(f"[rimsight-server] device    : {st['device']}")
    print(f"[rimsight-server] publish   : {', '.join(st['endpoints']) or '(none)'}")
    print(f"[rimsight-server] control   : {st['control_endpoint'] or '(disabled)'}")
    print("[rimsight-server] running (Ctrl+C to stop)...")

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
                print(
                    f"[rimsight-server] FPS={cur['fps']:5.1f} | seq={cur['seq']} | "
                    f"basket={cur['basket_status']} | ball={cur['ball_status']} | {rec_str}"
                )
            else:
                time.sleep(0.2)
    finally:
        service.stop()
        print("[rimsight-server] stopped cleanly.")


if __name__ == "__main__":
    main()
