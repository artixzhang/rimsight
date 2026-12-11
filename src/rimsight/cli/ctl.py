"""Remote control RPC CLI (`rimsight ctl`) for querying status, recording, and hot-updating config."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

import zmq


def send_control_request(
    address: str,
    request: dict[str, Any],
    *,
    timeout_ms: int = 3000,
) -> dict[str, Any]:
    """Send a single JSON RPC command to a running RimSightService ZMQ REP control port."""
    ctx = zmq.Context()
    sock = ctx.socket(zmq.REQ)
    sock.setsockopt(zmq.LINGER, 0)
    sock.setsockopt(zmq.RCVTIMEO, int(timeout_ms))
    sock.setsockopt(zmq.SNDTIMEO, int(timeout_ms))
    try:
        sock.connect(address)
        sock.send(json.dumps(request, ensure_ascii=False).encode("utf-8"))
        raw = sock.recv()
        return json.loads(raw.decode("utf-8"))
    finally:
        sock.close(0)
        ctx.term()


def _parse_value(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def _dotted_to_patch(items: list[str]) -> dict[str, Any]:
    root: dict[str, Any] = {}
    for item in items:
        key, sep, val_str = item.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"Expected KEY=VALUE (e.g. physical.backboard_width_m=1.2), got '{item}'")
        parts = [p.strip() for p in key.split(".") if p.strip()]
        cur = root
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = _parse_value(val_str.strip())
    return root


def main() -> None:
    parser = argparse.ArgumentParser(description="Control a running rimsight-server over ZMQ RPC.")
    parser.add_argument(
        "--address",
        type=str,
        default="tcp://127.0.0.1:5561",
        help="ZMQ REP control endpoint (default: tcp://127.0.0.1:5561)",
    )
    parser.add_argument("--timeout-ms", type=int, default=3000, help="RPC timeout in milliseconds")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("ping", help="Check server liveness")
    sub.add_parser("status", help="Print live server status, FPS, endpoints, and recording state")
    sub.add_parser("reset-trackers", help="Reset 2D/3D trackers")

    rec_p = sub.add_parser("record", help="Start or stop asynchronous data recording")
    rec_sub = rec_p.add_subparsers(dest="rec_action", required=True)
    rec_start = rec_sub.add_parser("start", help="Start a new recording session")
    rec_start.add_argument("--tag", type=str, default=None, help="Optional session label (e.g. lab_shot1)")
    rec_start.add_argument("--no-video", action="store_true", help="Disable MP4 video recording")
    rec_start.add_argument("--annotated", action="store_true", help="Record annotated video instead of raw RGB")
    rec_start.add_argument("--rgbd", action="store_true", help="Also save .npz RGB-D frames for ReplaySource")
    rec_start.add_argument("--rgbd-stride", type=int, default=None, help="Save 1 RGB-D .npz every N frames")
    rec_sub.add_parser("stop", help="Stop and flush the active recording session")

    cfg_p = sub.add_parser("config", help="Inspect, hot-patch, or persist live configuration")
    cfg_sub = cfg_p.add_subparsers(dest="cfg_action", required=True)
    cfg_sub.add_parser("get", help="Print active server configuration")
    cfg_set = cfg_sub.add_parser("set", help="Hot-patch config keys (e.g. physical.backboard_width_m=1.15)")
    cfg_set.add_argument("pairs", nargs="+", metavar="SECTION.KEY=VALUE")
    cfg_save = cfg_sub.add_parser("save", help="Persist current runtime configuration to YAML")
    cfg_save.add_argument("--path", type=str, default=None, help="Optional target YAML path")

    args = parser.parse_args()

    req: dict[str, Any]
    if args.command == "ping":
        req = {"cmd": "ping"}
    elif args.command == "status":
        req = {"cmd": "status"}
    elif args.command == "reset-trackers":
        req = {"cmd": "reset_trackers"}
    elif args.command == "record":
        if args.rec_action == "start":
            req = {
                "cmd": "record_start",
                "tag": args.tag,
                "record_video": False if args.no_video else None,
                "record_annotated": True if args.annotated else None,
                "record_rgbd": True if args.rgbd else None,
                "rgbd_stride": args.rgbd_stride,
            }
            req = {k: v for k, v in req.items() if v is not None}
        else:
            req = {"cmd": "record_stop"}
    elif args.command == "config":
        if args.cfg_action == "get":
            req = {"cmd": "get_config"}
        elif args.cfg_action == "set":
            req = {"cmd": "patch_config", "patch": _dotted_to_patch(args.pairs)}
        else:
            req = {"cmd": "save_config", **({"path": args.path} if args.path else {})}
    else:
        raise ValueError(f"Unsupported command: {args.command}")

    try:
        reply = send_control_request(args.address, req, timeout_ms=args.timeout_ms)
    except zmq.Again:
        print(f"[rimsight-ctl] ERROR: Timeout waiting for reply from {args.address}", file=sys.stderr)
        sys.exit(1)

    print(json.dumps(reply, indent=2, ensure_ascii=False))
    if not reply.get("ok", False):
        sys.exit(1)


if __name__ == "__main__":
    main()
