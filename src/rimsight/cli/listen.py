"""Lightweight ZMQ / UDP listener CLI to inspect live RimSight 3D pose & marker broadcasts."""

from __future__ import annotations

import argparse
import json
import socket
import time

import zmq


def _fmt_vec3(v: list[float]) -> str:
    return f"({v[0]:+6.3f}, {v[1]:+6.3f}, {v[2]:+6.3f}) m"


def _fmt_quat(q: list[float]) -> str:
    return f"({q[0]:+.3f}, {q[1]:+.3f}, {q[2]:+.3f}, {q[3]:+.3f})"


def _print_payload(payload: dict, rx_fps: float, raw_json: bool) -> None:
    if raw_json:
        print(json.dumps(payload, ensure_ascii=False))
        return

    seq = payload.get("seq", "?")
    mode = payload.get("solver_mode", "?")
    lat_ms = (time.time() - float(payload.get("timestamp", time.time()))) * 1000.0
    rec = payload.get("recording") or {}
    rec_tag = f" | REC:{rec.get('session')}({rec.get('frames', 0)}f)" if rec.get("active") else ""

    parts = [f"seq={seq:6} | rx={rx_fps:5.1f}Hz | lat={lat_ms:4.1f}ms | {mode}{rec_tag}"]
    b = payload.get("basket") or {}
    if b.get("valid"):
        parts.append(f"  basket [RB]: pos={_fmt_vec3(b['position'])} quat(wxyz)={_fmt_quat(b['orientation'])}")
    else:
        parts.append(f"  basket [RB]: {payload.get('basket_status', 'missing')}")

    bl = payload.get("ball") or {}
    if bl.get("valid"):
        parts.append(f"  ball   [MK]: pos={_fmt_vec3(bl['position'])}")
    else:
        parts.append(f"  ball   [MK]: {payload.get('ball_status', 'missing')}")
    print("\n".join(parts))


def main() -> None:
    parser = argparse.ArgumentParser(description="Subscribe and monitor RimSight ZMQ or UDP 3D broadcasts.")
    parser.add_argument(
        "--protocol",
        type=str,
        choices=("zmq", "udp"),
        default="zmq",
        help="Transport protocol to listen on (default: zmq)",
    )
    parser.add_argument(
        "--address",
        type=str,
        default="tcp://127.0.0.1:5560",
        help="ZMQ PUB endpoint when --protocol zmq (default: tcp://127.0.0.1:5560)",
    )
    parser.add_argument("--udp-bind", type=str, default="0.0.0.0", help="UDP bind IP when --protocol udp")
    parser.add_argument("--udp-port", type=int, default=9000, help="UDP listen port when --protocol udp")
    parser.add_argument("--interval", type=float, default=0.2, help="Minimum print interval in seconds (0 = every frame)")
    parser.add_argument("--count", type=int, default=0, help="Stop after printing N frames (0 = run until Ctrl+C)")
    parser.add_argument("--raw", action="store_true", help="Print raw JSON payloads")
    args = parser.parse_args()

    printed = 0
    last_print = 0.0
    rx_count = 0
    fps_t0 = time.perf_counter()
    rx_fps = 0.0

    if args.protocol == "zmq":
        ctx = zmq.Context()
        sock = ctx.socket(zmq.SUB)
        sock.setsockopt(zmq.CONFLATE, 1)
        sock.setsockopt_string(zmq.SUBSCRIBE, "")
        sock.setsockopt(zmq.RCVTIMEO, 1000)
        sock.connect(args.address)
        print(f"[rimsight-listen] Subscribed to ZMQ {args.address} (Ctrl+C to stop)")
        try:
            while args.count == 0 or printed < args.count:
                try:
                    raw = sock.recv()
                except zmq.Again:
                    print("[rimsight-listen] waiting for frames...")
                    continue
                payload = json.loads(raw.decode("utf-8"))
                rx_count += 1
                now = time.perf_counter()
                if now - fps_t0 >= 0.5:
                    rx_fps = rx_count / (now - fps_t0)
                    rx_count = 0
                    fps_t0 = now
                if args.interval <= 0.0 or (now - last_print) >= args.interval:
                    _print_payload(payload, rx_fps, args.raw)
                    last_print = now
                    printed += 1
        except KeyboardInterrupt:
            pass
        finally:
            sock.close(0)
            ctx.term()
    else:
        sock_udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock_udp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock_udp.settimeout(1.0)
        sock_udp.bind((args.udp_bind, args.udp_port))
        print(f"[rimsight-listen] Listening on UDP {args.udp_bind}:{args.udp_port} (Ctrl+C to stop)")
        try:
            while args.count == 0 or printed < args.count:
                try:
                    data, _addr = sock_udp.recvfrom(65535)
                except socket.timeout:
                    print("[rimsight-listen] waiting for UDP datagrams...")
                    continue
                payload = json.loads(data.decode("utf-8"))
                rx_count += 1
                now = time.perf_counter()
                if now - fps_t0 >= 0.5:
                    rx_fps = rx_count / (now - fps_t0)
                    rx_count = 0
                    fps_t0 = now
                if args.interval <= 0.0 or (now - last_print) >= args.interval:
                    _print_payload(payload, rx_fps, args.raw)
                    last_print = now
                    printed += 1
        except KeyboardInterrupt:
            pass
        finally:
            sock_udp.close()


if __name__ == "__main__":
    main()
