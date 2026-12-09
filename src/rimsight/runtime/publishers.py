"""Pluggable real-time data publishers: ZMQ PUB (primary, RoboJuDo-compatible) and optional UDP."""

from __future__ import annotations

import ipaddress
import json
import socket
from abc import ABC, abstractmethod
from typing import Any

import zmq

from ..config import NetworkConfig


class DataPublisher(ABC):
    """Abstract publisher interface for serialized JSON mocap frames."""

    @abstractmethod
    def open(self) -> None:
        """Bind or open the underlying transport socket."""

    @abstractmethod
    def publish_bytes(self, payload_bytes: bytes) -> None:
        """Publish pre-serialized UTF-8 JSON bytes without blocking the producer loop."""

    @abstractmethod
    def close(self) -> None:
        """Release all network resources cleanly."""

    @property
    @abstractmethod
    def endpoint(self) -> str:
        """Human-readable transport endpoint string."""


class ZmqPublisher(DataPublisher):
    """Primary ZMQ PUB publisher (SNDHWM=1, non-blocking, drop-in compatible with RoboJuDo ZmqJsonClient)."""

    def __init__(self, bind: str = "*", port: int = 5560, *, sndhwm: int = 1) -> None:
        self.bind = str(bind)
        self.port = int(port)
        self.sndhwm = max(1, int(sndhwm))
        self._ctx: zmq.Context | None = None
        self._sock: zmq.Socket | None = None

    @property
    def endpoint(self) -> str:
        return f"zmq+tcp://{self.bind}:{self.port}"

    def open(self) -> None:
        if self._sock is not None:
            return
        self._ctx = zmq.Context()
        sock = self._ctx.socket(zmq.PUB)
        sock.setsockopt(zmq.SNDHWM, self.sndhwm)
        sock.setsockopt(zmq.LINGER, 0)
        sock.bind(f"tcp://{self.bind}:{self.port}")
        self._sock = sock

    def publish_bytes(self, payload_bytes: bytes) -> None:
        if self._sock is None:
            return
        try:
            self._sock.send(payload_bytes, flags=zmq.NOBLOCK)
        except zmq.Again:
            pass

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close(0)
            except Exception:
                pass
            self._sock = None
        if self._ctx is not None:
            try:
                self._ctx.term()
            except Exception:
                pass
            self._ctx = None


def _is_multicast(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_multicast
    except ValueError:
        return False


class UdpPublisher(DataPublisher):
    """Optional lightweight raw UDP publisher supporting unicast, broadcast, and multicast."""

    def __init__(self, host: str = "255.255.255.255", port: int = 9000) -> None:
        self.hosts = [h.strip() for h in str(host).split(",") if h.strip()] or ["255.255.255.255"]
        self.port = int(port)
        self._sock: socket.socket | None = None

    @property
    def endpoint(self) -> str:
        return f"udp://{','.join(self.hosts)}:{self.port}"

    def open(self) -> None:
        if self._sock is not None:
            return
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        if any(_is_multicast(h) for h in self.hosts):
            sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 1)
        sock.setblocking(False)
        self._sock = sock

    def publish_bytes(self, payload_bytes: bytes) -> None:
        if self._sock is None:
            return
        for host in self.hosts:
            try:
                self._sock.sendto(payload_bytes, (host, self.port))
            except OSError:
                pass

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None


class PublisherHub:
    """Fan-out hub that serializes each frame once and publishes across all enabled transports."""

    def __init__(self, cfg: NetworkConfig) -> None:
        self.cfg = cfg
        self.publishers: list[DataPublisher] = []
        if cfg.zmq_enabled:
            self.publishers.append(ZmqPublisher(bind=cfg.zmq_bind, port=cfg.zmq_port))
        if cfg.udp_enabled:
            self.publishers.append(UdpPublisher(host=cfg.udp_host, port=cfg.udp_port))
        self.published_count: int = 0

    @property
    def endpoints(self) -> list[str]:
        return [p.endpoint for p in self.publishers]

    def open(self) -> None:
        for pub in self.publishers:
            pub.open()

    def publish(self, payload: dict[str, Any]) -> bytes:
        raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        for pub in self.publishers:
            pub.publish_bytes(raw)
        self.published_count += 1
        return raw

    def close(self) -> None:
        for pub in self.publishers:
            pub.close()
