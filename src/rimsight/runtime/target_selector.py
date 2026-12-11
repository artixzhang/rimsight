"""Broadcast target selector: optional single-target filtering with confidence + anti-jump continuity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..config import NetworkConfig

IDENTITY_QUAT_WXYZ = [1.0, 0.0, 0.0, 0.0]


@dataclass
class _TargetLockState:
    locked_pos: np.ndarray | None = None
    locked_ts: float = 0.0
    pending_pos: np.ndarray | None = None
    pending_hits: int = 0

    def reset(self) -> None:
        self.locked_pos = None
        self.locked_ts = 0.0
        self.pending_pos = None
        self.pending_hits = 0


def _extract_pos(entry: dict[str, Any]) -> np.ndarray | None:
    pos = entry.get("position")
    if not isinstance(pos, (list, tuple)) or len(pos) < 3:
        return None
    arr = np.asarray(pos[:3], dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        return None
    return arr


class BroadcastTargetSelector:
    """Stateful ZMQ/UDP broadcast filter selecting at most one basket and one ball.

    Supports two modes controlled by `NetworkConfig`:
    - `continuity_conf`: prefers candidates within `max_jump_m` of the locked 3D position
      (scored by confidence + proximity). Out-of-gate jumps are rejected until they persist
      consistently for `jump_confirm_frames`, or until `target_lock_timeout_s` expires.
    - `confidence`: always selects the single valid candidate with highest confidence.
    """

    def __init__(self) -> None:
        self._basket = _TargetLockState()
        self._ball = _TargetLockState()

    def reset(self) -> None:
        self._basket.reset()
        self._ball.reset()

    def _select_one(
        self,
        candidates: list[dict[str, Any]],
        state: _TargetLockState,
        *,
        mode: str,
        max_jump_m: float,
        confirm_frames: int,
        lock_timeout_s: float,
        now_s: float,
    ) -> dict[str, Any] | None:
        valid: list[tuple[dict[str, Any], np.ndarray, float]] = []
        for item in candidates:
            if not isinstance(item, dict) or not item.get("valid", False):
                continue
            pos = _extract_pos(item)
            if pos is None:
                continue
            conf = float(item.get("conf", 0.0))
            valid.append((item, pos, conf))

        if not valid:
            return None

        sel_mode = (mode or "continuity_conf").strip().lower()
        if sel_mode == "confidence":
            best_item, best_pos, _ = max(valid, key=lambda x: x[2])
            state.locked_pos = best_pos.copy()
            state.locked_ts = now_s
            state.pending_pos = None
            state.pending_hits = 0
            return best_item

        gate_m = max(float(max_jump_m), 0.05)
        timeout_s = max(float(lock_timeout_s), 0.05)
        confirm_n = max(1, int(confirm_frames))

        has_lock = state.locked_pos is not None and (now_s - state.locked_ts) <= timeout_s
        if not has_lock:
            best_item, best_pos, _ = max(valid, key=lambda x: x[2])
            state.locked_pos = best_pos.copy()
            state.locked_ts = now_s
            state.pending_pos = None
            state.pending_hits = 0
            return best_item

        assert state.locked_pos is not None
        in_gate: list[tuple[dict[str, Any], np.ndarray, float, float]] = []
        for item, pos, conf in valid:
            dist = float(np.linalg.norm(pos - state.locked_pos))
            if dist <= gate_m:
                in_gate.append((item, pos, conf, dist))

        if in_gate:
            # Prefer high confidence AND smooth spatial continuity with the locked target
            best_item, best_pos, _, _ = max(
                in_gate,
                key=lambda x: x[2] - 0.35 * (x[3] / gate_m),
            )
            state.locked_pos = best_pos.copy()
            state.locked_ts = now_s
            state.pending_pos = None
            state.pending_hits = 0
            return best_item

        # All candidates jumped beyond max_jump_m: require consecutive confirmation before switching
        cand_item, cand_pos, _ = max(valid, key=lambda x: x[2])
        if (
            state.pending_pos is not None
            and float(np.linalg.norm(cand_pos - state.pending_pos)) <= gate_m
        ):
            state.pending_hits += 1
            state.pending_pos = cand_pos.copy()
        else:
            state.pending_pos = cand_pos.copy()
            state.pending_hits = 1

        if state.pending_hits >= confirm_n:
            state.locked_pos = cand_pos.copy()
            state.locked_ts = now_s
            state.pending_pos = None
            state.pending_hits = 0
            return cand_item

        # Reject transient jump/false-positive spike for this frame
        return None

    def filter_payload(
        self,
        payload: dict[str, Any],
        net_cfg: NetworkConfig,
        *,
        now_s: float,
    ) -> dict[str, Any]:
        """Return a broadcast payload filtered according to `net_cfg.broadcast_single_target`."""
        if not net_cfg.broadcast_single_target:
            return payload

        out = dict(payload)
        ts = float(out.get("timestamp", 0.0))

        raw_rbs = list(out.get("rigid_bodies") or [])
        sel_rb = self._select_one(
            raw_rbs,
            self._basket,
            mode=net_cfg.target_select_mode,
            max_jump_m=net_cfg.basket_max_jump_m,
            confirm_frames=net_cfg.jump_confirm_frames,
            lock_timeout_s=net_cfg.target_lock_timeout_s,
            now_s=now_s,
        )
        if sel_rb is not None:
            rb_copy = dict(sel_rb)
            rb_copy["id"] = 1
            rb_copy["name"] = "basket"
            out["rigid_bodies"] = [rb_copy]
            out["basket_status"] = "valid"
            out["basket"] = {
                "position": list(rb_copy["position"]),
                "orientation": list(rb_copy["orientation"]),
                "valid": True,
                "last_update_time": ts,
            }
        else:
            out["rigid_bodies"] = []
            out["basket_status"] = "missing"
            out["basket"] = {
                "position": [0.0, 0.0, 0.0],
                "orientation": list(IDENTITY_QUAT_WXYZ),
                "valid": False,
            }

        raw_mks = list(out.get("markers") or [])
        sel_mk = self._select_one(
            raw_mks,
            self._ball,
            mode=net_cfg.target_select_mode,
            max_jump_m=net_cfg.ball_max_jump_m,
            confirm_frames=net_cfg.jump_confirm_frames,
            lock_timeout_s=net_cfg.target_lock_timeout_s,
            now_s=now_s,
        )
        if sel_mk is not None:
            mk_copy = dict(sel_mk)
            mk_copy["id"] = 101
            mk_copy["name"] = "ball"
            out["markers"] = [mk_copy]
            out["ball_status"] = "valid"
            out["ball"] = {
                "position": list(mk_copy["position"]),
                "orientation": list(IDENTITY_QUAT_WXYZ),
                "valid": True,
                "last_update_time": ts,
            }
        else:
            out["markers"] = []
            out["ball_status"] = "missing"
            out["ball"] = {
                "position": [0.0, 0.0, 0.0],
                "orientation": list(IDENTITY_QUAT_WXYZ),
                "valid": False,
            }

        return out
