"""Interactive web-based basketball circle annotator (center + radius -> YOLO bounding box).

Designed for annotating occluded basketballs (e.g., gripped by a robotic ring end-effector)
by placing the full unoccluded circle (cx, cy, r), which exports exact square YOLO labels
`0 xc yc bw bh` clipped safely to [0, 1].

Launch:
  rimsight annotate ball --dir datasets/basketball/ball_ee_labeled --port 8092
"""

from __future__ import annotations

import argparse
import json
import socket
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _detect_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return str(s.getsockname()[0])
    except Exception:
        return "127.0.0.1"


def _circle_to_yolo_box(
    cx: float, cy: float, r: float, width: int, height: int
) -> tuple[float, float, float, float] | None:
    if width <= 0 or height <= 0 or r <= 1.0:
        return None
    x1 = max(0.0, min(float(width), cx - r))
    y1 = max(0.0, min(float(height), cy - r))
    x2 = max(0.0, min(float(width), cx + r))
    y2 = max(0.0, min(float(height), cy + r))
    bw = (x2 - x1) / float(width)
    bh = (y2 - y1) / float(height)
    if bw <= 1e-4 or bh <= 1e-4:
        return None
    xc = 0.5 * (x1 + x2) / float(width)
    yc = 0.5 * (y1 + y2) / float(height)
    return (xc, yc, bw, bh)


def _write_yolo_label(
    label_path: Path,
    circles: list[dict[str, float]],
    width: int,
    height: int,
) -> None:
    label_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for c in circles:
        box = _circle_to_yolo_box(float(c["cx"]), float(c["cy"]), float(c["r"]), width, height)
        if box is not None:
            xc, yc, bw, bh = box
            lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    label_path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")


class BallAnnotationStore:
    """Thread-safe JSON + YOLO label store for circle-annotated basketball images."""

    def __init__(self, root_dir: Path) -> None:
        self.root = root_dir.resolve()
        self.images_dir = self.root / "images"
        self.labels_dir = self.root / "labels"
        self.ann_file = self.root / "annotations.json"
        self._lock = threading.Lock()
        self.labels_dir.mkdir(parents=True, exist_ok=True)
        self.data: dict[str, Any] = self._load_or_init()

    def _load_or_init(self) -> dict[str, Any]:
        existing: dict[str, Any] = {}
        if self.ann_file.exists():
            try:
                loaded = json.loads(self.ann_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and isinstance(loaded.get("items"), list):
                    existing = {it["filename"]: it for it in loaded["items"]}
            except Exception:
                existing = {}

        items: list[dict[str, Any]] = []
        img_paths = sorted(
            p for p in self.images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        for p in img_paths:
            if p.name in existing:
                items.append(existing[p.name])
                continue
            im = cv2.imread(str(p))
            if im is None:
                continue
            h, w = im.shape[:2]
            items.append(
                {
                    "filename": p.name,
                    "stem": p.stem,
                    "width": int(w),
                    "height": int(h),
                    "circles": [],
                    "verified": False,
                    "source_status": "empty",
                    "updated_at": None,
                }
            )
        state = {"version": 1, "items": items}
        self._persist_locked(state)
        return state

    def _persist_locked(self, state: dict[str, Any]) -> None:
        tmp = self.ann_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(self.ann_file)

    def list_items(self) -> dict[str, Any]:
        with self._lock:
            items = self.data["items"]
            verified = sum(1 for it in items if it.get("verified"))
            total_circles = sum(len(it.get("circles") or []) for it in items if it.get("verified"))
            return {
                "root": str(self.root),
                "total": len(items),
                "verified": verified,
                "total_circles": total_circles,
                "items": items,
            }

    def update_item(
        self,
        filename: str,
        circles: list[dict[str, float]],
        *,
        verified: bool,
    ) -> dict[str, Any]:
        with self._lock:
            target = next((it for it in self.data["items"] if it["filename"] == filename), None)
            if target is None:
                raise KeyError(filename)
            clean: list[dict[str, float]] = []
            for c in circles:
                cx = float(c["cx"])
                cy = float(c["cy"])
                r = max(2.0, float(c["r"]))
                clean.append({"cx": round(cx, 2), "cy": round(cy, 2), "r": round(r, 2)})
            target["circles"] = clean
            target["verified"] = bool(verified)
            target["source_status"] = "verified" if verified else ("draft" if clean else "empty")
            target["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            self._persist_locked(self.data)

            lbl_path = self.labels_dir / f"{target['stem']}.txt"
            if verified:
                _write_yolo_label(lbl_path, clean, int(target["width"]), int(target["height"]))
            elif lbl_path.exists():
                lbl_path.unlink(missing_ok=True)
            return dict(target)


class SaveBallRequest(BaseModel):
    circles: list[dict[str, float]]
    verified: bool = True


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>RimSight · Basketball Circle Annotator</title>
<style>
  :root {
    --bg: #f4f6f9;
    --surface: #ffffff;
    --surface-2: #f1f5f9;
    --border: #e2e8f0;
    --text: #0f172a;
    --text-2: #334155;
    --muted: #64748b;
    --accent: #f97316;
    --accent-dark: #ea580c;
    --blue: #2563eb;
    --green: #10b981;
    --red: #ef4444;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { height: 100%; font-family: var(--sans); background: var(--bg); color: var(--text); font-size: 13px; overflow: hidden; user-select: none; }
  .app { display: flex; flex-direction: column; height: 100vh; }

  .topbar {
    height: 52px; padding: 0 16px; background: var(--surface); border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-shrink: 0;
  }
  .topbar-left, .topbar-right { display: flex; align-items: center; gap: 10px; }
  .brand { font-weight: 700; font-size: 14.5px; display: flex; align-items: center; gap: 8px; }
  .brand-dot { width: 10px; height: 10px; border-radius: 50%; background: var(--accent); box-shadow: 0 0 0 3px rgba(249,115,22,0.22); }
  .pill {
    padding: 4px 10px; border-radius: 999px; background: var(--surface-2); border: 1px solid var(--border);
    font-family: var(--mono); font-size: 11.5px; font-weight: 600; color: var(--text);
  }
  .pill.done { background: rgba(16,185,129,0.12); border-color: rgba(16,185,129,0.35); color: #047857; }
  .hint-bar { font-size: 11.5px; color: var(--muted); }
  kbd {
    display: inline-block; padding: 1px 5px; border-radius: 4px; background: var(--surface-2);
    border: 1px solid #cbd5e1; font-family: var(--mono); font-size: 10.5px; color: var(--text-2);
  }

  .main { display: flex; flex: 1; min-height: 0; }

  /* Left thumbnail list */
  .sidebar {
    width: 220px; background: var(--surface); border-right: 1px solid var(--border);
    display: flex; flex-direction: column; flex-shrink: 0;
  }
  .sidebar-head {
    padding: 10px 12px; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; gap: 6px;
  }
  .filter-tabs { display: flex; gap: 4px; }
  .ftab {
    border: 1px solid var(--border); background: var(--surface-2); color: var(--muted);
    padding: 3px 8px; border-radius: 6px; font-size: 11px; font-weight: 600; cursor: pointer;
  }
  .ftab.active { background: var(--text); color: #fff; border-color: var(--text); }
  .list { flex: 1; overflow-y: auto; padding: 6px; display: flex; flex-direction: column; gap: 3px; }
  .item {
    display: flex; align-items: center; justify-content: space-between; gap: 6px;
    padding: 7px 9px; border-radius: 8px; cursor: pointer; border: 1px solid transparent;
    transition: background 0.1s;
  }
  .item:hover { background: var(--surface-2); }
  .item.active { background: rgba(249,115,22,0.10); border-color: rgba(249,115,22,0.45); }
  .item-name { font-family: var(--mono); font-size: 11.5px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .badge {
    font-size: 10px; font-weight: 700; padding: 1px 6px; border-radius: 999px; flex-shrink: 0;
  }
  .badge.ok { background: rgba(16,185,129,0.14); color: #047857; }
  .badge.auto { background: rgba(245,158,11,0.16); color: #b45309; }
  .badge.todo { background: rgba(148,163,184,0.2); color: var(--muted); }

  /* Center canvas stage */
  .stage {
    flex: 1; position: relative; background: #1e293b; overflow: hidden; display: flex; align-items: center; justify-content: center;
  }
  canvas#main-canvas { width: 100%; height: 100%; display: block; cursor: crosshair; }
  canvas#loupe {
    position: absolute; right: 16px; bottom: 16px; width: 170px; height: 170px;
    border-radius: 50%; border: 3px solid rgba(255,255,255,0.92);
    box-shadow: 0 8px 24px rgba(0,0,0,0.45); pointer-events: none; display: none; background: #0f172a;
  }
  .stage-banner {
    position: absolute; top: 12px; left: 50%; transform: translateX(-50%);
    background: rgba(15,23,42,0.78); backdrop-filter: blur(8px); color: #f8fafc;
    padding: 5px 12px; border-radius: 999px; font-size: 11.5px; pointer-events: none;
    border: 1px solid rgba(255,255,255,0.14);
  }
  .toast {
    position: absolute; bottom: 16px; left: 50%; transform: translateX(-50%);
    background: #0f172a; color: #fff; padding: 7px 14px; border-radius: 8px;
    font-size: 12px; opacity: 0; transition: opacity 0.18s; pointer-events: none;
  }
  .toast.show { opacity: 1; }

  /* Right control panel */
  .panel {
    width: 300px; background: var(--surface); border-left: 1px solid var(--border);
    padding: 14px; display: flex; flex-direction: column; gap: 12px; overflow-y: auto; flex-shrink: 0;
  }
  .card {
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 10px; padding: 11px 12px;
    display: flex; flex-direction: column; gap: 9px;
  }
  .card-title { font-size: 11.5px; font-weight: 700; color: var(--text-2); text-transform: uppercase; letter-spacing: 0.04em; }
  .field-row { display: flex; flex-direction: column; gap: 4px; }
  .field-head { display: flex; align-items: center; justify-content: space-between; font-size: 12px; color: var(--text-2); }
  .mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }
  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  input[type="number"] {
    width: 100%; padding: 6px 8px; border-radius: 7px; border: 1px solid #cbd5e1;
    background: #fff; font-family: var(--mono); font-size: 12px; color: var(--text);
  }
  input[type="range"] { width: 100%; accent-color: var(--accent); cursor: pointer; }
  .btn {
    border: 1px solid var(--border); background: #fff; color: var(--text);
    padding: 8px 12px; border-radius: 8px; font-size: 12.5px; font-weight: 600; cursor: pointer;
    display: inline-flex; align-items: center; justify-content: center; gap: 6px; transition: all 0.12s;
  }
  .btn:hover { background: #f8fafc; border-color: #94a3b8; }
  .btn-primary { background: var(--accent); border-color: var(--accent); color: #fff; }
  .btn-primary:hover { background: var(--accent-dark); border-color: var(--accent-dark); }
  .btn-green { background: var(--green); border-color: var(--green); color: #fff; }
  .btn-green:hover { background: #059669; border-color: #059669; }
  .btn-danger { color: var(--red); border-color: rgba(239,68,68,0.35); background: rgba(239,68,68,0.06); }
  .btn-danger:hover { background: rgba(239,68,68,0.14); }
  .btn-row { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .circle-list { display: flex; flex-direction: column; gap: 5px; }
  .circle-chip {
    display: flex; align-items: center; justify-content: space-between;
    padding: 6px 8px; border-radius: 7px; background: #fff; border: 1px solid var(--border); cursor: pointer;
  }
  .circle-chip.active { border-color: var(--accent); background: rgba(249,115,22,0.08); }
  .help-list { font-size: 11.5px; line-height: 1.65; color: var(--muted); }
  .help-list b { color: var(--text-2); }
</style>
</head>
<body>
<div class="app">
  <header class="topbar">
    <div class="topbar-left">
      <div class="brand"><span class="brand-dot"></span>RimSight · 篮球圆框标注工具</div>
      <span class="pill done" id="progress-pill">0 / 0 Verified</span>
      <span class="pill" id="cur-file">--</span>
    </div>
    <div class="topbar-right">
      <span class="hint-bar">
        空白处拖拽画圆 · 拖中心点移动 · 拖白点/边沿调半径 · <kbd>Enter</kbd> 保存并下一张 · <kbd>A</kbd>/<kbd>D</kbd> 切换
      </span>
      <button class="btn" id="btn-reset-view" title="Shortcut: 0">Reset View</button>
    </div>
  </header>

  <div class="main">
    <aside class="sidebar">
      <div class="sidebar-head">
        <span style="font-weight:700;font-size:12px;">Frames</span>
        <div class="filter-tabs">
          <button class="ftab active" data-filter="all">All</button>
          <button class="ftab" data-filter="todo">Todo</button>
          <button class="ftab" data-filter="done">Done</button>
        </div>
      </div>
      <div class="list" id="frame-list"></div>
    </aside>

    <section class="stage" id="stage">
      <canvas id="main-canvas"></canvas>
      <canvas id="loupe" width="170" height="170"></canvas>
      <div class="stage-banner" id="stage-banner">拖动中心十字移动圆心 · 拖动外圈白色手柄调整半径（包裹完整篮球）</div>
      <div class="toast" id="toast"></div>
    </section>

    <aside class="panel">
      <div class="card">
        <div class="card-title">当前帧操作</div>
        <button class="btn btn-green" id="btn-save-next">✓ 确认保存 & 下一张未标 (Enter)</button>
        <div class="btn-row">
          <button class="btn" id="btn-prev">← 上一张 (A)</button>
          <button class="btn" id="btn-next">下一张 (D) →</button>
        </div>
        <button class="btn" id="btn-mark-empty">无篮球 (负样本) & 保存 (E)</button>
      </div>

      <div class="card">
        <div class="card-title">圆心 & 半径精确调节</div>
        <div class="field-row">
          <div class="field-head">
            <span>半径 Radius (px)</span>
            <span class="mono" id="val-r">--</span>
          </div>
          <input type="range" id="sl-r" min="8" max="600" step="0.5" value="80" />
        </div>
        <div class="grid-2">
          <div class="field-row">
            <label style="font-size:11px;color:var(--muted);">Center X (px)</label>
            <input type="number" id="inp-cx" step="1" />
          </div>
          <div class="field-row">
            <label style="font-size:11px;color:var(--muted);">Center Y (px)</label>
            <input type="number" id="inp-cy" step="1" />
          </div>
        </div>
        <div class="grid-2">
          <div class="field-row">
            <label style="font-size:11px;color:var(--muted);">Radius (px)</label>
            <input type="number" id="inp-r" step="1" min="4" />
          </div>
          <div class="field-row" style="justify-content:flex-end;">
            <button class="btn btn-danger" id="btn-del-circle" style="height:31px;">删除当前圆 (Del)</button>
          </div>
        </div>
        <button class="btn btn-primary" id="btn-add-center">+ 在画面中心添加圆框</button>
      </div>

      <div class="card">
        <div class="card-title">当前帧篮球列表 (<span id="circle-cnt">0</span>)</div>
        <div class="circle-list" id="circle-list"></div>
      </div>

      <div class="card">
        <div class="card-title">标注要点 & 快捷键</div>
        <div class="help-list">
          • <b>遮挡补全</b>：即使白色环/手挡住了篮球，请把橙色圆框拉到贴合<b>完整球体轮廓</b>，系统会自动导出正方形 YOLO 框。<br/>
          • <b>画圆</b>：在画面空白处按住左键拖出半径。<br/>
          • <b>改中心</b>：拖动圆内或中心十字。<br/>
          • <b>改半径</b>：拖动圆周白点、圆边缘、右侧滑条或 <kbd>[</kbd>/<kbd>]</kbd>（按住 <kbd>Shift</kbd> 滚轮也可调半径）。<br/>
          • <b>缩放/平移</b>：滚轮缩放，右键拖拽平移，<kbd>0</kbd> 重置视角。<br/>
          • 所有确认结果实时写入 <code>annotations.json</code> 与 <code>labels/*.txt</code>。
        </div>
      </div>
    </aside>
  </div>
</div>

<script>
(() => {
  const $ = (id) => document.getElementById(id);
  const canvas = $("main-canvas");
  const ctx = canvas.getContext("2d");
  const loupe = $("loupe");
  const lctx = loupe.getContext("2d");

  let items = [];
  let filterMode = "all";
  let curIdx = 0;
  let img = new Image();
  let imgLoaded = false;

  let circles = [];
  let selIdx = -1;

  // Viewport transform: screen = img * scale + offset
  let scale = 1.0, offX = 0, offY = 0;

  // Drag state: null | 'create' | 'move' | 'resize' | 'pan'
  let dragMode = null;
  let dragStartImg = null;
  let dragOrigCircle = null;
  let panStartScreen = null;
  let panOrigOff = null;
  let hoverPart = null; // 'center' | 'edge' | null
  let cursorImg = null;

  let toastTimer = null;
  function showToast(msg) {
    const t = $("toast");
    t.textContent = msg;
    t.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => t.classList.remove("show"), 1800);
  }

  function resizeCanvas() {
    const rect = $("stage").getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (imgLoaded) fitImage();
    draw();
  }

  function fitImage() {
    const rect = $("stage").getBoundingClientRect();
    const pad = 28;
    const sw = Math.max(100, rect.width - pad * 2);
    const sh = Math.max(100, rect.height - pad * 2);
    scale = Math.min(sw / img.naturalWidth, sh / img.naturalHeight);
    offX = (rect.width - img.naturalWidth * scale) * 0.5;
    offY = (rect.height - img.naturalHeight * scale) * 0.5;
  }

  function screenToImg(sx, sy) {
    return { x: (sx - offX) / scale, y: (sy - offY) / scale };
  }
  function imgToScreen(ix, iy) {
    return { x: ix * scale + offX, y: iy * scale + offY };
  }

  function syncControls() {
    $("circle-cnt").textContent = String(circles.length);
    const cl = $("circle-list");
    cl.innerHTML = "";
    circles.forEach((c, idx) => {
      const el = document.createElement("div");
      el.className = "circle-chip" + (idx === selIdx ? " active" : "");
      el.innerHTML = `<span class="mono" style="font-size:11.5px;">#${idx + 1} (${c.cx.toFixed(0)}, ${c.cy.toFixed(0)}) r=${c.r.toFixed(0)}</span>`;
      el.onclick = () => { selIdx = idx; syncControls(); draw(); };
      cl.appendChild(el);
    });

    const cur = selIdx >= 0 && selIdx < circles.length ? circles[selIdx] : null;
    const maxR = imgLoaded ? Math.round(Math.max(img.naturalWidth, img.naturalHeight) * 0.65) : 600;
    $("sl-r").max = String(maxR);
    if (cur) {
      $("sl-r").disabled = false;
      $("inp-cx").disabled = false;
      $("inp-cy").disabled = false;
      $("inp-r").disabled = false;
      $("sl-r").value = String(cur.r.toFixed(1));
      $("val-r").textContent = `${cur.r.toFixed(1)} px`;
      $("inp-cx").value = String(cur.cx.toFixed(1));
      $("inp-cy").value = String(cur.cy.toFixed(1));
      $("inp-r").value = String(cur.r.toFixed(1));
    } else {
      $("sl-r").disabled = true;
      $("inp-cx").disabled = true;
      $("inp-cy").disabled = true;
      $("inp-r").disabled = true;
      $("val-r").textContent = "--";
      $("inp-cx").value = "";
      $("inp-cy").value = "";
      $("inp-r").value = "";
    }
  }

  function drawLoupe(ix, iy) {
    if (!imgLoaded || !dragMode || dragMode === "pan") {
      loupe.style.display = "none";
      return;
    }
    loupe.style.display = "block";
    const size = 170;
    const zoom = 2.8;
    lctx.clearRect(0, 0, size, size);
    lctx.save();
    lctx.beginPath();
    lctx.arc(size / 2, size / 2, size / 2, 0, Math.PI * 2);
    lctx.clip();

    const srcHalf = (size / 2) / zoom;
    lctx.drawImage(img, ix - srcHalf, iy - srcHalf, srcHalf * 2, srcHalf * 2, 0, 0, size, size);

    // Draw selected circle inside loupe
    if (selIdx >= 0 && selIdx < circles.length) {
      const c = circles[selIdx];
      const lcx = (c.cx - ix) * zoom + size / 2;
      const lcy = (c.cy - iy) * zoom + size / 2;
      const lr = c.r * zoom;
      lctx.strokeStyle = "#fb923c";
      lctx.lineWidth = 2;
      lctx.beginPath();
      lctx.arc(lcx, lcy, lr, 0, Math.PI * 2);
      lctx.stroke();

      lctx.strokeStyle = "rgba(255,255,255,0.9)";
      lctx.lineWidth = 1.2;
      lctx.beginPath();
      lctx.moveTo(lcx - 8, lcy); lctx.lineTo(lcx + 8, lcy);
      lctx.moveTo(lcx, lcy - 8); lctx.lineTo(lcx, lcy + 8);
      lctx.stroke();
    }

    // Center crosshair of loupe
    lctx.strokeStyle = "rgba(56,189,248,0.85)";
    lctx.lineWidth = 1;
    lctx.beginPath();
    lctx.moveTo(size / 2 - 10, size / 2); lctx.lineTo(size / 2 + 10, size / 2);
    lctx.moveTo(size / 2, size / 2 - 10); lctx.lineTo(size / 2, size / 2 + 10);
    lctx.stroke();
    lctx.restore();
  }

  function draw() {
    const rect = $("stage").getBoundingClientRect();
    ctx.clearRect(0, 0, rect.width, rect.height);
    if (!imgLoaded) return;

    ctx.drawImage(img, offX, offY, img.naturalWidth * scale, img.naturalHeight * scale);

    circles.forEach((c, idx) => {
      const isSel = idx === selIdx;
      const sc = imgToScreen(c.cx, c.cy);
      const sr = c.r * scale;

      // Dashed YOLO square bounding box (clipped to image bounds)
      const x1 = Math.max(0, c.cx - c.r), y1 = Math.max(0, c.cy - c.r);
      const x2 = Math.min(img.naturalWidth, c.cx + c.r), y2 = Math.min(img.naturalHeight, c.cy + c.r);
      const p1 = imgToScreen(x1, y1), p2 = imgToScreen(x2, y2);
      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = isSel ? "rgba(56, 189, 248, 0.85)" : "rgba(148, 163, 184, 0.55)";
      ctx.lineWidth = 1.4;
      ctx.strokeRect(p1.x, p1.y, p2.x - p1.x, p2.y - p1.y);
      ctx.restore();

      // Translucent orange circle
      ctx.save();
      ctx.beginPath();
      ctx.arc(sc.x, sc.y, Math.max(2, sr), 0, Math.PI * 2);
      ctx.fillStyle = isSel ? "rgba(249, 115, 22, 0.24)" : "rgba(249, 115, 22, 0.14)";
      ctx.fill();
      ctx.strokeStyle = isSel ? "#fb923c" : "rgba(251, 146, 60, 0.72)";
      ctx.lineWidth = isSel ? 2.6 : 1.8;
      ctx.stroke();

      // Center handle + crosshair
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(sc.x - 10, sc.y); ctx.lineTo(sc.x + 10, sc.y);
      ctx.moveTo(sc.x, sc.y - 10); ctx.lineTo(sc.x, sc.y + 10);
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(sc.x, sc.y, isSel ? 5.5 : 4, 0, Math.PI * 2);
      ctx.fillStyle = isSel ? "#f97316" : "#fb923c";
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.stroke();

      // Dedicated radius handle on 3 o'clock & 9 o'clock / 12 o'clock / 6 o'clock
      if (isSel) {
        const handles = [
          [sc.x + sr, sc.y],
          [sc.x - sr, sc.y],
          [sc.x, sc.y - sr],
          [sc.x, sc.y + sr],
        ];
        // Radius line to right handle
        ctx.setLineDash([3, 3]);
        ctx.strokeStyle = "rgba(255,255,255,0.75)";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(sc.x, sc.y); ctx.lineTo(sc.x + sr, sc.y);
        ctx.stroke();
        ctx.setLineDash([]);

        for (const [hx, hy] of handles) {
          ctx.beginPath();
          ctx.arc(hx, hy, 5.5, 0, Math.PI * 2);
          ctx.fillStyle = "#ffffff";
          ctx.fill();
          ctx.strokeStyle = "#ea580c";
          ctx.lineWidth = 2.2;
          ctx.stroke();
        }
      }
      ctx.restore();
    });

    if (cursorImg) drawLoupe(cursorImg.x, cursorImg.y);
  }

  function hitTest(sx, sy) {
    // Check selected circle first, then others
    const order = [];
    if (selIdx >= 0 && selIdx < circles.length) order.push(selIdx);
    for (let i = circles.length - 1; i >= 0; i--) {
      if (i !== selIdx) order.push(i);
    }
    for (const i of order) {
      const c = circles[i];
      const sc = imgToScreen(c.cx, c.cy);
      const sr = c.r * scale;
      const dist = Math.hypot(sx - sc.x, sy - sc.y);
      // Near perimeter or radius handles -> resize
      if (Math.abs(dist - sr) <= 11) {
        return { idx: i, part: "edge" };
      }
      // Inside circle or center -> move
      if (dist < sr) {
        return { idx: i, part: "center" };
      }
    }
    return null;
  }

  canvas.addEventListener("contextmenu", (e) => e.preventDefault());

  canvas.addEventListener("mousedown", (e) => {
    if (!imgLoaded) return;
    const rect = canvas.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    const ip = screenToImg(sx, sy);
    cursorImg = ip;

    if (e.button === 2 || e.button === 1 || e.altKey) {
      dragMode = "pan";
      panStartScreen = { x: sx, y: sy };
      panOrigOff = { x: offX, y: offY };
      canvas.style.cursor = "grabbing";
      return;
    }

    const hit = hitTest(sx, sy);
    if (hit) {
      selIdx = hit.idx;
      dragStartImg = ip;
      dragOrigCircle = { ...circles[selIdx] };
      dragMode = hit.part === "edge" ? "resize" : "move";
      syncControls();
      draw();
      return;
    }

    // Create new circle centered at mousedown
    const nc = { cx: ip.x, cy: ip.y, r: 10 };
    circles.push(nc);
    selIdx = circles.length - 1;
    dragMode = "create";
    dragStartImg = ip;
    syncControls();
    draw();
  });

  window.addEventListener("mousemove", (e) => {
    if (!imgLoaded) return;
    const rect = canvas.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    const ip = screenToImg(sx, sy);
    cursorImg = ip;

    if (dragMode === "pan") {
      offX = panOrigOff.x + (sx - panStartScreen.x);
      offY = panOrigOff.y + (sy - panStartScreen.y);
      draw();
      return;
    }
    if (dragMode === "move" && selIdx >= 0) {
      circles[selIdx].cx = dragOrigCircle.cx + (ip.x - dragStartImg.x);
      circles[selIdx].cy = dragOrigCircle.cy + (ip.y - dragStartImg.y);
      syncControls();
      draw();
      return;
    }
    if ((dragMode === "resize" || dragMode === "create") && selIdx >= 0) {
      const c = circles[selIdx];
      c.r = Math.max(6, Math.hypot(ip.x - c.cx, ip.y - c.cy));
      syncControls();
      draw();
      return;
    }

    const hit = hitTest(sx, sy);
    if (!hit) canvas.style.cursor = "crosshair";
    else canvas.style.cursor = hit.part === "edge" ? "nwse-resize" : "move";
  });

  window.addEventListener("mouseup", () => {
    if (dragMode === "create" && selIdx >= 0 && circles[selIdx].r < 12) {
      // Tiny accidental click -> give reasonable default radius
      circles[selIdx].r = Math.round(Math.min(img.naturalWidth, img.naturalHeight) * 0.08);
      syncControls();
    }
    dragMode = null;
    loupe.style.display = "none";
    canvas.style.cursor = "crosshair";
    draw();
  });

  canvas.addEventListener("wheel", (e) => {
    if (!imgLoaded) return;
    e.preventDefault();
    if (e.shiftKey && selIdx >= 0) {
      const delta = e.deltaY < 0 ? 4 : -4;
      circles[selIdx].r = Math.max(6, circles[selIdx].r + delta);
      syncControls();
      draw();
      return;
    }
    const rect = canvas.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    const before = screenToImg(sx, sy);
    const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
    scale = Math.max(0.1, Math.min(12.0, scale * factor));
    offX = sx - before.x * scale;
    offY = sy - before.y * scale;
    draw();
  }, { passive: false });

  // Sidebar & Data loading
  function renderList() {
    const box = $("frame-list");
    box.innerHTML = "";
    const verified = items.filter((it) => it.verified).length;
    $("progress-pill").textContent = `${verified} / ${items.length} Verified`;

    items.forEach((it, idx) => {
      if (filterMode === "todo" && it.verified) return;
      if (filterMode === "done" && !it.verified) return;
      const el = document.createElement("div");
      el.className = "item" + (idx === curIdx ? " active" : "");
      let bCls = "todo", bTxt = "TODO";
      if (it.verified) { bCls = "ok"; bTxt = `✓ ${it.circles.length}`; }
      else if (it.circles && it.circles.length > 0) { bCls = "auto"; bTxt = "AUTO"; }
      el.innerHTML = `<span class="item-name">${String(idx + 1).padStart(2, "0")} · ${it.stem}</span><span class="badge ${bCls}">${bTxt}</span>`;
      el.onclick = () => selectIndex(idx);
      box.appendChild(el);
    });
  }

  function selectIndex(idx) {
    if (!items.length) return;
    curIdx = Math.max(0, Math.min(items.length - 1, idx));
    const it = items[curIdx];
    $("cur-file").textContent = `${curIdx + 1}/${items.length} · ${it.filename}`;
    circles = (it.circles || []).map((c) => ({ cx: Number(c.cx), cy: Number(c.cy), r: Number(c.r) }));
    selIdx = circles.length > 0 ? 0 : -1;
    imgLoaded = false;
    img = new Image();
    img.onload = () => {
      imgLoaded = true;
      fitImage();
      syncControls();
      draw();
    };
    img.src = `/api/image/${encodeURIComponent(it.filename)}`;
    renderList();
    syncControls();
    const activeEl = $("frame-list").querySelector(".item.active");
    if (activeEl) activeEl.scrollIntoView({ block: "nearest" });
  }

  async function saveCurrent(verified = true, advance = true) {
    if (!items.length) return;
    const it = items[curIdx];
    const res = await fetch(`/api/annotate/${encodeURIComponent(it.filename)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ circles, verified }),
    });
    if (!res.ok) {
      showToast("Save failed!");
      return;
    }
    const updated = await res.json();
    items[curIdx] = updated.item;
    renderList();
    showToast(`Saved ${it.stem} (${circles.length} ball${circles.length === 1 ? "" : "s"})`);

    if (advance) {
      // Jump to next unverified item, or next item if all done
      let nextIdx = -1;
      for (let step = 1; step <= items.length; step++) {
        const cand = (curIdx + step) % items.length;
        if (!items[cand].verified) { nextIdx = cand; break; }
      }
      if (nextIdx >= 0) selectIndex(nextIdx);
      else if (curIdx + 1 < items.length) selectIndex(curIdx + 1);
      else showToast("全部标注已完成！可以通知我开始训练。");
    }
  }

  // Control bindings
  $("sl-r").addEventListener("input", (e) => {
    if (selIdx < 0) return;
    circles[selIdx].r = parseFloat(e.target.value);
    syncControls();
    draw();
  });
  $("inp-cx").addEventListener("change", (e) => {
    if (selIdx < 0) return;
    circles[selIdx].cx = parseFloat(e.target.value) || 0;
    syncControls();
    draw();
  });
  $("inp-cy").addEventListener("change", (e) => {
    if (selIdx < 0) return;
    circles[selIdx].cy = parseFloat(e.target.value) || 0;
    syncControls();
    draw();
  });
  $("inp-r").addEventListener("change", (e) => {
    if (selIdx < 0) return;
    circles[selIdx].r = Math.max(4, parseFloat(e.target.value) || 10);
    syncControls();
    draw();
  });

  $("btn-add-center").addEventListener("click", () => {
    if (!imgLoaded) return;
    const r = Math.round(Math.min(img.naturalWidth, img.naturalHeight) * 0.14);
    circles.push({ cx: img.naturalWidth * 0.5, cy: img.naturalHeight * 0.5, r });
    selIdx = circles.length - 1;
    syncControls();
    draw();
  });
  $("btn-del-circle").addEventListener("click", () => {
    if (selIdx < 0) return;
    circles.splice(selIdx, 1);
    selIdx = circles.length ? Math.min(selIdx, circles.length - 1) : -1;
    syncControls();
    draw();
  });
  $("btn-save-next").addEventListener("click", () => saveCurrent(true, true));
  $("btn-mark-empty").addEventListener("click", () => {
    circles = [];
    selIdx = -1;
    syncControls();
    draw();
    saveCurrent(true, true);
  });
  $("btn-prev").addEventListener("click", () => selectIndex(curIdx - 1));
  $("btn-next").addEventListener("click", () => selectIndex(curIdx + 1));
  $("btn-reset-view").addEventListener("click", () => { if (imgLoaded) { fitImage(); draw(); } });

  document.querySelectorAll(".ftab").forEach((b) => {
    b.addEventListener("click", () => {
      document.querySelectorAll(".ftab").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      filterMode = b.dataset.filter;
      renderList();
    });
  });

  window.addEventListener("keydown", (e) => {
    if (e.target && ["INPUT", "TEXTAREA"].includes(e.target.tagName)) return;
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); saveCurrent(true, true); }
    else if (e.key === "a" || e.key === "A" || (e.key === "ArrowLeft" && !e.shiftKey)) { e.preventDefault(); selectIndex(curIdx - 1); }
    else if (e.key === "d" || e.key === "D" || (e.key === "ArrowRight" && !e.shiftKey)) { e.preventDefault(); selectIndex(curIdx + 1); }
    else if (e.key === "e" || e.key === "E") { e.preventDefault(); $("btn-mark-empty").click(); }
    else if (e.key === "0") { e.preventDefault(); if (imgLoaded) { fitImage(); draw(); } }
    else if ((e.key === "Delete" || e.key === "Backspace") && selIdx >= 0) { e.preventDefault(); $("btn-del-circle").click(); }
    else if ((e.key === "[" || e.key === "-") && selIdx >= 0) {
      e.preventDefault();
      circles[selIdx].r = Math.max(6, circles[selIdx].r - (e.shiftKey ? 8 : 2));
      syncControls(); draw();
    } else if ((e.key === "]" || e.key === "=" || e.key === "+") && selIdx >= 0) {
      e.preventDefault();
      circles[selIdx].r += e.shiftKey ? 8 : 2;
      syncControls(); draw();
    } else if (e.shiftKey && selIdx >= 0 && ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(e.key)) {
      e.preventDefault();
      if (e.key === "ArrowLeft") circles[selIdx].cx -= 2;
      if (e.key === "ArrowRight") circles[selIdx].cx += 2;
      if (e.key === "ArrowUp") circles[selIdx].cy -= 2;
      if (e.key === "ArrowDown") circles[selIdx].cy += 2;
      syncControls(); draw();
    }
  });

  window.addEventListener("resize", resizeCanvas);

  async function boot() {
    const res = await fetch("/api/items");
    const data = await res.json();
    items = data.items || [];
    resizeCanvas();
    const firstTodo = items.findIndex((it) => !it.verified);
    selectIndex(firstTodo >= 0 ? firstTodo : 0);
  }
  boot();
})();
</script>
</body>
</html>
"""


def create_app(store: BallAnnotationStore) -> FastAPI:
    app = FastAPI(title="RimSight Basketball Circle Annotator")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return HTML_PAGE

    @app.get("/api/items")
    def api_items() -> dict[str, Any]:
        return store.list_items()

    @app.get("/api/image/{filename}")
    def api_image(filename: str) -> FileResponse:
        path = (store.images_dir / filename).resolve()
        if path.parent != store.images_dir or not path.exists():
            raise HTTPException(status_code=404, detail="Image not found")
        return FileResponse(path)

    @app.post("/api/annotate/{filename}")
    def api_annotate(filename: str, body: SaveBallRequest) -> dict[str, Any]:
        try:
            item = store.update_item(filename, body.circles, verified=body.verified)
            return {"ok": True, "item": item}
        except KeyError:
            raise HTTPException(status_code=404, detail="Frame not found")

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive basketball circle annotator web UI.")
    parser.add_argument(
        "--dir",
        type=Path,
        default=Path("datasets/basketball/ball_ee_labeled"),
        help="Working directory containing images/ subdirectory",
    )
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8092)
    args = parser.parse_args()

    store = BallAnnotationStore(args.dir)
    app = create_app(store)
    lan_ip = _detect_lan_ip()
    print(f"[rimsight-annotate-ball] dir  : {store.root}")
    print(f"[rimsight-annotate-ball] local: http://127.0.0.1:{args.port}")
    print(f"[rimsight-annotate-ball] lan  : http://{lan_ip}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
