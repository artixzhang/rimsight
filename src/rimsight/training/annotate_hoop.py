"""Interactive web-based 4-corner backboard keypoint annotation tool.

Launches a lightweight FastAPI server serving a clean single-page canvas editor with:
- Drag-to-refine existing 4 corners [TL, TR, BR, BL] OR clear & click 4 fresh corners (auto-ordered)
- Live 4x magnifier loupe around cursor for sub-pixel corner placement
- Wheel zoom, pan, auto-zoom to backboard ROI, undo, exclude/drop toggle
- Instant auto-save to annotations.json AND YOLO-Pose 5-kpt labels/*.txt
"""

from __future__ import annotations

import argparse
import json
import socket
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel

from ..perception.hoop import DEFAULT_OFFSET_RATIO, compute_hoop_from_corners, order_quad_corners
from .prepare_hoop import format_pose_line

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _detect_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return str(s.getsockname()[0])
    except Exception:
        return "127.0.0.1"


class FramePatch(BaseModel):
    corners_xy: list[list[float]] | None = None
    verified: bool | None = None
    excluded: bool | None = None


class AnnotationStore:
    def __init__(self, data_dir: Path, offset_ratio: float = DEFAULT_OFFSET_RATIO) -> None:
        self.data_dir = data_dir.resolve()
        self.img_dir = self.data_dir / "images"
        self.lbl_dir = self.data_dir / "labels"
        self.ann_path = self.data_dir / "annotations.json"
        self.offset_ratio = float(offset_ratio)

        self.img_dir.mkdir(parents=True, exist_ok=True)
        self.lbl_dir.mkdir(parents=True, exist_ok=True)
        self.records: list[dict[str, Any]] = self._load_or_init()
        self._sync_all_yolo_labels()

    def _load_or_init(self) -> list[dict[str, Any]]:
        if self.ann_path.exists():
            recs = json.loads(self.ann_path.read_text(encoding="utf-8"))
            for idx, r in enumerate(recs):
                r.setdefault("id", idx)
                r.setdefault("verified", False)
                r.setdefault("excluded", False)
            return recs

        recs: list[dict[str, Any]] = []
        for idx, p in enumerate(sorted(self.img_dir.iterdir())):
            if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
                continue
            im = cv2.imread(str(p))
            if im is None:
                continue
            h, w = im.shape[:2]
            recs.append(
                {
                    "id": idx,
                    "stem": p.stem,
                    "filename": p.name,
                    "w": int(w),
                    "h": int(h),
                    "corners_xy": [],
                    "verified": False,
                    "excluded": False,
                }
            )
        self._save_json(recs)
        return recs

    def _image_path(self, rec: dict[str, Any]) -> Path:
        if "filename" in rec:
            p = self.img_dir / rec["filename"]
            if p.exists():
                return p
        for ext in (".jpg", ".jpeg", ".png", ".webp"):
            p = self.img_dir / f"{rec['stem']}{ext}"
            if p.exists():
                return p
        raise FileNotFoundError(f"Image not found for stem: {rec['stem']}")

    def _save_json(self, recs: list[dict[str, Any]] | None = None) -> None:
        data = self.records if recs is None else recs
        self.ann_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    def _write_yolo_label(self, rec: dict[str, Any]) -> None:
        lbl_path = self.lbl_dir / f"{rec['stem']}.txt"
        corners = rec.get("corners_xy") or []
        if rec.get("excluded") or len(corners) != 4:
            if lbl_path.exists():
                lbl_path.unlink()
            return
        q = np.array(corners, dtype=np.float64)
        q = order_quad_corners(q)
        w, h = float(rec["w"]), float(rec["h"])
        q_norm = np.clip(q / np.array([w, h], dtype=np.float64), 0.0, 1.0)
        hp_norm = np.clip(compute_hoop_from_corners(q_norm, offset_ratio=self.offset_ratio), 0.0, 1.0)
        lbl_path.write_text(format_pose_line(0, q_norm, hp_norm) + "\n", encoding="utf-8")

    def _sync_all_yolo_labels(self) -> None:
        for r in self.records:
            self._write_yolo_label(r)

    def get_record(self, rec_id: int) -> dict[str, Any]:
        for r in self.records:
            if int(r["id"]) == rec_id:
                return r
        raise KeyError(rec_id)

    def update(self, rec_id: int, patch: FramePatch) -> dict[str, Any]:
        rec = self.get_record(rec_id)
        if patch.corners_xy is not None:
            if len(patch.corners_xy) == 4:
                q = order_quad_corners(np.array(patch.corners_xy, dtype=np.float64))
                q[:, 0] = np.clip(q[:, 0], 0.0, float(rec["w"] - 1))
                q[:, 1] = np.clip(q[:, 1], 0.0, float(rec["h"] - 1))
                rec["corners_xy"] = [[round(float(x), 2), round(float(y), 2)] for x, y in q]
            elif len(patch.corners_xy) == 0:
                rec["corners_xy"] = []
            else:
                raise ValueError("corners_xy must contain either 0 or 4 points")
        if patch.verified is not None:
            rec["verified"] = bool(patch.verified)
            if rec["verified"]:
                rec["excluded"] = False
        if patch.excluded is not None:
            rec["excluded"] = bool(patch.excluded)
            if rec["excluded"]:
                rec["verified"] = False
        self._save_json()
        self._write_yolo_label(rec)
        return rec

    def summary(self) -> dict[str, int]:
        total = len(self.records)
        verified = sum(1 for r in self.records if r.get("verified"))
        excluded = sum(1 for r in self.records if r.get("excluded"))
        labeled = sum(
            1 for r in self.records if not r.get("excluded") and len(r.get("corners_xy") or []) == 4
        )
        return {
            "total": total,
            "verified": verified,
            "excluded": excluded,
            "labeled": labeled,
            "pending": total - verified - excluded,
        }


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>RimSight · 篮板四角点标注工具</title>
<style>
  :root {
    --bg: #f5f6f8;
    --panel: #ffffff;
    --border: #e2e6ec;
    --text: #181c24;
    --muted: #667085;
    --accent: #2563eb;
    --accent-hover: #1d4ed8;
    --green: #16a34a;
    --red: #dc2626;
    --amber: #d97706;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif;
    background: var(--bg);
    color: var(--text);
    height: 100vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
    user-select: none;
  }
  header {
    height: 52px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    padding: 0 18px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    flex-shrink: 0;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 600;
    font-size: 15px;
  }
  .badge {
    font-size: 12px;
    padding: 3px 9px;
    border-radius: 999px;
    background: #eef2ff;
    color: var(--accent);
    font-weight: 500;
  }
  .badge.ok { background: #dcfce7; color: #15803d; }
  .badge.warn { background: #fef3c7; color: #b45309; }
  .badge.drop { background: #fee2e2; color: #b91c1c; }
  .toolbar {
    display: flex;
    align-items: center;
    gap: 8px;
  }
  button {
    font-family: inherit;
    font-size: 13px;
    font-weight: 500;
    padding: 6px 12px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--panel);
    color: var(--text);
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    transition: background .12s, border-color .12s;
  }
  button:hover { background: #f1f5f9; border-color: #cbd5e1; }
  button.primary { background: var(--accent); color: #fff; border-color: var(--accent); }
  button.primary:hover { background: var(--accent-hover); }
  button.success { background: var(--green); color: #fff; border-color: var(--green); }
  button.success:hover { background: #15803d; }
  button.danger { color: var(--red); border-color: #fecaca; background: #fff5f5; }
  button.danger:hover { background: #fee2e2; }
  button.active { background: #eff6ff; border-color: var(--accent); color: var(--accent); }
  .kbd {
    font-size: 11px;
    padding: 1px 5px;
    border-radius: 4px;
    background: rgba(0,0,0,.07);
    color: inherit;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  button.primary .kbd, button.success .kbd { background: rgba(255,255,255,.22); }

  main {
    flex: 1;
    display: flex;
    min-height: 0;
  }
  aside {
    width: 248px;
    background: var(--panel);
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    flex-shrink: 0;
  }
  .aside-head {
    padding: 12px 14px;
    border-bottom: 1px solid var(--border);
    font-size: 12px;
    color: var(--muted);
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .prog-bar {
    height: 6px;
    background: #e5e7eb;
    border-radius: 999px;
    overflow: hidden;
  }
  .prog-fill {
    height: 100%;
    background: var(--green);
    width: 0%;
    transition: width .2s;
  }
  .frame-list {
    flex: 1;
    overflow-y: auto;
    padding: 6px;
  }
  .frame-item {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 8px 10px;
    border-radius: 8px;
    cursor: pointer;
    font-size: 12.5px;
    margin-bottom: 2px;
    border: 1px solid transparent;
  }
  .frame-item:hover { background: #f8fafc; }
  .frame-item.selected {
    background: #eff6ff;
    border-color: #bfdbfe;
    color: var(--accent);
    font-weight: 600;
  }
  .frame-item.excluded { opacity: 0.55; text-decoration: line-through; }
  .dot {
    width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0;
    background: #cbd5e1;
  }
  .dot.verified { background: var(--green); }
  .dot.excluded { background: var(--red); }

  .stage-wrap {
    flex: 1;
    position: relative;
    background: #11141a;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  canvas#editor {
    width: 100%;
    height: 100%;
    display: block;
    cursor: crosshair;
  }
  .hud-top {
    position: absolute;
    top: 12px;
    left: 14px;
    background: rgba(255,255,255,.94);
    backdrop-filter: blur(8px);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 7px 12px;
    font-size: 12.5px;
    display: flex;
    align-items: center;
    gap: 12px;
    box-shadow: 0 4px 14px rgba(0,0,0,.12);
    pointer-events: none;
  }
  .hud-bottom {
    position: absolute;
    bottom: 12px;
    left: 50%;
    transform: translateX(-50%);
    background: rgba(255,255,255,.94);
    backdrop-filter: blur(8px);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 7px 14px;
    font-size: 12px;
    color: var(--muted);
    display: flex;
    align-items: center;
    gap: 14px;
    box-shadow: 0 4px 14px rgba(0,0,0,.12);
    pointer-events: none;
    white-space: nowrap;
  }
  .legend-dot {
    display: inline-block;
    width: 9px; height: 9px; border-radius: 50%;
    margin-right: 3px; vertical-align: middle;
  }
  #loupe {
    position: absolute;
    pointer-events: none;
    width: 176px;
    height: 176px;
    border-radius: 50%;
    border: 2.5px solid #fff;
    box-shadow: 0 8px 28px rgba(0,0,0,.45);
    display: none;
    z-index: 20;
  }
  .toast {
    position: absolute;
    top: 12px;
    right: 16px;
    background: #111827;
    color: #fff;
    padding: 7px 13px;
    border-radius: 8px;
    font-size: 12.5px;
    opacity: 0;
    transition: opacity .2s;
    pointer-events: none;
  }
  .toast.show { opacity: 0.94; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>RimSight · 篮板四角点手动标注</span>
    <span class="badge" id="dirBadge">加载中...</span>
    <span class="badge ok" id="saveBadge">自动保存</span>
  </div>
  <div class="toolbar">
    <button onclick="prevFrame()" title="上一帧 (A / ←)">← 上一帧 <span class="kbd">A</span></button>
    <button onclick="nextFrame()" title="下一帧 (D / →)">下一帧 → <span class="kbd">D</span></button>
    <button onclick="clearCorners()" title="清空当前4点，重新依次点击4个角点 (R)">重标 4 点 <span class="kbd">R</span></button>
    <button onclick="undoAction()" title="撤销 (Ctrl+Z)">撤销 <span class="kbd">Z</span></button>
    <button id="btnZoomRoi" onclick="toggleZoomMode()" title="切换框选放大 / 全图 (F)">放大篮板 <span class="kbd">F</span></button>
    <button id="btnExclude" class="danger" onclick="toggleExclude()" title="剔除模糊或不需要的帧 (X)">剔除帧 <span class="kbd">X</span></button>
    <button class="success" onclick="verifyAndNext()" title="确认当前帧并跳下一帧 (Space / Enter)">确认并下一帧 <span class="kbd">Space</span></button>
  </div>
</header>

<main>
  <aside>
    <div class="aside-head">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <span id="progressText">已确认 0 / 0</span>
        <span id="excludedText" style="color:var(--red);"></span>
      </div>
      <div class="prog-bar"><div class="prog-fill" id="progFill"></div></div>
      <div style="font-size:11.5px;line-height:1.45;">
        直接<b>拖拽任意角点</b>微调，或按 <span class="kbd">R</span> 清空后在图上<b>依次点 4 个外角</b>（自动排为 TL/TR/BR/BL）。滚轮缩放，右键拖拽平移。
      </div>
    </div>
    <div class="frame-list" id="frameList"></div>
  </aside>

  <div class="stage-wrap" id="stageWrap">
    <canvas id="editor"></canvas>
    <canvas id="loupe" width="176" height="176"></canvas>
    <div class="hud-top">
      <strong id="hudName">#00</strong>
      <span id="hudStatus" class="badge warn">待确认</span>
      <span id="hudHint" style="color:var(--muted);">拖拽角点微调</span>
    </div>
    <div class="hud-bottom">
      <span><i class="legend-dot" style="background:#ef4444"></i>TL 左上</span>
      <span><i class="legend-dot" style="background:#22c55e"></i>TR 右上</span>
      <span><i class="legend-dot" style="background:#3b82f6"></i>BR 右下</span>
      <span><i class="legend-dot" style="background:#eab308"></i>BL 左下</span>
      <span><i class="legend-dot" style="background:#06b6d4"></i>Hoop (自动推算)</span>
      <span>｜ 按住 <span class="kbd">Alt</span> 或拖动角点显示 4× 放大镜</span>
    </div>
    <div class="toast" id="toast">已保存</div>
  </div>
</main>

<script>
const COLORS = ['#ef4444', '#22c55e', '#3b82f6', '#eab308'];
const NAMES = ['TL', 'TR', 'BR', 'BL'];

let records = [];
let curIdx = 0;
let img = new Image();
let imgLoaded = false;

// Current editable corners in image pixel space
let corners = [];     // array of [x, y], length 0..4
let undoStack = [];

// Viewport transform: screen = offset + imgPt * scale
let scale = 1.0;
let ox = 0.0, oy = 0.0;
let roiZoomed = false;

// Interaction state
let dragCorner = -1;
let hoverCorner = -1;
let isPanning = false;
let panStart = [0, 0];
let panOrigin = [0, 0];
let mouseScreen = [0, 0];
let mouseInCanvas = false;
let altPressed = false;

const canvas = document.getElementById('editor');
const ctx = canvas.getContext('2d');
const loupe = document.getElementById('loupe');
const lctx = loupe.getContext('2d');
const stageWrap = document.getElementById('stageWrap');

function showToast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.remove('show'), 1100);
}

function imgToScreen(p) { return [ox + p[0] * scale, oy + p[1] * scale]; }
function screenToImg(p) { return [(p[0] - ox) / scale, (p[1] - oy) / scale]; }

function orderQuad(pts) {
  if (pts.length !== 4) return pts;
  const sortedX = [...pts].sort((a, b) => a[0] - b[0]);
  const left = sortedX.slice(0, 2).sort((a, b) => a[1] - b[1]);
  const right = sortedX.slice(2, 4).sort((a, b) => a[1] - b[1]);
  return [left[0], right[0], right[1], left[1]];
}

function computeHoop(q) {
  const topMid = [(q[0][0] + q[1][0]) * 0.5, (q[0][1] + q[1][1]) * 0.5];
  const botMid = [(q[3][0] + q[2][0]) * 0.5, (q[3][1] + q[2][1]) * 0.5];
  return [botMid[0] + (topMid[0] - botMid[0]) * 0.20, botMid[1] + (topMid[1] - botMid[1]) * 0.20];
}

function resizeCanvas() {
  const rect = stageWrap.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.floor(rect.width * dpr));
  canvas.height = Math.max(1, Math.floor(rect.height * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  if (imgLoaded) {
    if (roiZoomed && corners.length === 4) zoomToRoi();
    else fitImage();
  }
  draw();
}

function fitImage() {
  const rect = stageWrap.getBoundingClientRect();
  const pad = 28;
  const sx = (rect.width - pad * 2) / img.naturalWidth;
  const sy = (rect.height - pad * 2) / img.naturalHeight;
  scale = Math.min(sx, sy);
  ox = (rect.width - img.naturalWidth * scale) * 0.5;
  oy = (rect.height - img.naturalHeight * scale) * 0.5;
  roiZoomed = false;
  document.getElementById('btnZoomRoi').classList.remove('active');
}

function zoomToRoi() {
  if (corners.length !== 4) { fitImage(); return; }
  const rect = stageWrap.getBoundingClientRect();
  const xs = corners.map(p => p[0]), ys = corners.map(p => p[1]);
  const minX = Math.min(...xs), maxX = Math.max(...xs);
  const minY = Math.min(...ys), maxY = Math.max(...ys);
  const bw = Math.max(80, maxX - minX);
  const bh = Math.max(60, maxY - minY);
  const cx = (minX + maxX) * 0.5, cy = (minY + maxY) * 0.5;
  const sx = (rect.width * 0.62) / bw;
  const sy = (rect.height * 0.62) / bh;
  scale = Math.min(sx, sy, 4.5);
  ox = rect.width * 0.5 - cx * scale;
  oy = rect.height * 0.5 - cy * scale;
  roiZoomed = true;
  document.getElementById('btnZoomRoi').classList.add('active');
}

function toggleZoomMode() {
  if (roiZoomed) fitImage();
  else zoomToRoi();
  draw();
}

function renderList() {
  const list = document.getElementById('frameList');
  list.innerHTML = '';
  let verified = 0, excluded = 0;
  records.forEach((r, i) => {
    if (r.verified) verified++;
    if (r.excluded) excluded++;
    const div = document.createElement('div');
    div.className = 'frame-item' + (i === curIdx ? ' selected' : '') + (r.excluded ? ' excluded' : '');
    const dotCls = r.verified ? 'verified' : (r.excluded ? 'excluded' : '');
    const tag = r.verified ? '已确认' : (r.excluded ? '已剔除' : (r.corners_xy.length === 4 ? '待确认' : '未标'));
    div.innerHTML = `
      <div style="display:flex;align-items:center;gap:8px;overflow:hidden;">
        <span class="dot ${dotCls}"></span>
        <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">#${String(r.id).padStart(2,'0')} ${r.stem.replace(/^slai_/,'')}</span>
      </div>
      <span style="font-size:11px;color:var(--muted);flex-shrink:0;">${tag}</span>
    `;
    div.onclick = () => selectFrame(i);
    list.appendChild(div);
  });
  document.getElementById('progressText').textContent = `已确认 ${verified} / ${records.length}`;
  document.getElementById('excludedText').textContent = excluded ? `剔除 ${excluded}` : '';
  document.getElementById('progFill').style.width = `${records.length ? (verified / records.length * 100) : 0}%`;

  const sel = list.children[curIdx];
  if (sel) sel.scrollIntoView({ block: 'nearest' });
}

function updateHud() {
  const r = records[curIdx];
  if (!r) return;
  document.getElementById('hudName').textContent = `#${String(r.id).padStart(2,'0')}  ${r.stem}  (${r.w}×${r.h})`;
  const st = document.getElementById('hudStatus');
  if (r.excluded) { st.className = 'badge drop'; st.textContent = '已剔除'; }
  else if (r.verified) { st.className = 'badge ok'; st.textContent = '已确认 ✓'; }
  else { st.className = 'badge warn'; st.textContent = '待确认'; }

  const hint = document.getElementById('hudHint');
  if (corners.length < 4) {
    hint.textContent = `请点击第 ${corners.length + 1} / 4 个外框角点（任意顺序，点完自动排序）`;
  } else {
    hint.textContent = '拖拽角点微调，确认无误按 Space 跳下一帧';
  }
  document.getElementById('btnExclude').textContent = r.excluded ? '恢复此帧 (X)' : '剔除帧 (X)';
}

function selectFrame(idx) {
  if (idx < 0 || idx >= records.length) return;
  curIdx = idx;
  const r = records[curIdx];
  corners = (r.corners_xy || []).map(p => [p[0], p[1]]);
  undoStack = [];
  imgLoaded = false;
  img = new Image();
  img.onload = () => {
    imgLoaded = true;
    if (corners.length === 4) zoomToRoi();
    else fitImage();
    draw();
  };
  img.src = `/api/image/${r.id}?t=${Date.now()}`;
  renderList();
  updateHud();
}

async function saveCurrent(extra = {}) {
  const r = records[curIdx];
  if (!r) return;
  const payload = { ...extra };
  if (corners.length === 4) {
    corners = orderQuad(corners);
    payload.corners_xy = corners;
  } else if (corners.length === 0) {
    payload.corners_xy = [];
  }
  const resp = await fetch(`/api/frame/${r.id}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (resp.ok) {
    const updated = await resp.json();
    records[curIdx] = updated.record;
    corners = (records[curIdx].corners_xy || []).map(p => [p[0], p[1]]);
    renderList();
    updateHud();
    draw();
    showToast(`#${String(r.id).padStart(2,'0')} 已保存`);
  }
}

function pushUndo() {
  undoStack.push(corners.map(p => [p[0], p[1]]));
  if (undoStack.length > 30) undoStack.shift();
}

function undoAction() {
  if (!undoStack.length) return;
  corners = undoStack.pop();
  if (corners.length === 4 || corners.length === 0) saveCurrent();
  else { updateHud(); draw(); }
}

function clearCorners() {
  pushUndo();
  corners = [];
  updateHud();
  draw();
}

async function toggleExclude() {
  const r = records[curIdx];
  if (!r) return;
  await saveCurrent({ excluded: !r.excluded });
  if (records[curIdx].excluded && curIdx < records.length - 1) {
    selectFrame(curIdx + 1);
  }
}

async function verifyAndNext() {
  if (corners.length !== 4) {
    showToast('请先标满 4 个角点！');
    return;
  }
  await saveCurrent({ verified: true, excluded: false });
  // Jump to next unverified frame if available, else next frame
  for (let i = curIdx + 1; i < records.length; i++) {
    if (!records[i].verified && !records[i].excluded) { selectFrame(i); return; }
  }
  if (curIdx < records.length - 1) selectFrame(curIdx + 1);
  else showToast('全部帧已完成确认！');
}

function prevFrame() { if (curIdx > 0) selectFrame(curIdx - 1); }
function nextFrame() { if (curIdx < records.length - 1) selectFrame(curIdx + 1); }

function draw() {
  const rect = stageWrap.getBoundingClientRect();
  ctx.clearRect(0, 0, rect.width, rect.height);
  if (!imgLoaded) return;

  ctx.imageSmoothingEnabled = scale < 3.0;
  ctx.drawImage(img, ox, oy, img.naturalWidth * scale, img.naturalHeight * scale);

  // Subtle crosshair when placing new points
  if (mouseInCanvas && corners.length < 4 && !isPanning) {
    ctx.save();
    ctx.strokeStyle = 'rgba(255,255,255,0.45)';
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(mouseScreen[0], 0); ctx.lineTo(mouseScreen[0], rect.height);
    ctx.moveTo(0, mouseScreen[1]); ctx.lineTo(rect.width, mouseScreen[1]);
    ctx.stroke();
    ctx.restore();
  }

  if (corners.length === 4) {
    const spts = corners.map(imgToScreen);
    // Light translucent fill
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(spts[0][0], spts[0][1]);
    for (let i = 1; i < 4; i++) ctx.lineTo(spts[i][0], spts[i][1]);
    ctx.closePath();
    ctx.fillStyle = 'rgba(34, 197, 94, 0.08)';
    ctx.fill();
    ctx.strokeStyle = '#22c55e';
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.restore();

    // Hoop target dot
    const hp = imgToScreen(computeHoop(corners));
    ctx.beginPath();
    ctx.arc(hp[0], hp[1], 5, 0, Math.PI * 2);
    ctx.fillStyle = '#06b6d4';
    ctx.fill();
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 1.5;
    ctx.stroke();
  } else if (corners.length > 1) {
    const spts = corners.map(imgToScreen);
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(spts[0][0], spts[0][1]);
    for (let i = 1; i < spts.length; i++) ctx.lineTo(spts[i][0], spts[i][1]);
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.restore();
  }

  // Draw corner handles (hollow crosshair ring when active so exact pixel stays visible!)
  corners.forEach((p, i) => {
    const sp = imgToScreen(p);
    const active = (i === dragCorner || i === hoverCorner);
    ctx.save();
    if (active) {
      ctx.beginPath();
      ctx.arc(sp[0], sp[1], 11, 0, Math.PI * 2);
      ctx.strokeStyle = COLORS[i];
      ctx.lineWidth = 2.5;
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(sp[0], sp[1], 2.5, 0, Math.PI * 2);
      ctx.fillStyle = '#fff';
      ctx.fill();
    } else {
      ctx.beginPath();
      ctx.arc(sp[0], sp[1], 6, 0, Math.PI * 2);
      ctx.fillStyle = COLORS[i];
      ctx.fill();
      ctx.strokeStyle = '#fff';
      ctx.lineWidth = 1.8;
      ctx.stroke();
    }
    ctx.font = 'bold 12px ui-monospace, monospace';
    ctx.fillStyle = '#000';
    ctx.fillText(NAMES[i] || `P${i+1}`, sp[0] + 10, sp[1] - 7);
    ctx.fillStyle = COLORS[i];
    ctx.fillText(NAMES[i] || `P${i+1}`, sp[0] + 9, sp[1] - 8);
    ctx.restore();
  });

  drawLoupe();
}

function drawLoupe() {
  const show = imgLoaded && mouseInCanvas && !isPanning && (dragCorner >= 0 || corners.length < 4 || altPressed);
  if (!show) { loupe.style.display = 'none'; return; }

  const rect = stageWrap.getBoundingClientRect();
  const ip = dragCorner >= 0 ? corners[dragCorner] : screenToImg(mouseScreen);
  const sp = imgToScreen(ip);
  const L = 176;
  const zoom = 4.5;

  // Position loupe neatly offset from cursor so it never goes offscreen
  let lx = sp[0] + 28;
  let ly = sp[1] - L - 22;
  if (lx + L > rect.width - 10) lx = sp[0] - L - 28;
  if (ly < 10) ly = sp[1] + 28;
  loupe.style.left = `${Math.max(8, lx)}px`;
  loupe.style.top = `${Math.max(8, ly)}px`;
  loupe.style.display = 'block';

  lctx.clearRect(0, 0, L, L);
  lctx.save();
  lctx.beginPath();
  lctx.arc(L/2, L/2, L/2, 0, Math.PI * 2);
  lctx.clip();
  lctx.fillStyle = '#111';
  lctx.fillRect(0, 0, L, L);

  const srcW = L / zoom;
  lctx.imageSmoothingEnabled = false;
  lctx.drawImage(img, ip[0] - srcW/2, ip[1] - srcW/2, srcW, srcW, 0, 0, L, L);

  // Draw nearby polygon edges inside loupe
  if (corners.length === 4) {
    lctx.beginPath();
    corners.forEach((p, idx) => {
      const gx = L/2 + (p[0] - ip[0]) * zoom;
      const gy = L/2 + (p[1] - ip[1]) * zoom;
      if (idx === 0) lctx.moveTo(gx, gy);
      else lctx.lineTo(gx, gy);
    });
    lctx.closePath();
    lctx.strokeStyle = 'rgba(34,197,94,0.85)';
    lctx.lineWidth = 1.5;
    lctx.stroke();
  }

  // Precision crosshair
  lctx.strokeStyle = 'rgba(255,255,255,0.85)';
  lctx.lineWidth = 1;
  lctx.beginPath();
  lctx.moveTo(L/2, 0); lctx.lineTo(L/2, L/2 - 5);
  lctx.moveTo(L/2, L/2 + 5); lctx.lineTo(L/2, L);
  lctx.moveTo(0, L/2); lctx.lineTo(L/2 - 5, L/2);
  lctx.moveTo(L/2 + 5, L/2); lctx.lineTo(L, L/2);
  lctx.stroke();

  const col = dragCorner >= 0 ? COLORS[dragCorner] : '#38bdf8';
  lctx.fillStyle = col;
  lctx.fillRect(L/2 - 1.5, L/2 - 1.5, 3, 3);
  lctx.restore();
}

function findCornerAt(sx, sy) {
  let best = -1, bestD = 18;
  corners.forEach((p, i) => {
    const sp = imgToScreen(p);
    const d = Math.hypot(sp[0] - sx, sp[1] - sy);
    if (d < bestD) { bestD = d; best = i; }
  });
  return best;
}

canvas.addEventListener('contextmenu', e => e.preventDefault());

canvas.addEventListener('mousedown', e => {
  const rect = canvas.getBoundingClientRect();
  const sx = e.clientX - rect.left, sy = e.clientY - rect.top;
  mouseScreen = [sx, sy];

  if (e.button === 2 || e.button === 1) {
    isPanning = true;
    panStart = [sx, sy];
    panOrigin = [ox, oy];
    canvas.style.cursor = 'grabbing';
    return;
  }
  if (e.button !== 0 || !imgLoaded) return;

  const hit = findCornerAt(sx, sy);
  if (hit >= 0) {
    pushUndo();
    dragCorner = hit;
    draw();
    return;
  }

  if (corners.length < 4) {
    pushUndo();
    const ip = screenToImg([sx, sy]);
    ip[0] = Math.max(0, Math.min(img.naturalWidth - 1, ip[0]));
    ip[1] = Math.max(0, Math.min(img.naturalHeight - 1, ip[1]));
    corners.push(ip);
    if (corners.length === 4) {
      saveCurrent();
    } else {
      updateHud();
      draw();
    }
  }
});

window.addEventListener('mousemove', e => {
  const rect = canvas.getBoundingClientRect();
  const sx = e.clientX - rect.left, sy = e.clientY - rect.top;
  mouseScreen = [sx, sy];
  mouseInCanvas = (sx >= 0 && sy >= 0 && sx <= rect.width && sy <= rect.height);

  if (isPanning) {
    ox = panOrigin[0] + (sx - panStart[0]);
    oy = panOrigin[1] + (sy - panStart[1]);
    draw();
    return;
  }
  if (dragCorner >= 0 && imgLoaded) {
    const ip = screenToImg([sx, sy]);
    corners[dragCorner] = [
      Math.max(0, Math.min(img.naturalWidth - 1, ip[0])),
      Math.max(0, Math.min(img.naturalHeight - 1, ip[1])),
    ];
    draw();
    return;
  }
  if (mouseInCanvas) {
    const h = findCornerAt(sx, sy);
    if (h !== hoverCorner) {
      hoverCorner = h;
      canvas.style.cursor = h >= 0 ? 'move' : 'crosshair';
    }
    draw();
  }
});

window.addEventListener('mouseup', () => {
  if (isPanning) {
    isPanning = false;
    canvas.style.cursor = hoverCorner >= 0 ? 'move' : 'crosshair';
    draw();
  }
  if (dragCorner >= 0) {
    dragCorner = -1;
    saveCurrent();
  }
});

canvas.addEventListener('wheel', e => {
  e.preventDefault();
  if (!imgLoaded) return;
  const rect = canvas.getBoundingClientRect();
  const sx = e.clientX - rect.left, sy = e.clientY - rect.top;
  const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
  const newScale = Math.max(0.25, Math.min(12.0, scale * factor));
  const ip = screenToImg([sx, sy]);
  scale = newScale;
  ox = sx - ip[0] * scale;
  oy = sy - ip[1] * scale;
  draw();
}, { passive: false });

window.addEventListener('keydown', e => {
  if (e.key === 'Alt') { altPressed = true; draw(); return; }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); undoAction(); return; }
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
  const k = e.key.toLowerCase();
  if (k === 'a' || e.key === 'ArrowLeft') { e.preventDefault(); prevFrame(); }
  else if (k === 'd' || e.key === 'ArrowRight') { e.preventDefault(); nextFrame(); }
  else if (k === ' ' || e.key === 'Enter') { e.preventDefault(); verifyAndNext(); }
  else if (k === 'r') { e.preventDefault(); clearCorners(); }
  else if (k === 'z') { e.preventDefault(); undoAction(); }
  else if (k === 'f') { e.preventDefault(); toggleZoomMode(); }
  else if (k === 'x') { e.preventDefault(); toggleExclude(); }
});
window.addEventListener('keyup', e => {
  if (e.key === 'Alt') { altPressed = false; draw(); }
});
window.addEventListener('resize', resizeCanvas);

async function init() {
  const resp = await fetch('/api/frames');
  const data = await resp.json();
  records = data.records || [];
  document.getElementById('dirBadge').textContent = data.dir_name || 'SLAI_labeled';
  resizeCanvas();
  if (records.length > 0) selectFrame(0);
}
init();
</script>
</body>
</html>
"""


def create_app(store: AnnotationStore) -> FastAPI:
    app = FastAPI(title="RimSight Corner Annotator")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(INDEX_HTML)

    @app.get("/api/frames")
    def list_frames() -> JSONResponse:
        return JSONResponse(
            {
                "dir_name": store.data_dir.name,
                "dir_path": str(store.data_dir),
                "summary": store.summary(),
                "records": store.records,
            }
        )

    @app.get("/api/image/{rec_id}")
    def get_image(rec_id: int) -> FileResponse:
        try:
            rec = store.get_record(rec_id)
            img_path = store._image_path(rec)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return FileResponse(img_path)

    @app.patch("/api/frame/{rec_id}")
    def patch_frame(rec_id: int, patch: FramePatch) -> JSONResponse:
        try:
            rec = store.update(rec_id, patch)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Frame {rec_id} not found") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse({"record": rec, "summary": store.summary()})

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive 4-corner backboard annotation web tool.")
    parser.add_argument(
        "--dir",
        type=Path,
        default=Path("datasets/backboard/SLAI_labeled"),
        help="Dataset directory containing images/ and annotations.json",
    )
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8090, help="HTTP port (default: 8090)")
    args = parser.parse_args()

    store = AnnotationStore(args.dir)
    app = create_app(store)
    lan_ip = _detect_lan_ip()
    print(f"[rimsight-annotate-hoop] data dir : {store.data_dir} ({len(store.records)} frames)")
    print(f"[rimsight-annotate-hoop] local    : http://127.0.0.1:{args.port}")
    print(f"[rimsight-annotate-hoop] lan      : http://{lan_ip}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
