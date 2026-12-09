(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const canvas = $("viewport");
  const ctx = canvas.getContext("2d");
  const stage = $("stage");
  const stageEmpty = $("stage-empty");

  const layers = { masks: true, hoop3d: true, axes: true };
  let activeView = "rgb";
  let ws = null;
  let latestBitmap = null;
  let latestMeta = null;
  let isRecording = false;
  let toastTimer = null;

  function showToast(msg, isError = false) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.toggle("error", isError);
    el.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), 2600);
  }

  async function api(path, options = {}) {
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    const data = await res.json();
    if (!res.ok || data.ok === false) {
      throw new Error(data.error || `HTTP ${res.status}`);
    }
    return data;
  }

  // ---------- High-DPI Vector Canvas Rendering ----------
  function resizeCanvas() {
    const rect = stage.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(rect.width * dpr));
    const h = Math.max(1, Math.round(rect.height * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
  }

  function drawBadge(x, y, text, accentColor, maxW, maxH) {
    ctx.save();
    ctx.font = '500 12px ui-monospace, SFMono-Regular, Menlo, monospace';
    const padX = 8;
    const h = 22;
    const w = Math.ceil(ctx.measureText(text).width) + padX * 2;
    const bx = Math.max(8, Math.min(maxW - w - 8, x));
    const by = Math.max(8, Math.min(maxH - h - 8, y));

    ctx.fillStyle = "rgba(9, 12, 17, 0.78)";
    ctx.strokeStyle = accentColor;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(bx, by, w, h, 6);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "#f1f5f9";
    ctx.textBaseline = "middle";
    ctx.fillText(text, bx + padX, by + h / 2 + 0.5);
    ctx.restore();
  }

  function renderFrame() {
    resizeCanvas();
    const cw = canvas.width;
    const ch = canvas.height;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    ctx.save();
    ctx.scale(dpr, dpr);
    const vw = cw / dpr;
    const vh = ch / dpr;

    ctx.fillStyle = "#05070b";
    ctx.fillRect(0, 0, vw, vh);

    if (!latestBitmap || !latestMeta) {
      ctx.restore();
      return;
    }

    const imgW = latestBitmap.width;
    const imgH = latestBitmap.height;
    const scale = Math.min(vw / imgW, vh / imgH);
    const drawW = imgW * scale;
    const drawH = imgH * scale;
    const ox = (vw - drawW) * 0.5;
    const oy = (vh - drawH) * 0.5;

    ctx.drawImage(latestBitmap, ox, oy, drawW, drawH);

    // Coordinate mapper from original RGB pixel coordinates to canvas CSS pixels
    const srcW = (latestMeta.image_size && latestMeta.image_size[0]) || imgW;
    const srcH = (latestMeta.image_size && latestMeta.image_size[1]) || imgH;
    // In split view, RGB sits on the left half of imgW
    const rgbDrawW = latestMeta.view === "split" ? drawW * 0.5 : drawW;
    const sx = rgbDrawW / srcW;
    const sy = drawH / srcH;
    const mapX = (px) => ox + px * sx;
    const mapY = (py) => oy + py * sy;

    // 1. Backboard translucent light-blue mask
    if (layers.masks && Array.isArray(latestMeta.hoops_2d)) {
      for (const h of latestMeta.hoops_2d) {
        if (!h.corners_xy || h.corners_xy.length < 4) continue;
        ctx.save();
        ctx.beginPath();
        h.corners_xy.forEach(([px, py], i) => {
          const x = mapX(px), y = mapY(py);
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.closePath();
        ctx.fillStyle = "rgba(56, 189, 248, 0.22)";
        ctx.fill();
        ctx.strokeStyle = "rgba(56, 189, 248, 0.92)";
        ctx.lineWidth = 2;
        ctx.stroke();

        // Crisp subtle corner dots
        ctx.fillStyle = "#e0f2fe";
        for (const [px, py] of h.corners_xy) {
          ctx.beginPath();
          ctx.arc(mapX(px), mapY(py), 3.2, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.restore();
      }
    }

    // 2. 3D Perspective Hoop Graphic (Rim Ring + Net Cone + Bracket + Axes + 3D Coords)
    if (layers.hoop3d && Array.isArray(latestMeta.rigid_bodies_vis)) {
      for (const rb of latestMeta.rigid_bodies_vis) {
        ctx.save();

        // Mounting bracket bars
        if (rb.bracket_2d) {
          ctx.strokeStyle = "rgba(255, 110, 64, 0.9)";
          ctx.lineWidth = 3;
          for (const [p0, p1] of rb.bracket_2d) {
            ctx.beginPath();
            ctx.moveTo(mapX(p0[0]), mapY(p0[1]));
            ctx.lineTo(mapX(p1[0]), mapY(p1[1]));
            ctx.stroke();
          }
        }

        // Translucent 3D net cone
        if (rb.rim_ring_2d && rb.net_ring_2d) {
          const n = rb.rim_ring_2d.length;
          const step = Math.max(1, Math.floor(n / 10));
          ctx.strokeStyle = "rgba(226, 232, 240, 0.45)";
          ctx.lineWidth = 1.1;
          for (let i = 0; i < n; i += step) {
            const top = rb.rim_ring_2d[i];
            const bot = rb.net_ring_2d[i];
            ctx.beginPath();
            ctx.moveTo(mapX(top[0]), mapY(top[1]));
            ctx.lineTo(mapX(bot[0]), mapY(bot[1]));
            ctx.stroke();
          }
          ctx.beginPath();
          rb.net_ring_2d.forEach(([px, py], i) => {
            const x = mapX(px), y = mapY(py);
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          });
          ctx.closePath();
          ctx.strokeStyle = "rgba(226, 232, 240, 0.35)";
          ctx.stroke();
        }

        // 3D Rim Ring (glow + crisp orange-red ring)
        if (rb.rim_ring_2d && rb.rim_ring_2d.length > 2) {
          ctx.beginPath();
          rb.rim_ring_2d.forEach(([px, py], i) => {
            const x = mapX(px), y = mapY(py);
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          });
          ctx.closePath();
          ctx.fillStyle = "rgba(255, 90, 38, 0.12)";
          ctx.fill();
          ctx.shadowColor = "rgba(255, 90, 38, 0.55)";
          ctx.shadowBlur = 8;
          ctx.strokeStyle = "#ff5a26";
          ctx.lineWidth = 2.8;
          ctx.stroke();
          ctx.shadowBlur = 0;
        }

        // Local 3D axes (+X normal red, +Y horiz green, +Z up blue)
        if (layers.axes && rb.axes_2d && rb.axes_2d.length === 4) {
          const [o, ax, ay, az] = rb.axes_2d;
          const ox0 = mapX(o[0]), oy0 = mapY(o[1]);
          const drawAxis = (pt, col) => {
            ctx.beginPath();
            ctx.moveTo(ox0, oy0);
            ctx.lineTo(mapX(pt[0]), mapY(pt[1]));
            ctx.strokeStyle = col;
            ctx.lineWidth = 2;
            ctx.stroke();
          };
          drawAxis(ax, "#f43f5e");
          drawAxis(ay, "#22c55e");
          drawAxis(az, "#38bdf8");
        }

        // Rim center diamond & 3D coordinate badge
        if (rb.rim_center_2d) {
          const rx = mapX(rb.rim_center_2d[0]);
          const ry = mapY(rb.rim_center_2d[1]);
          ctx.fillStyle = "#22d3ee";
          ctx.beginPath();
          ctx.moveTo(rx, ry - 5);
          ctx.lineTo(rx + 5, ry);
          ctx.lineTo(rx, ry + 5);
          ctx.lineTo(rx - 5, ry);
          ctx.closePath();
          ctx.fill();

          const [x, y, z] = rb.position;
          drawBadge(
            rx + 10,
            ry - 26,
            `RIM  X ${x >= 0 ? "+" : ""}${x.toFixed(2)}  Y ${y >= 0 ? "+" : ""}${y.toFixed(2)}  Z ${z >= 0 ? "+" : ""}${z.toFixed(2)} m`,
            "rgba(56, 189, 248, 0.6)",
            vw,
            vh
          );
        }
        ctx.restore();
      }
    }

    // 3. Basketball translucent orange full-circle mask (completed when occluded) + 3D Coords
    if (layers.masks && Array.isArray(latestMeta.balls_2d)) {
      const markerById = new Map();
      for (const mk of latestMeta.markers_vis || []) {
        markerById.set(mk.id, mk);
      }

      for (const b of latestMeta.balls_2d) {
        const cx = mapX(b.center_xy[0]);
        const cy = mapY(b.center_xy[1]);
        const r = b.radius_px * (sx + sy) * 0.5;

        ctx.save();
        // Translucent orange filled circle
        ctx.beginPath();
        ctx.arc(cx, cy, Math.max(4, r), 0, Math.PI * 2);
        ctx.fillStyle = "rgba(249, 115, 22, 0.30)";
        ctx.fill();

        // Solid outline normally; dashed when occlusion-completed or Kalman-predicted
        if (b.occluded || b.predicted) {
          ctx.setLineDash([6, 4]);
        }
        ctx.strokeStyle = "#fb923c";
        ctx.lineWidth = 2.2;
        ctx.stroke();
        ctx.setLineDash([]);

        // Crisp center crosshair
        ctx.strokeStyle = "rgba(255, 255, 255, 0.92)";
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(cx - 6, cy);
        ctx.lineTo(cx + 6, cy);
        ctx.moveTo(cx, cy - 6);
        ctx.lineTo(cx, cy + 6);
        ctx.stroke();

        const mk = markerById.get(b.id) || (latestMeta.markers_vis && latestMeta.markers_vis[0]);
        if (mk && mk.position) {
          const [x, y, z] = mk.position;
          const tag = b.predicted ? "BALL·KF" : b.occluded ? "BALL·OCC" : "BALL";
          drawBadge(
            cx + r + 8,
            cy - 11,
            `${tag}  X ${x >= 0 ? "+" : ""}${x.toFixed(2)}  Y ${y >= 0 ? "+" : ""}${y.toFixed(2)}  Z ${z >= 0 ? "+" : ""}${z.toFixed(2)} m`,
            "rgba(251, 146, 60, 0.65)",
            vw,
            vh
          );
        } else {
          drawBadge(cx + r + 8, cy - 11, `BALL ${(b.conf * 100).toFixed(0)}%`, "rgba(251, 146, 60, 0.65)", vw, vh);
        }
        ctx.restore();
      }
    }

    ctx.restore();
  }

  // ---------- Telemetry DOM Update ----------
  function fmtCoord(v) {
    return `${v >= 0 ? "+" : ""}${v.toFixed(3)}`;
  }

  function updateTelemetry(meta) {
    $("fps-pill").textContent = `${(meta.fps || 0).toFixed(1)} FPS`;
    $("solver-pill").textContent = (meta.solver_mode || "--").toUpperCase();
    $("cam-pill").textContent = meta.camera || "Camera";

    const hasDepth = Boolean(meta.has_depth);
    $("btn-view-depth").disabled = !hasDepth;
    $("btn-view-split").disabled = !hasDepth;
    if (!hasDepth && activeView !== "rgb") {
      activeView = "rgb";
      document.querySelectorAll("#view-switch .seg-btn").forEach((b) => {
        b.classList.toggle("active", b.dataset.view === "rgb");
      });
    }

    // Basket
    const b = meta.basket;
    const bStatus = $("basket-status");
    if (b && b.valid) {
      bStatus.textContent = "valid";
      bStatus.classList.add("valid");
      $("bx").textContent = fmtCoord(b.position[0]);
      $("by").textContent = fmtCoord(b.position[1]);
      $("bz").textContent = fmtCoord(b.position[2]);
      const q = b.orientation;
      $("bq").textContent = `${q[0].toFixed(3)}, ${q[1].toFixed(3)}, ${q[2].toFixed(3)}, ${q[3].toFixed(3)}`;
    } else {
      bStatus.textContent = meta.basket_status || "missing";
      bStatus.classList.remove("valid");
      $("bx").textContent = "--";
      $("by").textContent = "--";
      $("bz").textContent = "--";
      $("bq").textContent = "--";
    }

    // Ball
    const bl = meta.ball;
    const blStatus = $("ball-status");
    const mk0 = (meta.markers_vis && meta.markers_vis[0]) || null;
    if (bl && bl.valid) {
      blStatus.textContent = "valid";
      blStatus.classList.add("valid");
      $("mx").textContent = fmtCoord(bl.position[0]);
      $("my").textContent = fmtCoord(bl.position[1]);
      $("mz").textContent = fmtCoord(bl.position[2]);
      const rTxt = mk0 && mk0.radius_m ? `${mk0.radius_m.toFixed(3)} m` : "--";
      const occTxt = mk0 && mk0.occluded ? " · occluded" : "";
      $("mr").textContent = `${rTxt}${occTxt}`;
    } else {
      blStatus.textContent = meta.ball_status || "missing";
      blStatus.classList.remove("valid");
      $("mx").textContent = "--";
      $("my").textContent = "--";
      $("mz").textContent = "--";
      $("mr").textContent = "--";
    }

    // Recording status
    const rec = meta.recording || {};
    isRecording = Boolean(rec.active);
    const btnRec = $("btn-record");
    btnRec.classList.toggle("recording", isRecording);
    $("btn-record-label").textContent = isRecording ? "Stop" : "Start";
    $("rec-meta").textContent = isRecording
      ? `${rec.frames || 0} frames · ${(rec.elapsed_s || 0).toFixed(1)}s`
      : "Idle";
  }

  // ---------- Synchronized Binary WebSocket Stream ----------
  function connectWS() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const url = `${proto}//${location.host}/ws/live?view=${encodeURIComponent(activeView)}&fps=30`;
    ws = new WebSocket(url);
    ws.binaryType = "arraybuffer";

    ws.onopen = () => {
      $("conn-dot").classList.add("online");
    };

    ws.onmessage = async (ev) => {
      if (!(ev.data instanceof ArrayBuffer) || ev.data.byteLength < 8) return;
      const view = new DataView(ev.data);
      const metaLen = view.getUint32(0, false);
      if (4 + metaLen >= ev.data.byteLength) return;

      const metaBytes = new Uint8Array(ev.data, 4, metaLen);
      const jpgBytes = new Uint8Array(ev.data, 4 + metaLen);
      try {
        const meta = JSON.parse(new TextDecoder().decode(metaBytes));
        const blob = new Blob([jpgBytes], { type: "image/jpeg" });
        const bmp = await createImageBitmap(blob);
        if (latestBitmap) latestBitmap.close();
        latestBitmap = bmp;
        latestMeta = meta;
        stageEmpty.classList.add("hidden");
        updateTelemetry(meta);
        renderFrame();
      } catch (err) {
        console.error("Frame decode error:", err);
      }
    };

    ws.onclose = () => {
      $("conn-dot").classList.remove("online");
      setTimeout(connectWS, 1200);
    };

    ws.onerror = () => {
      try { ws.close(); } catch (_) {}
    };
  }

  // ---------- Config & Camera Loading ----------
  async function loadCameras() {
    try {
      const data = await api("/api/cameras");
      const sel = $("cfg-camera-select");
      sel.innerHTML = "";
      const optAuto = document.createElement("option");
      optAuto.value = "auto";
      optAuto.textContent = "Auto (Smart Physical Camera)";
      sel.appendChild(optAuto);

      for (const cam of data.cameras || []) {
        const opt = document.createElement("option");
        opt.value = String(cam.index);
        opt.textContent = cam.label;
        sel.appendChild(opt);
      }
      const zedOpt = $("cfg-backend")?.querySelector('option[value="zed"]');
      if (zedOpt) {
        zedOpt.textContent = data.zed_available ? "ZED 2i (RGB-D)" : "ZED 2i (pyzed not installed)";
      }
      const curSrc = $("cfg-source-text")?.value?.trim();
      if (curSrc && [...sel.options].some((o) => o.value === curSrc)) {
        sel.value = curSrc;
      }
    } catch (err) {
      showToast(`Camera scan failed: ${err.message}`, true);
    }
  }

  async function loadConfigAndStatus() {
    try {
      const [cfgRes, stRes] = await Promise.all([api("/api/config"), api("/api/status")]);
      const c = cfgRes.config;

      $("cfg-backend").value = c.camera.backend;
      $("cfg-source-text").value = c.camera.source;
      const camSel = $("cfg-camera-select");
      if (camSel && [...camSel.options].some((o) => o.value === String(c.camera.source))) {
        camSel.value = String(c.camera.source);
      }
      $("cfg-det-mode").value = c.detection.mode;
      $("cfg-solver-mode").value = c.solver.mode;

      $("sw-depth").checked = c.solver.depth_enabled;
      $("sw-pnp").checked = c.solver.pnp_enabled;
      $("sw-size-prior").checked = c.solver.use_physical_size_prior;
      $("sw-occlusion").checked = c.solver.occlusion_completion;
      $("sw-hoop-smooth").checked = c.tracking.hoop_smooth_enabled;
      $("sw-ball-kf").checked = c.tracking.ball_kalman_enabled;
      $("sw-mirror").checked = c.camera.mirror;

      $("phy-bw").value = c.physical.backboard_width_m;
      $("phy-bh").value = c.physical.backboard_height_m;
      $("phy-rh").value = c.physical.rim_height_from_bottom_m ?? (c.physical.hoop_offset_ratio * c.physical.backboard_height_m).toFixed(3);
      $("phy-ro").value = c.physical.rim_center_offset_m;
      $("phy-rr").value = c.physical.rim_radius_m;
      $("phy-br").value = c.physical.ball_radius_m;

      $("sl-hoop-conf").value = c.detection.hoop_conf;
      $("val-hoop-conf").textContent = Number(c.detection.hoop_conf).toFixed(2);
      $("sl-ball-conf").value = c.detection.ball_conf;
      $("val-ball-conf").textContent = Number(c.detection.ball_conf).toFixed(2);

      $("rec-video").checked = c.recording.record_video;
      $("rec-annotated").checked = c.recording.record_annotated;
      $("rec-rgbd").checked = c.recording.record_rgbd;

      renderEndpoints(stRes);
    } catch (err) {
      showToast(`Load config failed: ${err.message}`, true);
    }
  }

  function renderEndpoints(st) {
    const box = $("endpoints-list");
    box.innerHTML = "";
    const host = location.hostname;
    const rows = [];
    for (const ep of st.endpoints || []) {
      rows.push({
        label: ep.startsWith("zmq") ? "ZMQ PUB (3D Stream)" : "UDP (3D Stream)",
        val: ep.replace("://*:", `://${host}:`),
      });
    }
    if (st.control_endpoint) {
      rows.push({
        label: "ZMQ REP (Control RPC)",
        val: st.control_endpoint.replace("://*:", `://${host}:`),
      });
    }
    rows.push({ label: "Web UI", val: `${location.origin}` });

    for (const r of rows) {
      const div = document.createElement("div");
      div.className = "ep-item";
      div.innerHTML = `<div><div class="ep-label">${r.label}</div><div class="ep-val">${r.val}</div></div><span class="subtle-text">Copy</span>`;
      div.addEventListener("click", () => {
        navigator.clipboard?.writeText(r.val);
        showToast(`Copied: ${r.val}`);
      });
      box.appendChild(div);
    }
  }

  async function loadRecordings() {
    try {
      const data = await api("/api/recordings");
      const box = $("recordings-list");
      const list = data.recordings || [];
      if (!list.length) {
        box.innerHTML = '<div class="empty-note">No recordings yet</div>';
        return;
      }
      box.innerHTML = "";
      for (const r of list) {
        const div = document.createElement("div");
        div.className = "rec-item";
        const tags = [r.has_video ? "MP4" : null, r.has_rgbd ? "RGB-D" : null, "JSONL"].filter(Boolean).join(" · ");
        div.innerHTML = `
          <div class="rec-item-main">
            <div class="rec-item-name" title="${r.path}">${r.session}</div>
            <div class="rec-item-meta">${r.frames} frames · ${Number(r.duration_s || 0).toFixed(1)}s · ${tags}</div>
          </div>
        `;
        box.appendChild(div);
      }
    } catch (_) {}
  }

  async function patchConfig(patch, toastMsg = null) {
    try {
      await api("/api/config", { method: "PATCH", body: JSON.stringify(patch) });
      if (toastMsg) showToast(toastMsg);
    } catch (err) {
      showToast(`Config error: ${err.message}`, true);
    }
  }

  async function saveYaml() {
    try {
      const res = await api("/api/config/save", { method: "POST", body: "{}" });
      showToast(`Saved -> ${res.path}`);
    } catch (err) {
      showToast(`Save failed: ${err.message}`, true);
    }
  }

  // ---------- Event Bindings ----------
  // View switch
  document.querySelectorAll("#view-switch .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (btn.disabled) return;
      document.querySelectorAll("#view-switch .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      activeView = btn.dataset.view;
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ view: activeView }));
      }
    });
  });

  // Layer toggles
  document.querySelectorAll(".chip[data-layer]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.dataset.layer;
      layers[key] = !layers[key];
      btn.classList.toggle("active", layers[key]);
      renderFrame();
    });
  });

  // Fullscreen
  $("btn-fullscreen").addEventListener("click", () => {
    if (!document.fullscreenElement) stage.requestFullscreen?.();
    else document.exitFullscreen?.();
  });

  // Tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(`tab-${btn.dataset.tab}`).classList.add("active");
      if (btn.dataset.tab === "network") loadRecordings();
    });
  });

  // Camera select syncs custom source text
  $("cfg-camera-select").addEventListener("change", (e) => {
    $("cfg-source-text").value = e.target.value;
  });

  $("btn-refresh-cams").addEventListener("click", async () => {
    await loadCameras();
    showToast("Camera list refreshed");
  });

  $("btn-apply-cam").addEventListener("click", async () => {
    const backend = $("cfg-backend").value;
    const source = $("cfg-source-text").value.trim() || "auto";
    showToast(`Switching camera -> ${backend}:${source}...`);
    try {
      const res = await api("/api/camera/switch", {
        method: "POST",
        body: JSON.stringify({ backend, source }),
      });
      showToast(`Active camera: ${res.camera}`);
    } catch (err) {
      showToast(`Switch failed: ${err.message}`, true);
    }
  });

  // Mode & toggles
  $("cfg-det-mode").addEventListener("change", (e) => patchConfig({ detection: { mode: e.target.value } }));
  $("cfg-solver-mode").addEventListener("change", (e) => patchConfig({ solver: { mode: e.target.value } }));
  $("sw-depth").addEventListener("change", (e) => patchConfig({ solver: { depth_enabled: e.target.checked } }));
  $("sw-pnp").addEventListener("change", (e) => patchConfig({ solver: { pnp_enabled: e.target.checked } }));
  $("sw-size-prior").addEventListener("change", (e) => patchConfig({ solver: { use_physical_size_prior: e.target.checked } }));
  $("sw-occlusion").addEventListener("change", (e) => patchConfig({ solver: { occlusion_completion: e.target.checked } }));
  $("sw-hoop-smooth").addEventListener("change", (e) =>
    patchConfig({ tracking: { hoop_smooth_enabled: e.target.checked, hoop_3d_smooth_enabled: e.target.checked } })
  );
  $("sw-ball-kf").addEventListener("change", (e) =>
    patchConfig({ tracking: { ball_kalman_enabled: e.target.checked, ball_3d_kalman_enabled: e.target.checked } })
  );
  $("sw-mirror").addEventListener("change", (e) => patchConfig({ camera: { mirror: e.target.checked } }));

  // Physical apply
  function applyPhysical() {
    const patch = {
      physical: {
        backboard_width_m: parseFloat($("phy-bw").value),
        backboard_height_m: parseFloat($("phy-bh").value),
        rim_height_from_bottom_m: parseFloat($("phy-rh").value),
        rim_center_offset_m: parseFloat($("phy-ro").value),
        rim_radius_m: parseFloat($("phy-rr").value),
        ball_radius_m: parseFloat($("phy-br").value),
      },
    };
    return patchConfig(patch, "Physical dimensions applied");
  }

  $("btn-apply-physical").addEventListener("click", applyPhysical);
  ["phy-bw", "phy-bh", "phy-rh", "phy-ro", "phy-rr", "phy-br"].forEach((id) => {
    $(id).addEventListener("change", applyPhysical);
  });

  // Sliders
  $("sl-hoop-conf").addEventListener("input", (e) => {
    const v = parseFloat(e.target.value);
    $("val-hoop-conf").textContent = v.toFixed(2);
    patchConfig({ detection: { hoop_conf: v } });
  });
  $("sl-ball-conf").addEventListener("input", (e) => {
    const v = parseFloat(e.target.value);
    $("val-ball-conf").textContent = v.toFixed(2);
    patchConfig({ detection: { ball_conf: v } });
  });

  // Reset & Save
  $("btn-reset-trackers").addEventListener("click", async () => {
    try {
      await api("/api/trackers/reset", { method: "POST" });
      showToast("Trackers reset");
    } catch (err) {
      showToast(err.message, true);
    }
  });
  $("btn-save-yaml-1").addEventListener("click", saveYaml);
  $("btn-save-yaml-2").addEventListener("click", saveYaml);

  // Recording start/stop
  $("btn-record").addEventListener("click", async () => {
    try {
      if (!isRecording) {
        const res = await api("/api/record/start", {
          method: "POST",
          body: JSON.stringify({
            tag: $("rec-tag").value.trim() || null,
            record_video: $("rec-video").checked,
            record_annotated: $("rec-annotated").checked,
            record_rgbd: $("rec-rgbd").checked,
          }),
        });
        showToast(`Recording started: ${res.session}`);
      } else {
        const res = await api("/api/record/stop", { method: "POST" });
        showToast(`Saved ${res.frames_written} frames (${res.session})`);
        loadRecordings();
      }
    } catch (err) {
      showToast(`Recording error: ${err.message}`, true);
    }
  });

  $("btn-refresh-recs").addEventListener("click", loadRecordings);
  window.addEventListener("resize", renderFrame);

  // Boot
  loadCameras();
  loadConfigAndStatus();
  loadRecordings();
  connectWS();
})();
