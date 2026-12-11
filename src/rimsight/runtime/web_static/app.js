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
  let camSchema = null;
  let camPendingInit = {};
  let camPatchTimer = null;
  let camPatchQueue = {};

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
  function sizeCanvasToFit(imgW, imgH) {
    const rect = stage.getBoundingClientRect();
    const maxW = Math.max(1, rect.width);
    const maxH = Math.max(1, rect.height);
    const scale = Math.min(maxW / imgW, maxH / imgH);
    const cssW = Math.max(1, Math.round(imgW * scale));
    const cssH = Math.max(1, Math.round(imgH * scale));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const pxW = Math.max(1, Math.round(cssW * dpr));
    const pxH = Math.max(1, Math.round(cssH * dpr));

    if (canvas.style.width !== `${cssW}px`) canvas.style.width = `${cssW}px`;
    if (canvas.style.height !== `${cssH}px`) canvas.style.height = `${cssH}px`;
    if (canvas.width !== pxW || canvas.height !== pxH) {
      canvas.width = pxW;
      canvas.height = pxH;
    }
    return { vw: cssW, vh: cssH, dpr };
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
    if (!latestBitmap || !latestMeta) return;

    const imgW = latestBitmap.width;
    const imgH = latestBitmap.height;
    const { vw, vh, dpr } = sizeCanvasToFit(imgW, imgH);

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.drawImage(latestBitmap, 0, 0, vw, vh);

    // Coordinate mapper from original RGB pixel coordinates to canvas CSS pixels
    const srcW = (latestMeta.image_size && latestMeta.image_size[0]) || imgW;
    const srcH = (latestMeta.image_size && latestMeta.image_size[1]) || imgH;
    // In split view, RGB sits on the left half of imgW
    const rgbDrawW = latestMeta.view === "split" ? vw * 0.5 : vw;
    const sx = rgbDrawW / srcW;
    const sy = vh / srcH;
    const mapX = (px) => px * sx;
    const mapY = (py) => py * sy;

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

  function updateLatencyUI(lat) {
    const totalEl = $("lat-total");
    const tagEl = $("lat-tag");
    const partsEl = $("lat-parts");
    if (!lat || typeof lat.total_ms !== "number") {
      totalEl.textContent = "--.- ms";
      partsEl.textContent = "--";
      return;
    }

    const total = Number(lat.total_ms) || 0;
    const isE2E = lat.source === "hw_image_ts";
    totalEl.textContent = `${total.toFixed(1)} ms`;
    totalEl.classList.toggle("warn", total >= 40 && total < 70);
    totalEl.classList.toggle("high", total >= 70);

    tagEl.textContent = isE2E ? "E2E" : "SW";
    tagEl.classList.toggle("e2e", isE2E);

    const cam = lat.cam_ms;
    const q = Number(lat.queue_ms) || 0;
    const pre = Number(lat.pre_ms) || 0;
    const hoop = Number(lat.hoop_ms) || 0;
    const ball = Number(lat.ball_ms) || 0;
    const s3d = Number(lat.solve_3d_ms) || 0;
    const pub = Number(lat.pub_ms) || 0;

    const inlineParts = [];
    if (isE2E && typeof cam === "number") inlineParts.push(`cam ${cam.toFixed(1)}`);
    inlineParts.push(`q ${q.toFixed(1)}`);
    if (pre >= 0.1) inlineParts.push(`pre ${pre.toFixed(1)}`);
    inlineParts.push(`hoop ${hoop.toFixed(1)}`);
    inlineParts.push(`ball ${ball.toFixed(1)}`);
    inlineParts.push(`3d ${s3d.toFixed(1)}`);
    inlineParts.push(`pub ${pub.toFixed(1)}`);
    partsEl.textContent = inlineParts.join(" · ");

    const popMode = $("lat-pop-mode");
    const barEl = $("lat-bar");
    const rowsEl = $("lat-rows");
    const noteEl = $("lat-pop-note");
    if (!popMode || !barEl || !rowsEl || !noteEl) return;

    popMode.textContent = isE2E ? "Hardware IMAGE TS → ZMQ" : "Software (Post-Read → ZMQ)";
    const stages = [];
    if (isE2E && typeof cam === "number") {
      stages.push({ label: "Cam / USB / ZED SDK", val: cam, color: "#6366f1" });
    }
    stages.push(
      { label: "Queue (Capture → Infer)", val: q, color: "#94a3b8" },
      { label: "Preprocess (Letterbox)", val: pre, color: "#14b8a6" },
      { label: "Hoop Detect + Track", val: hoop, color: "#0ea5e9" },
      { label: "Ball Detect + Track", val: ball, color: "#f97316" },
      { label: "3D Stereo/PnP + Filter", val: s3d, color: "#10b981" },
      { label: "Payload + ZMQ Publish", val: pub, color: "#eab308" }
    );

    const sum = Math.max(
      stages.reduce((acc, s) => acc + Math.max(0, s.val), 0),
      0.1
    );
    barEl.innerHTML = stages
      .filter((s) => s.val > 0.05)
      .map((s) => `<div class="lat-seg" style="width:${((s.val / sum) * 100).toFixed(1)}%;background:${s.color}"></div>`)
      .join("");

    rowsEl.innerHTML = stages
      .map(
        (s) =>
          `<div class="lat-row">` +
          `<span class="lat-row-label"><i class="lat-swatch" style="background:${s.color}"></i>${s.label}</span>` +
          `<span class="lat-row-val">${s.val.toFixed(1)} ms</span>` +
          `</div>`
      )
      .join("");

    noteEl.textContent = isE2E
      ? "Measured from ZED hardware IMAGE capture timestamp to ZMQ publish (includes sensor readout, USB 3.0 transfer & ZED grab; excludes half exposure time)."
      : "OpenCV / Replay does not expose hardware sensor timestamps, so internal camera exposure & USB driver buffering are not included.";
  }

  function updateTelemetry(meta) {
    $("fps-pill").textContent = `${(meta.fps || 0).toFixed(1)} FPS`;
    updateLatencyUI(meta.latency);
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
  let hasConnectedOnce = false;

  function connectWS() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const url = `${proto}//${location.host}/ws/live?view=${encodeURIComponent(activeView)}&fps=30`;
    ws = new WebSocket(url);
    ws.binaryType = "arraybuffer";

    ws.onopen = () => {
      $("conn-dot").classList.add("online");
      if (hasConnectedOnce) {
        loadConfigAndStatus();
        loadCameraSettings();
        showToast("Reconnected to RimSight");
      }
      hasConnectedOnce = true;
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
      const backendSel = $("cfg-backend");
      if (backendSel) {
        const curBackend = backendSel.value;
        const showZed = Boolean(data.zed_available) || curBackend === "zed";
        let zedOpt = backendSel.querySelector('option[value="zed"]');
        if (showZed && !zedOpt) {
          zedOpt = document.createElement("option");
          zedOpt.value = "zed";
          zedOpt.textContent = "ZED 2i (Stereo Depth)";
          const replayOpt = backendSel.querySelector('option[value="replay"]');
          backendSel.insertBefore(zedOpt, replayOpt || null);
        } else if (!showZed && zedOpt) {
          zedOpt.remove();
        }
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

      const backendSel = $("cfg-backend");
      if (c.camera.backend === "zed" && !backendSel.querySelector('option[value="zed"]')) {
        const zedOpt = document.createElement("option");
        zedOpt.value = "zed";
        zedOpt.textContent = "ZED 2i (Stereo Depth)";
        const replayOpt = backendSel.querySelector('option[value="replay"]');
        backendSel.insertBefore(zedOpt, replayOpt || null);
      }
      backendSel.value = c.camera.backend;
      $("cfg-source-text").value = c.camera.source;
      const camSel = $("cfg-camera-select");
      if (camSel && [...camSel.options].some((o) => o.value === String(c.camera.source))) {
        camSel.value = String(c.camera.source);
      }
      $("cfg-det-mode").value = c.detection.mode;
      $("cfg-solver-mode").value = c.solver.mode;
      $("cfg-depth-cmap").value = c.solver.depth_colormap || "gray";

      $("sw-imu-gravity").checked = c.solver.use_imu_gravity !== false;
      $("sw-stereo-match").checked = c.solver.use_stereo_matching !== false;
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
      $("rec-stereo").checked = c.recording.record_stereo !== false;
      $("rec-annotated").checked = c.recording.record_annotated;
      $("rec-rgbd").checked = c.recording.record_rgbd;

      $("sw-single-target").checked = c.network.broadcast_single_target !== false;
      $("cfg-select-mode").value = c.network.target_select_mode || "continuity_conf";
      $("net-basket-jump").value = c.network.basket_max_jump_m ?? 0.8;
      $("net-ball-jump").value = c.network.ball_max_jump_m ?? 1.5;
      $("net-jump-confirm").value = c.network.jump_confirm_frames ?? 4;
      $("net-lock-timeout").value = c.network.target_lock_timeout_s ?? 1.0;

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
        const tags = [r.has_video ? "MP4" : null, r.has_stereo ? "STEREO" : null, r.has_rgbd ? "RGB-D" : null, "JSONL+IMU"].filter(Boolean).join(" · ");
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

  async function loadCameraSettings() {
    const tabBtn = $("tab-btn-camera");
    const tabsEl = $("inspector-tabs");
    const root = $("camera-settings-root");
    try {
      const res = await api("/api/camera/settings");
      camSchema = res.schema || null;
      camPendingInit = {};
      if (!camSchema) {
        tabBtn.classList.add("hidden");
        tabsEl.classList.remove("has-cam-tab");
        if (tabBtn.classList.contains("active")) {
          document.querySelector('.tab-btn[data-tab="source"]')?.click();
        }
        root.innerHTML = "";
        return;
      }
      tabBtn.textContent = camSchema.title || "Camera";
      tabBtn.classList.remove("hidden");
      tabsEl.classList.add("has-cam-tab");
      renderCameraSettings(camSchema);
    } catch (_) {
      tabBtn.classList.add("hidden");
      tabsEl.classList.remove("has-cam-tab");
    }
  }

  function flushLiveCameraPatch() {
    const patch = camPatchQueue;
    camPatchQueue = {};
    camPatchTimer = null;
    if (!Object.keys(patch).length) return;
    api("/api/camera/settings", {
      method: "PATCH",
      body: JSON.stringify({ patch, reopen: false }),
    }).catch((err) => showToast(`Camera setting error: ${err.message}`, true));
  }

  function queueLiveCameraPatch(key, value) {
    camPatchQueue[key] = value;
    if (!camPatchTimer) {
      camPatchTimer = setTimeout(flushLiveCameraPatch, 60);
    }
  }

  function fmtCtrlVal(ctrl, val) {
    const step = Number(ctrl.step || 1);
    const num = Number(val);
    const digits = step < 0.1 ? 2 : step < 1 ? 1 : 0;
    const base = Number.isFinite(num) ? num.toFixed(digits) : String(val);
    return ctrl.unit ? `${base} ${ctrl.unit}` : base;
  }

  function renderCameraSettings(schema) {
    const root = $("camera-settings-root");
    root.innerHTML = "";
    const vals = { ...(schema.values || {}) };

    const allowedUpdaters = [];
    const updateDisabledStates = () => {
      root.querySelectorAll("[data-disabled-key]").forEach((el) => {
        const depKey = el.dataset.disabledKey;
        const depEq = el.dataset.disabledEq === "true";
        const isDis = Boolean(vals[depKey]) === depEq;
        el.classList.toggle("disabled", isDis);
      });
      allowedUpdaters.forEach((fn) => fn());
    };

    schema.sections.forEach((sec, secIdx) => {
      if (secIdx > 0) {
        const div = document.createElement("div");
        div.className = "divider";
        root.appendChild(div);
      }

      const secEl = document.createElement("div");
      secEl.className = "cam-sec";

      const head = document.createElement("div");
      head.className = "cam-sec-head";
      head.innerHTML = `<span class="cam-sec-title">${sec.title}</span>`;
      if (sec.resettable) {
        const btnRst = document.createElement("button");
        btnRst.className = "btn btn-ghost btn-xs";
        btnRst.textContent = "Reset";
        btnRst.addEventListener("click", async () => {
          try {
            const r = await api("/api/camera/settings/reset", {
              method: "POST",
              body: JSON.stringify({ section: sec.id, reopen: false }),
            });
            if (r.schema) {
              camSchema = r.schema;
              renderCameraSettings(camSchema);
            }
            showToast(`${sec.title} reset to defaults`);
          } catch (err) {
            showToast(`Reset failed: ${err.message}`, true);
          }
        });
        head.appendChild(btnRst);
      }
      secEl.appendChild(head);

      let applyInitBtn = null;
      const markInitDirty = (key, val) => {
        camPendingInit[key] = val;
        if (applyInitBtn) {
          applyInitBtn.classList.add("btn-pending");
          applyInitBtn.textContent = "Apply & Reopen *";
        }
      };

      for (const ctrl of sec.controls) {
        const curVal = vals[ctrl.key];

        if (ctrl.type === "segmented") {
          const wrap = document.createElement("div");
          wrap.className = "field-row";
          const lbl = document.createElement("label");
          lbl.textContent = ctrl.label;
          wrap.appendChild(lbl);

          const seg = document.createElement("div");
          seg.className = "cam-seg";
          seg.style.gridTemplateColumns = `repeat(${ctrl.options.length}, 1fr)`;
          const parseVal = (raw) => (ctrl.value_type === "int" ? parseInt(raw, 10) : String(raw));
          const btnEntries = [];
          for (const opt of ctrl.options) {
            const b = document.createElement("button");
            b.type = "button";
            const optVal = parseVal(opt.value);
            b.className = "cam-seg-btn" + (String(curVal).toUpperCase() === String(optVal).toUpperCase() ? " active" : "");
            b.textContent = opt.label;
            b.addEventListener("click", () => {
              if (b.disabled) return;
              seg.querySelectorAll(".cam-seg-btn").forEach((x) => x.classList.remove("active"));
              b.classList.add("active");
              vals[ctrl.key] = optVal;
              if (sec.requires_reopen) markInitDirty(ctrl.key, optVal);
              else queueLiveCameraPatch(ctrl.key, optVal);
              updateDisabledStates();
            });
            btnEntries.push({ btn: b, val: optVal });
            seg.appendChild(b);
          }

          if (ctrl.allowed_by) {
            const depKey = ctrl.allowed_by.key;
            const depMap = ctrl.allowed_by.map || {};
            allowedUpdaters.push(() => {
              const allowed = depMap[String(vals[depKey]).toUpperCase()] || depMap[vals[depKey]];
              if (!Array.isArray(allowed) || !allowed.length) return;
              const allowedSet = new Set(allowed.map((x) => String(x)));
              let curAllowed = allowedSet.has(String(vals[ctrl.key]));
              if (!curAllowed) {
                const numericAllowed = allowed.map(Number).filter(Number.isFinite);
                const curNum = Number(vals[ctrl.key]);
                const le = numericAllowed.filter((v) => v <= curNum);
                const snapped = le.length ? Math.max(...le) : allowed[0];
                vals[ctrl.key] = parseVal(snapped);
                if (sec.requires_reopen && Object.keys(camPendingInit).length) {
                  camPendingInit[ctrl.key] = vals[ctrl.key];
                }
              }
              for (const entry of btnEntries) {
                const ok = allowedSet.has(String(entry.val));
                entry.btn.disabled = !ok;
                entry.btn.classList.toggle("active", String(vals[ctrl.key]) === String(entry.val));
              }
            });
          }

          wrap.appendChild(seg);
          secEl.appendChild(wrap);
        } else if (ctrl.type === "slider") {
          const wrap = document.createElement("div");
          wrap.className = "slider-row";
          if (ctrl.disabled_when) {
            wrap.dataset.disabledKey = ctrl.disabled_when.key;
            wrap.dataset.disabledEq = String(ctrl.disabled_when.equals);
          }
          const sh = document.createElement("div");
          sh.className = "slider-head";
          const lbl = document.createElement("label");
          lbl.textContent = ctrl.label;
          const valEl = document.createElement("span");
          valEl.className = "mono";
          valEl.textContent = fmtCtrlVal(ctrl, curVal);
          sh.append(lbl, valEl);

          const inp = document.createElement("input");
          inp.type = "range";
          inp.min = String(ctrl.min);
          inp.max = String(ctrl.max);
          inp.step = String(ctrl.step || 1);
          inp.value = String(curVal);
          inp.addEventListener("input", () => {
            const v = Number(ctrl.step || 1) < 1 ? parseFloat(inp.value) : parseInt(inp.value, 10);
            vals[ctrl.key] = v;
            valEl.textContent = fmtCtrlVal(ctrl, v);
            if (sec.requires_reopen) markInitDirty(ctrl.key, v);
            else queueLiveCameraPatch(ctrl.key, v);
          });

          wrap.append(sh, inp);
          secEl.appendChild(wrap);
        } else if (ctrl.type === "toggle") {
          const lbl = document.createElement("label");
          lbl.className = "toggle-item";
          const sp = document.createElement("span");
          sp.textContent = ctrl.label;
          const inp = document.createElement("input");
          inp.type = "checkbox";
          inp.className = "switch";
          inp.checked = Boolean(curVal);
          inp.addEventListener("change", () => {
            vals[ctrl.key] = inp.checked;
            updateDisabledStates();
            if (sec.requires_reopen) markInitDirty(ctrl.key, inp.checked);
            else queueLiveCameraPatch(ctrl.key, inp.checked);
          });
          lbl.append(sp, inp);
          secEl.appendChild(lbl);
        }
      }

      if (sec.requires_reopen) {
        applyInitBtn = document.createElement("button");
        applyInitBtn.className = "btn btn-ghost";
        applyInitBtn.textContent = "Apply & Reopen";
        applyInitBtn.addEventListener("click", async () => {
          const patch = Object.keys(camPendingInit).length
            ? { ...camPendingInit }
            : Object.fromEntries(sec.controls.map((c) => [c.key, vals[c.key]]));
          applyInitBtn.disabled = true;
          applyInitBtn.textContent = "Reopening camera...";
          showToast("Applying ZED init settings (reopening)...");
          try {
            const r = await api("/api/camera/settings", {
              method: "PATCH",
              body: JSON.stringify({ patch, reopen: true }),
            });
            camPendingInit = {};
            if (r.restarting) {
              applyInitBtn.textContent = "Restarting...";
              showToast("Saved ZED profile — restarting service (auto-reconnecting)...");
              return;
            }
            if (r.schema) {
              camSchema = r.schema;
              renderCameraSettings(camSchema);
            }
            showToast("ZED depth settings applied");
          } catch (err) {
            showToast(`Apply failed: ${err.message}`, true);
            applyInitBtn.disabled = false;
            applyInitBtn.textContent = "Apply & Reopen *";
          }
        });
        secEl.appendChild(applyInitBtn);
      }

      root.appendChild(secEl);
    });

    const footerDiv = document.createElement("div");
    footerDiv.className = "divider";
    root.appendChild(footerDiv);

    const actions = document.createElement("div");
    actions.className = "actions-row";
    const btnAllReset = document.createElement("button");
    btnAllReset.className = "btn btn-ghost";
    btnAllReset.textContent = "Reset All";
    btnAllReset.addEventListener("click", async () => {
      try {
        const r = await api("/api/camera/settings/reset", {
          method: "POST",
          body: JSON.stringify({ section: "all", reopen: true }),
        });
        if (r.restarting) {
          showToast("ZED defaults saved — restarting service (auto-reconnecting)...");
          return;
        }
        if (r.schema) {
          camSchema = r.schema;
          renderCameraSettings(camSchema);
        }
        showToast("All ZED settings reset");
      } catch (err) {
        showToast(`Reset failed: ${err.message}`, true);
      }
    });
    const btnSave = document.createElement("button");
    btnSave.className = "btn btn-primary";
    btnSave.textContent = `Save ${schema.title || "Camera"} YAML`;
    btnSave.addEventListener("click", async () => {
      try {
        const res = await api("/api/camera/settings/save", { method: "POST", body: "{}" });
        showToast(`Saved -> ${res.path}`);
      } catch (err) {
        showToast(`Save failed: ${err.message}`, true);
      }
    });
    actions.append(btnAllReset, btnSave);
    root.appendChild(actions);

    if (schema.settings_path) {
      const pathNote = document.createElement("div");
      pathNote.className = "subtle-text mono";
      pathNote.style.marginTop = "6px";
      pathNote.style.fontSize = "10.5px";
      pathNote.style.wordBreak = "break-all";
      pathNote.textContent = `Profile: ${schema.settings_path}`;
      root.appendChild(pathNote);
    }

    updateDisabledStates();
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
      await loadCameraSettings();
      showToast(`Active camera: ${res.camera}`);
    } catch (err) {
      showToast(`Switch failed: ${err.message}`, true);
    }
  });

  // Mode & toggles
  $("cfg-det-mode").addEventListener("change", (e) => patchConfig({ detection: { mode: e.target.value } }));
  $("cfg-solver-mode").addEventListener("change", (e) => patchConfig({ solver: { mode: e.target.value } }));
  $("cfg-depth-cmap").addEventListener("change", (e) => patchConfig({ solver: { depth_colormap: e.target.value } }));
  $("sw-imu-gravity").addEventListener("change", (e) => patchConfig({ solver: { use_imu_gravity: e.target.checked } }));
  $("sw-stereo-match").addEventListener("change", (e) => patchConfig({ solver: { use_stereo_matching: e.target.checked } }));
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
  $("btn-save-yaml-3").addEventListener("click", saveYaml);

  // Broadcast target filter controls
  function applyNetworkFilter() {
    const patch = {
      network: {
        broadcast_single_target: $("sw-single-target").checked,
        target_select_mode: $("cfg-select-mode").value,
        basket_max_jump_m: parseFloat($("net-basket-jump").value),
        ball_max_jump_m: parseFloat($("net-ball-jump").value),
        jump_confirm_frames: parseInt($("net-jump-confirm").value, 10),
        target_lock_timeout_s: parseFloat($("net-lock-timeout").value),
      },
    };
    return patchConfig(patch, "Broadcast filter updated");
  }
  $("sw-single-target").addEventListener("change", applyNetworkFilter);
  $("cfg-select-mode").addEventListener("change", applyNetworkFilter);
  $("btn-apply-network").addEventListener("click", applyNetworkFilter);
  ["net-basket-jump", "net-ball-jump", "net-jump-confirm", "net-lock-timeout"].forEach((id) => {
    $(id).addEventListener("change", applyNetworkFilter);
  });

  // Recording start/stop
  $("btn-record").addEventListener("click", async () => {
    try {
      if (!isRecording) {
        const res = await api("/api/record/start", {
          method: "POST",
          body: JSON.stringify({
            tag: $("rec-tag").value.trim() || null,
            record_video: $("rec-video").checked,
            record_stereo: $("rec-stereo").checked,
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
  loadCameraSettings();
  loadRecordings();
  connectWS();
})();
