(() => {
  "use strict";

  const state = {
    result: null,
    origImageObj: null,
    maskImageObj: null,
    mode: "side",
    opacity: 0.65,
    splitPercent: 50,
    activeSample: null,
  };

  // DOM references
  const modelStatusPill = document.getElementById("modelStatusPill");
  const modelStatusText = document.getElementById("modelStatusText");
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("fileInput");
  const errorBanner = document.getElementById("errorBanner");
  const samplesList = document.getElementById("samplesList");

  const emptyState = document.getElementById("emptyState");
  const loadingState = document.getElementById("loadingState");
  const viewerBody = document.getElementById("viewerBody");
  const stageFooter = document.getElementById("stageFooter");
  const statsGrid = document.getElementById("statsGrid");

  const resultFilename = document.getElementById("resultFilename");
  const origDimsBadge = document.getElementById("origDimsBadge");
  const statFloodPct = document.getElementById("statFloodPct");
  const statFloodPixels = document.getElementById("statFloodPixels");
  const statResolution = document.getElementById("statResolution");
  const statLatency = document.getElementById("statLatency");
  const statThreshold = document.getElementById("statThreshold");
  const maskDimsBadge = document.getElementById("maskDimsBadge");

  const sideView = document.getElementById("sideView");
  const splitView = document.getElementById("splitView");
  const overlayView = document.getElementById("overlayView");
  const opacityControl = document.getElementById("opacityControl");
  const opacityRange = document.getElementById("opacityRange");
  const opacityVal = document.getElementById("opacityVal");

  const originalImg = document.getElementById("originalImg");
  const maskImg = document.getElementById("maskImg");
  const splitStage = document.getElementById("splitStage");
  const splitOverlayCanvas = document.getElementById("splitOverlayCanvas");
  const splitClip = document.getElementById("splitClip");
  const splitOrigImg = document.getElementById("splitOrigImg");
  const splitHandle = document.getElementById("splitHandle");
  const fullOverlayCanvas = document.getElementById("fullOverlayCanvas");

  const downloadMaskBtn = document.getElementById("downloadMaskBtn");
  const downloadOverlayBtn = document.getElementById("downloadOverlayBtn");

  function showError(msg) {
    errorBanner.textContent = msg;
    errorBanner.hidden = false;
  }

  function clearError() {
    errorBanner.textContent = "";
    errorBanner.hidden = true;
  }

  function loadImage(src) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error("Could not decode image for preview."));
      img.src = src;
    });
  }

  async function checkHealth() {
    try {
      const res = await fetch("/api/health");
      if (!res.ok) throw new Error();
      const data = await res.json();
      if (data.model_loaded) {
        modelStatusPill.classList.remove("error");
        modelStatusText.textContent = "Model Ready";
      } else {
        modelStatusPill.classList.add("error");
        modelStatusText.textContent = "Weights Missing";
      }
    } catch {
      modelStatusPill.classList.add("error");
      modelStatusText.textContent = "Server Offline";
    }
  }

  function highlightActiveSample(filename) {
    state.activeSample = filename;
    document.querySelectorAll(".sample-item").forEach((el) => {
      el.classList.toggle("active", el.dataset.filename === filename);
    });
  }

  async function loadSamples() {
    try {
      const res = await fetch("/api/samples");
      if (!res.ok) return;
      const data = await res.json();
      const samples = data.samples || [];
      samplesList.innerHTML = "";

      samples.forEach((item) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "sample-item";
        btn.dataset.filename = item.filename;

        const img = document.createElement("img");
        img.className = "sample-thumb";
        img.src = item.url;
        img.alt = item.label;

        const textWrap = document.createElement("div");
        textWrap.className = "sample-text";

        const name = document.createElement("span");
        name.className = "sample-name";
        name.textContent = item.label;

        const tag = document.createElement("span");
        tag.className = "sample-tag";
        tag.textContent = item.tag;

        textWrap.append(name, tag);
        btn.append(img, textWrap);
        btn.addEventListener("click", () => runSample(item));
        samplesList.appendChild(btn);
      });

      // Auto-load the first real sample so the workspace is immediately interactive
      if (samples.length > 0 && !state.result) {
        runSample(samples[0]);
      }
    } catch {
      // Sample loading is optional; users can still upload their own images.
    }
  }

  async function runSample(sample) {
    clearError();
    highlightActiveSample(sample.filename);
    try {
      const res = await fetch(sample.url);
      if (!res.ok) throw new Error("Unable to load sample image.");
      const blob = await res.blob();
      const file = new File([blob], sample.filename, { type: blob.type || "image/jpeg" });
      await submitFile(file, sample.filename);
    } catch (err) {
      showError(err.message || "Failed to load sample image.");
    }
  }

  async function submitFile(file, sampleKey = null) {
    clearError();
    const ext = (file.name || "").split(".").pop().toLowerCase();
    if (!["png", "jpg", "jpeg", "webp"].includes(ext)) {
      showError("Unsupported format. Please upload a PNG, JPG, JPEG, or WEBP image.");
      return;
    }
    if (file.size > 20 * 1024 * 1024) {
      showError("File exceeds the 20 MB limit.");
      return;
    }

    if (!sampleKey) highlightActiveSample(null);

    emptyState.hidden = true;
    viewerBody.hidden = true;
    stageFooter.hidden = true;
    statsGrid.hidden = true;
    loadingState.hidden = false;

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch("/api/predict", { method: "POST", body: formData });
      const payload = await res.json();
      if (!res.ok) {
        throw new Error(payload.detail || "Segmentation request failed.");
      }

      const [origObj, maskObj] = await Promise.all([
        loadImage(payload.original_data_url),
        loadImage(payload.mask_data_url),
      ]);

      state.result = payload;
      state.origImageObj = origObj;
      state.maskImageObj = maskObj;

      renderResults();
      loadingState.hidden = true;
      viewerBody.hidden = false;
      stageFooter.hidden = false;
      statsGrid.hidden = false;
      requestAnimationFrame(syncSplitGeometry);
    } catch (err) {
      loadingState.hidden = true;
      emptyState.hidden = false;
      showError(err.message || "Segmentation failed.");
    }
  }

  function drawOverlay(canvas) {
    if (!state.origImageObj || !state.maskImageObj) return;
    const w = state.origImageObj.naturalWidth;
    const h = state.origImageObj.naturalHeight;
    canvas.width = w;
    canvas.height = h;

    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(state.origImageObj, 0, 0, w, h);

    // Render translucent cyan mask over positive pixels only
    const off = document.createElement("canvas");
    off.width = w;
    off.height = h;
    const octx = off.getContext("2d");
    octx.drawImage(state.maskImageObj, 0, 0, w, h);

    const imgData = octx.getImageData(0, 0, w, h);
    const data = imgData.data;
    const alpha = Math.round(state.opacity * 255);
    for (let i = 0; i < data.length; i += 4) {
      if (data[i] > 127) {
        data[i] = 6;       // cyan-500 R
        data[i + 1] = 182; // cyan-500 G
        data[i + 2] = 212; // cyan-500 B
        data[i + 3] = alpha;
      } else {
        data[i + 3] = 0;
      }
    }
    octx.putImageData(imgData, 0, 0);
    ctx.drawImage(off, 0, 0);
  }

  function syncSplitGeometry() {
    if (!state.origImageObj || splitView.hidden) return;
    const rect = splitOverlayCanvas.getBoundingClientRect();
    if (rect.width > 0 && rect.height > 0) {
      splitOrigImg.style.width = `${rect.width}px`;
      splitOrigImg.style.height = `${rect.height}px`;
    }
    const pct = Math.max(0, Math.min(100, state.splitPercent));
    splitClip.style.width = `${pct}%`;
    splitHandle.style.left = `${pct}%`;
    splitHandle.setAttribute("aria-valuenow", String(Math.round(pct)));
  }

  function applyMode(mode) {
    state.mode = mode;
    document.querySelectorAll(".seg-btn").forEach((btn) => {
      const active = btn.dataset.mode === mode;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });

    sideView.hidden = mode !== "side";
    splitView.hidden = mode !== "split";
    overlayView.hidden = mode !== "overlay";
    opacityControl.hidden = mode === "side";

    if (state.result) {
      if (mode === "split") {
        drawOverlay(splitOverlayCanvas);
        requestAnimationFrame(syncSplitGeometry);
      } else if (mode === "overlay") {
        drawOverlay(fullOverlayCanvas);
      }
    }
  }

  function renderResults() {
    const r = state.result;
    resultFilename.textContent = r.filename;
    resultFilename.title = r.filename;
    resultFilename.hidden = false;
    origDimsBadge.textContent = `${r.width} × ${r.height} RGB`;

    statFloodPct.textContent = `${r.flooded_pct.toFixed(1)}%`;
    statFloodPixels.textContent = `${r.flooded_pixels.toLocaleString()} / ${r.total_pixels.toLocaleString()} px`;
    statResolution.textContent = `${r.width} × ${r.height}`;
    statLatency.textContent = `${Math.round(r.inference_ms)} ms`;
    if (statThreshold && typeof r.threshold === "number") {
      statThreshold.textContent = r.threshold.toFixed(2);
    }
    if (maskDimsBadge && r.mask_width && r.mask_height) {
      maskDimsBadge.textContent = `${r.mask_width} × ${r.mask_height}`;
    }

    originalImg.src = r.original_data_url;
    maskImg.src = r.mask_data_url;
    splitOrigImg.src = r.original_data_url;

    drawOverlay(splitOverlayCanvas);
    drawOverlay(fullOverlayCanvas);
    applyMode(state.mode);
  }

  function triggerDownload(dataUrl, suffix) {
    if (!state.result) return;
    const base = state.result.filename.replace(/\.[^.]+$/, "");
    const a = document.createElement("a");
    a.href = dataUrl;
    a.download = `${base}_${suffix}.png`;
    document.body.appendChild(a);
    a.click();
    a.remove();
  }

  // ---- Events ----
  fileInput.addEventListener("change", () => {
    const file = fileInput.files?.[0];
    if (file) submitFile(file);
  });

  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });

  dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) submitFile(file);
  });

  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => applyMode(btn.dataset.mode));
  });

  opacityRange.addEventListener("input", () => {
    state.opacity = Number(opacityRange.value) / 100;
    opacityVal.textContent = `${opacityRange.value}%`;
    if (state.result) {
      drawOverlay(splitOverlayCanvas);
      drawOverlay(fullOverlayCanvas);
    }
  });

  // Dragging split slider
  let dragging = false;
  function updateSplit(clientX) {
    const rect = splitStage.getBoundingClientRect();
    if (rect.width <= 0) return;
    state.splitPercent = ((clientX - rect.left) / rect.width) * 100;
    syncSplitGeometry();
  }

  splitStage.addEventListener("pointerdown", (e) => {
    dragging = true;
    splitStage.setPointerCapture(e.pointerId);
    updateSplit(e.clientX);
  });
  splitStage.addEventListener("pointermove", (e) => {
    if (dragging) updateSplit(e.clientX);
  });
  splitStage.addEventListener("pointerup", () => {
    dragging = false;
  });
  splitHandle.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft") {
      state.splitPercent = Math.max(0, state.splitPercent - 5);
      syncSplitGeometry();
    } else if (e.key === "ArrowRight") {
      state.splitPercent = Math.min(100, state.splitPercent + 5);
      syncSplitGeometry();
    }
  });

  if (typeof ResizeObserver !== "undefined") {
    const ro = new ResizeObserver(() => {
      if (state.mode === "split" && state.result) syncSplitGeometry();
    });
    ro.observe(splitStage);
  }
  window.addEventListener("resize", () => {
    if (state.mode === "split" && state.result) syncSplitGeometry();
  });

  downloadMaskBtn.addEventListener("click", () => {
    if (state.result) triggerDownload(state.result.mask_data_url, "flood_mask");
  });

  downloadOverlayBtn.addEventListener("click", () => {
    if (state.result) {
      drawOverlay(fullOverlayCanvas);
      triggerDownload(fullOverlayCanvas.toDataURL("image/png"), "flood_overlay");
    }
  });

  // Boot
  checkHealth();
  loadSamples();
})();
