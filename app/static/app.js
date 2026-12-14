/* ============================================================================
   VN-Sign AI — Frontend Controller (Vanilla JS, 100% Offline, FastAPI REST)
   Hỗ trợ: Biển đã cắt | Ảnh đường phố (HSV) | So sánh 3 mô hình | Camera giả lập
   ============================================================================ */

const state = {
  models: [],
  selectedModel: "mobilenetv2",
  localizerMode: "full_image", // "full_image" | "hsv_contour"
  defaultCropThreshold: 0.6,
  defaultCameraThreshold: 0.8,
  samples: [],
  sampleGroupFilter: "all",
  sampleSearchQuery: "",
  streetFrames: [],
  activeSample: null,
  activeStreetIndex: null,
  uploadedFile: null,
  reportsData: null,
  activeReportTab: "overview",
  webcamStream: null,
  streetShowMask: false,
};

const cam = {
  source: "sim", // "sim" | "video" | "webcam"
  model: "mobilenetv2",
  simIndex: 0,
  simPlaying: false,
  simSessionId: `sim_${Date.now()}`,
  simBusy: false,
  simLoadedOnce: false,
  videoJobId: null,
  videoRunning: false,
  videoPollTimer: null,
  liveStream: null,
  liveRunning: false,
  liveSessionId: `live_${Date.now()}`,
  logEntries: [],
};

const GROUP_STYLE = {
  "Biển báo cấm": {
    cls: "grp-cam",
    icon: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><circle cx="12" cy="12" r="9"/><line x1="5.6" y1="5.6" x2="18.4" y2="18.4"/></svg>`,
  },
  "Biển báo nguy hiểm": {
    cls: "grp-nguy",
    icon: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M12 3L2 20h20L12 3z"/><line x1="12" y1="10" x2="12" y2="14"/><circle cx="12" cy="17" r="0.8" fill="currentColor" stroke="none"/></svg>`,
  },
  "Biển hiệu lệnh": {
    cls: "grp-hieu",
    icon: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><circle cx="12" cy="12" r="9"/><polyline points="12 8 16 12 12 16"/><line x1="8" y1="12" x2="16" y2="12"/></svg>`,
  },
  "Biển chỉ dẫn": {
    cls: "grp-chi",
    icon: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><rect x="3" y="4" width="18" height="16" rx="2"/><line x1="12" y1="11" x2="12" y2="16"/><circle cx="12" cy="8" r="0.8" fill="currentColor" stroke="none"/></svg>`,
  },
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function groupStyleFor(groupName) {
  return GROUP_STYLE[groupName] || GROUP_STYLE["Biển chỉ dẫn"];
}

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

/* ============================================================================
   NAVIGATION & MODALS
   ============================================================================ */

function switchView(tabName) {
  if (tabName !== "camera") {
    stopAllCameraActivity();
  }

  $$(".nav-tab").forEach((btn) => {
    const isAct = btn.dataset.tab === tabName;
    btn.classList.toggle("active", isAct);
    btn.setAttribute("aria-selected", String(isAct));
  });
  $$(".view").forEach((sec) => {
    sec.classList.toggle("active", sec.id === `view-${tabName}`);
  });

  if (tabName === "compare") {
    loadReportsIfNeeded();
    if (!$("#compareLiveOut").dataset.loaded && state.samples.length > 0) {
      runCompare({ sampleFilename: state.samples[0].filename });
    }
  } else if (tabName === "camera") {
    ensureCameraSimReady();
  }
}

function openLightbox(src, caption) {
  if (!src) return;
  $("#lightboxImg").src = src;
  $("#lightboxCaption").textContent = caption || "";
  $("#lightboxModal").classList.remove("hidden");
}

function closeLightbox() {
  $("#lightboxModal").classList.add("hidden");
}

function openHelpModal(tabName = "how") {
  hideFloatingTip();
  switchHelpTab(tabName);
  $("#helpModal").classList.remove("hidden");
}

function closeHelpModal() {
  $("#helpModal").classList.add("hidden");
}

function switchHelpTab(tabName) {
  $$(".help-tab").forEach((b) => b.classList.toggle("active", b.dataset.htab === tabName));
  $$(".help-pane").forEach((p) => p.classList.toggle("active", p.id === `hpane-${tabName}`));
}

function showFloatingTip(anchorEl, text) {
  const tip = $("#floatingTip");
  if (!text) return;
  tip.textContent = text;
  tip.classList.remove("hidden");
  const rect = anchorEl.getBoundingClientRect();
  const tipRect = tip.getBoundingClientRect();
  let top = rect.top - tipRect.height - 8;
  if (top < 10) top = rect.bottom + 8;
  let left = rect.left + rect.width / 2 - tipRect.width / 2;
  left = Math.max(10, Math.min(left, window.innerWidth - tipRect.width - 10));
  tip.style.top = `${top}px`;
  tip.style.left = `${left}px`;
}

function hideFloatingTip() {
  $("#floatingTip").classList.add("hidden");
}

/* ============================================================================
   INIT SYSTEM & SAMPLES
   ============================================================================ */

async function initApp() {
  try {
    const [healthRes, samplesRes, simRes] = await Promise.all([
      fetch("/api/health").then((r) => r.json()),
      fetch("/api/samples").then((r) => r.json()),
      fetch("/api/camera/sim-frames").then((r) => r.json()).catch(() => ({ frames: [] })),
    ]);

    state.models = healthRes.models || [];
    state.samples = samplesRes.samples || [];
    state.streetFrames = simRes.frames || [];

    const readyModels = state.models.filter((m) => m.ready);
    const pill = $("#systemStatusPill");
    if (readyModels.length === state.models.length && readyModels.length > 0) {
      $("#systemStatusText").textContent = `${readyModels.length}/3 mô hình sẵn sàng`;
      pill.classList.remove("warn");
    } else {
      $("#systemStatusText").textContent = `${readyModels.length}/3 mô hình`;
      pill.classList.add("warn");
    }

    // Thiết lập mặc định từ config.yaml
    $("#optDenoise").checked = Boolean(healthRes.default_denoise);
    $("#optClahe").checked = Boolean(healthRes.default_clahe);
    state.defaultCropThreshold = Number(healthRes.default_threshold ?? 0.6);
    state.defaultCameraThreshold = Number(healthRes.camera_default_threshold ?? 0.8);

    $("#optThreshold").value = String(state.defaultCropThreshold);
    $("#optThresholdVal").textContent = `${Math.round(state.defaultCropThreshold * 100)}%`;

    $("#camThreshold").value = String(state.defaultCameraThreshold);
    $("#camThresholdVal").textContent = `${Math.round(state.defaultCameraThreshold * 100)}%`;

    const defKey = healthRes.default_model || "mobilenetv2";
    const defReady = readyModels.find((m) => m.key === defKey) || readyModels[0];
    state.selectedModel = defReady ? defReady.key : defKey;
    cam.model = state.selectedModel;

    renderModelSelector();
    renderSampleStrips();
    renderStreetSampleStrip();
    syncCameraModelButtons();

    if (state.streetFrames.length > 0) {
      $("#camSimSlider").max = String(Math.max(0, state.streetFrames.length - 1));
      $("#camSimLabel").textContent = `1 / ${state.streetFrames.length} • ${state.streetFrames[0].filename}`;
    }

    // Tự động nhận dạng ảnh mẫu đầu tiên để giao diện sống động ngay khi mở
    if (state.samples.length > 0 && readyModels.length > 0) {
      selectSample(state.samples[0]);
    }
  } catch (err) {
    showError(`Không kết nối được máy chủ API: ${err.message}`);
  }
}

function renderModelSelector() {
  const host = $("#modelSelector");
  host.innerHTML = state.models
    .map((m) => {
      const active = m.key === state.selectedModel ? "active" : "";
      const disabled = m.ready ? "" : "disabled";
      const meta = m.ready ? `${m.tag} • ${m.size_mb} MB` : "Chưa có trọng số";
      return `
        <button type="button" class="model-pill ${active}" data-model="${m.key}" ${disabled}>
          <span class="model-pill-main">
            <span class="model-code">${escapeHtml(m.code)}</span>
            <span class="model-pill-name">${escapeHtml(m.name)}</span>
          </span>
          <span class="model-pill-meta">${escapeHtml(meta)}</span>
        </button>
      `;
    })
    .join("");

  $$(".model-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.selectedModel = btn.dataset.model;
      $$(".model-pill").forEach((b) => b.classList.toggle("active", b === btn));
      updateGradcamToggleState();
      triggerPredictIfReady();
    });
  });
  updateGradcamToggleState();
}

function updateGradcamToggleState() {
  const isCnn = state.selectedModel === "resnet50" || state.selectedModel === "mobilenetv2";
  const allowGc = isCnn && state.localizerMode === "full_image";
  $("#gradcamToggleWrap").style.opacity = allowGc ? "1" : "0.45";
  $("#optGradcam").disabled = !allowGc;
}

function normalizeVi(str) {
  return String(str ?? "")
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .replaceAll("đ", "d")
    .replaceAll("Đ", "d")
    .toLowerCase();
}

function getFilteredSamples() {
  const grp = state.sampleGroupFilter;
  const q = normalizeVi(state.sampleSearchQuery).trim();
  return state.samples.filter((s) => {
    if (grp !== "all" && s.group_name !== grp) return false;
    if (!q) return true;
    const idStr = String(s.class_id).padStart(2, "0");
    const hay = `${idStr} ${s.class_id} ${normalizeVi(s.class_name)} ${normalizeVi(s.qcvn_code || "")}`;
    return hay.includes(q);
  });
}

function renderFilteredSampleStrip() {
  const targetEl = $("#sampleStrip");
  const filtered = getFilteredSamples();
  const total = state.samples.length;
  $("#sampleCountLabel").textContent =
    filtered.length === total ? `${total} loại` : `${filtered.length} / ${total}`;

  if (filtered.length === 0) {
    targetEl.innerHTML = `<div class="cam-log-empty" style="grid-column:1/-1;padding:14px 6px">Không tìm thấy biển phù hợp.</div>`;
    return;
  }

  targetEl.innerHTML = filtered
    .map((s) => {
      const act = s.filename === state.activeSample ? "active" : "";
      return `
      <button type="button" class="sample-thumb ${act}" data-fname="${escapeHtml(s.filename)}" title="[${String(s.class_id).padStart(2, "0")}] ${escapeHtml(s.class_name)} (${escapeHtml(s.group_name)})">
        <img src="${escapeHtml(s.url)}" alt="${escapeHtml(s.class_name)}" loading="lazy" />
        <span class="sample-id-tag">${String(s.class_id).padStart(2, "0")}</span>
      </button>`;
    })
    .join("");

  targetEl.querySelectorAll(".sample-thumb").forEach((btn) => {
    btn.addEventListener("click", () => {
      const item = state.samples.find((s) => s.filename === btn.dataset.fname);
      if (item) selectSample(item);
    });
  });
}

function renderSampleStrips() {
  renderFilteredSampleStrip();

  const cmpEl = $("#compareSampleStrip");
  cmpEl.innerHTML = state.samples
    .map(
      (s) => `
      <button type="button" class="sample-thumb" data-fname="${escapeHtml(s.filename)}" title="[${String(s.class_id).padStart(2, "0")}] ${escapeHtml(s.class_name)}">
        <img src="${escapeHtml(s.url)}" alt="${escapeHtml(s.class_name)}" loading="lazy" />
        <span class="sample-id-tag">${String(s.class_id).padStart(2, "0")}</span>
      </button>`
    )
    .join("");

  cmpEl.querySelectorAll(".sample-thumb").forEach((btn) => {
    btn.addEventListener("click", () => {
      const item = state.samples.find((s) => s.filename === btn.dataset.fname);
      if (!item) return;
      cmpEl
        .querySelectorAll(".sample-thumb")
        .forEach((b) => b.classList.toggle("active", b.dataset.fname === item.filename));
      runCompare({ sampleFilename: item.filename });
    });
  });
}

function renderStreetSampleStrip() {
  const host = $("#streetSampleStrip");
  // Tuyển 12 ảnh đường phố tiêu biểu rải đều trong chuỗi Test
  const step = Math.max(1, Math.floor(state.streetFrames.length / 12));
  const picks = [];
  for (let i = 0; i < state.streetFrames.length && picks.length < 12; i += step) {
    picks.push(state.streetFrames[i]);
  }
  $("#streetSampleCountLabel").textContent = `${picks.length} ảnh`;
  host.innerHTML = picks
    .map(
      (f) => `
      <button type="button" class="sample-thumb" data-sidx="${f.index}" title="${escapeHtml(f.filename)} (${f.num_gt} biển)">
        <img src="${escapeHtml(f.thumb_url)}" alt="${escapeHtml(f.filename)}" loading="lazy" />
        <span class="sample-id-tag">${f.num_gt}b</span>
      </button>`
    )
    .join("");

  host.querySelectorAll(".sample-thumb").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.sidx);
      const item = state.streetFrames[idx];
      if (item) selectStreetSample(item);
    });
  });
}

function switchLocalizerMode(mode) {
  if (state.localizerMode === mode) return;
  state.localizerMode = mode;

  $$("#localizerSwitch .seg-btn").forEach((btn) => {
    const active = btn.dataset.loc === mode;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-checked", String(active));
  });

  const isStreet = mode === "hsv_contour";
  $("#cropSamplesBlock").classList.toggle("hidden", isStreet);
  $("#streetSamplesBlock").classList.toggle("hidden", !isStreet);

  // Điều chỉnh ngưỡng mặc định tương ứng (60% cho biển cắt, 80% cho đường phố chống báo giả)
  const targetTh = isStreet ? state.defaultCameraThreshold : state.defaultCropThreshold;
  $("#optThreshold").value = String(targetTh);
  $("#optThresholdVal").textContent = `${Math.round(targetTh * 100)}%`;
  updateGradcamToggleState();

  // Nếu đang dùng ảnh tải lên -> chạy lại luôn bằng chế độ mới; nếu dùng ảnh mẫu -> chọn ảnh mẫu phù hợp
  if (state.uploadedFile) {
    runPredict();
  } else if (isStreet && state.streetFrames.length > 0) {
    const idx = state.activeStreetIndex ?? 0;
    selectStreetSample(state.streetFrames[idx] || state.streetFrames[0]);
  } else if (!isStreet && state.samples.length > 0) {
    const found = state.samples.find((s) => s.filename === state.activeSample) || state.samples[0];
    selectSample(found);
  }
}

function selectSample(item) {
  state.activeSample = item.filename;
  state.activeStreetIndex = null;
  state.uploadedFile = null;
  $("#sampleStrip")
    .querySelectorAll(".sample-thumb")
    .forEach((b) => b.classList.toggle("active", b.dataset.fname === item.filename));
  showPreview(item.url, `[${String(item.class_id).padStart(2, "0")}] ${item.class_name}`);
  runPredict();
}

function selectStreetSample(item) {
  state.activeStreetIndex = item.index;
  state.activeSample = null;
  state.uploadedFile = null;
  $("#streetSampleStrip")
    .querySelectorAll(".sample-thumb")
    .forEach((b) => b.classList.toggle("active", Number(b.dataset.sidx) === item.index));
  showPreview(item.thumb_url, `${item.filename} • ${item.width}×${item.height}`);
  runPredict();
}

function selectUploadedFile(file) {
  state.uploadedFile = file;
  state.activeSample = null;
  state.activeStreetIndex = null;
  $$(".sample-thumb").forEach((b) => b.classList.remove("active"));
  const url = URL.createObjectURL(file);
  showPreview(url, file.name);
  runPredict();
}

function showPreview(src, metaText) {
  $("#dropzoneEmpty").classList.add("hidden");
  $("#dropzonePreviewWrap").classList.remove("hidden");
  $("#previewImg").src = src;
  $("#previewMeta").textContent = metaText || "";
}

function triggerPredictIfReady() {
  if (state.uploadedFile || state.activeSample || state.activeStreetIndex !== null) {
    runPredict();
  }
}

function showError(msg) {
  const el = $("#errorBanner");
  el.textContent = msg;
  el.classList.remove("hidden");
}

function hideError() {
  $("#errorBanner").classList.add("hidden");
}

/* ============================================================================
   PREDICT WORKSPACE (VIEW 1: BIỂN ĐÃ CẮT & ẢNH ĐƯỜNG PHỐ)
   ============================================================================ */

async function runPredict() {
  hideError();
  $("#loadingCard").classList.remove("hidden");
  $("#resultContainer").classList.add("hidden");
  $("#streetResultContainer").classList.add("hidden");

  const fd = new FormData();
  if (state.uploadedFile) {
    fd.append("file", state.uploadedFile);
  } else if (state.localizerMode === "hsv_contour" && state.activeStreetIndex !== null) {
    fd.append("street_sim_index", String(state.activeStreetIndex));
  } else if (state.activeSample) {
    fd.append("sample_filename", state.activeSample);
  } else {
    $("#loadingCard").classList.add("hidden");
    return;
  }

  fd.append("localizer", state.localizerMode);
  fd.append("model", state.selectedModel);
  fd.append("denoise", String($("#optDenoise").checked));
  fd.append("clahe", String($("#optClahe").checked));
  fd.append("confidence_threshold", $("#optThreshold").value);
  fd.append("include_gradcam", String($("#optGradcam").checked && !$("#optGradcam").disabled));

  try {
    const res = await fetch("/api/predict", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Lỗi khi nhận dạng ảnh");
    }
    if (data.mode === "hsv_contour") {
      renderStreetResult(data);
    } else {
      renderPredictResult(data);
    }
  } catch (err) {
    showError(err.message);
  } finally {
    $("#loadingCard").classList.add("hidden");
  }
}

function renderPredictResult(data) {
  const p = data.prediction;
  const gStyle = groupStyleFor(p.group_name);

  const hero = $("#resultHero");
  hero.className = `panel result-hero ${gStyle.cls}`;

  const groupBadge = $("#resGroupBadge");
  groupBadge.className = `group-badge ${gStyle.cls}`;
  groupBadge.innerHTML = `${gStyle.icon}<span>${escapeHtml(p.group_name)}</span>`;

  const qcvn = p.qcvn_code ? ` • ${p.qcvn_code}` : "";
  $("#resClassId").textContent = `ID ${String(p.label_id).padStart(2, "0")}${qcvn}`;
  $("#resModelTag").textContent = `${data.model_code} ${data.model_name}`;
  $("#resLabelName").textContent = p.label_name;

  const gtEl = $("#resGtBadge");
  if (data.ground_truth && data.ground_truth.class_id !== undefined) {
    const matched = Number(data.ground_truth.class_id) === Number(p.label_id);
    gtEl.className = `gt-badge ${matched ? "match" : "mismatch"}`;
    gtEl.textContent = matched
      ? "Khớp nhãn Test"
      : `Nhãn Test: [${String(data.ground_truth.class_id).padStart(2, "0")}] ${data.ground_truth.class_name}`;
  } else {
    gtEl.className = "gt-badge hidden";
  }

  const uncBanner = $("#resUncertainBanner");
  if (p.is_uncertain) {
    $("#resUncertainText").textContent = `Không chắc chắn (${p.confidence_pct.toFixed(1)}% < ngưỡng ${Math.round(p.threshold * 100)}%)`;
    uncBanner.classList.remove("hidden");
  } else {
    uncBanner.classList.add("hidden");
  }

  $("#resConfVal").textContent = `${p.confidence_pct.toFixed(2)}%`;
  $("#resPreMs").textContent = `${data.timings_ms.preprocess_ms.toFixed(1)} ms`;
  $("#resClfMs").textContent = `${data.timings_ms.classify_ms.toFixed(1)} ms`;
  $("#resTotalMs").textContent = `${data.timings_ms.total_ms.toFixed(1)} ms • ${data.fps} FPS`;

  $("#resTopK").innerHTML = (p.top_k || [])
    .map((item) => {
      const pct = Math.min(100, Math.max(0, Number(item.confidence) * 100));
      return `
        <div class="topk-item">
          <div class="topk-row-head">
            <span class="topk-name">[${String(item.label_id).padStart(2, "0")}] ${escapeHtml(item.label_name)}</span>
            <span class="topk-pct">${pct.toFixed(2)}%</span>
          </div>
          <div class="bar-track">
            <div class="bar-fill" style="width:${pct.toFixed(1)}%"></div>
          </div>
        </div>
      `;
    })
    .join("");

  const gcCard = $("#gradcamCard");
  if (data.gradcam) {
    gcCard.classList.remove("hidden");
    $("#gradcamLayer").textContent = data.gradcam.layer_name;
    $("#gradcamPair").innerHTML = `
      <figure class="gc-tile" data-src="${data.gradcam.input_image}" data-cap="Ảnh đầu vào mô hình (224×224)">
        <img src="${data.gradcam.input_image}" alt="Ảnh đầu vào CNN" />
        <figcaption>Đầu vào 224×224</figcaption>
      </figure>
      <figure class="gc-tile" data-src="${data.gradcam.overlay_image}" data-cap="Grad-CAM — ${escapeHtml(data.model_name)} (${escapeHtml(data.gradcam.layer_name)})">
        <img src="${data.gradcam.overlay_image}" alt="Bản đồ nhiệt Grad-CAM" />
        <figcaption>Vùng chú ý</figcaption>
      </figure>
    `;
    $("#gradcamPair").querySelectorAll(".gc-tile").forEach((el) => {
      el.addEventListener("click", () => openLightbox(el.dataset.src, el.dataset.cap));
    });
  } else {
    gcCard.classList.add("hidden");
  }

  $("#resSteps").innerHTML = (data.steps || [])
    .map(
      (st, idx) => `
      <figure class="step-card" data-src="${st.image}" data-cap="Bước ${idx + 1}: ${escapeHtml(st.label)} (${st.width}×${st.height})">
        <img src="${st.image}" alt="${escapeHtml(st.label)}" />
        <figcaption>
          ${idx + 1}. ${escapeHtml(st.label)}
          <span class="step-dim">${st.width}×${st.height}</span>
        </figcaption>
      </figure>
    `
    )
    .join("");

  $("#resSteps").querySelectorAll(".step-card").forEach((el) => {
    el.addEventListener("click", () => openLightbox(el.dataset.src, el.dataset.cap));
  });

  $("#resultContainer").classList.remove("hidden");
}

function renderStreetResult(data) {
  const dets = data.detections || [];
  state.streetShowMask = false;

  $("#streetModelTag").textContent = `${data.model_code} ${data.model_name}`;
  $("#streetCountVal").textContent = String(dets.length);
  $("#streetRawVal").textContent = String(data.raw_boxes_count);
  $("#streetLocMs").textContent = `${Number(data.timings_ms.localize_ms || 0).toFixed(1)} ms`;
  $("#streetTotalMs").textContent = `${Number(data.timings_ms.total_ms || 0).toFixed(1)} ms • ${data.fps} FPS`;

  const mainImg = $("#streetResultImg");
  const maskImg = $("#streetMaskImg");
  mainImg.src = data.annotated_image;
  maskImg.src = data.hsv_mask_image || "";
  mainImg.classList.remove("hidden");
  maskImg.classList.add("hidden");
  $("#toggleStreetMaskBtn").textContent = "Xem mặt nạ HSV";

  const gtText = data.num_gt_boxes ? ` • Ảnh gốc có ${data.num_gt_boxes} biển chuẩn` : "";
  $("#streetDetSummary").textContent = `Ngưỡng lọc ≥ ${Math.round(Number(data.threshold) * 100)}%${gtText}`;

  const grid = $("#streetDetGrid");
  if (dets.length === 0) {
    grid.innerHTML = `<div class="street-empty-card">Chưa phát hiện biển báo nào đạt ngưỡng ≥ ${Math.round(Number(data.threshold) * 100)}%. Thử giảm thanh Ngưỡng tin cậy hoặc bấm "Xem mặt nạ HSV" để kiểm tra vùng màu.</div>`;
  } else {
    grid.innerHTML = dets
      .map((d) => {
        const p = d.prediction;
        const g = groupStyleFor(p.group_name);
        return `
          <article class="street-det-card">
            <img class="street-det-crop" src="${d.crop_image}" alt="${escapeHtml(p.label_name)}" data-src="${d.crop_image}" data-cap="[${String(p.label_id).padStart(2, "0")}] ${escapeHtml(p.label_name)} (${p.confidence_pct.toFixed(1)}%)" />
            <div class="street-det-body">
              <span class="group-badge ${g.cls}" style="align-self:flex-start">${g.icon}<span>${escapeHtml(p.group_name)}</span></span>
              <div class="street-det-name">[${String(p.label_id).padStart(2, "0")}] ${escapeHtml(p.label_name)}</div>
              <div class="street-det-meta">
                <span class="mono">${d.bbox.width}×${d.bbox.height} px</span>
                <strong class="mono">${p.confidence_pct.toFixed(1)}%</strong>
              </div>
              <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, p.confidence_pct).toFixed(1)}%"></div></div>
            </div>
          </article>
        `;
      })
      .join("");

    grid.querySelectorAll(".street-det-crop").forEach((img) => {
      img.addEventListener("click", () => openLightbox(img.dataset.src, img.dataset.cap));
    });
  }

  $("#streetResultContainer").classList.remove("hidden");
}

/* ============================================================================
   COMPARE 3 MODELS + REPORTS (VIEW 2)
   ============================================================================ */

async function runCompare({ file = null, sampleFilename = null }) {
  $("#compareLoading").classList.remove("hidden");
  $("#compareLiveOut").classList.add("hidden");

  const fd = new FormData();
  if (file) fd.append("file", file);
  else if (sampleFilename) fd.append("sample_filename", sampleFilename);
  fd.append("denoise", String($("#optDenoise").checked));
  fd.append("clahe", String($("#optClahe").checked));
  fd.append("confidence_threshold", $("#optThreshold").value);

  try {
    const res = await fetch("/api/compare", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Không thể so sánh mô hình");
    renderCompareResults(data);
    $("#compareLiveOut").dataset.loaded = "1";
  } catch (err) {
    $("#compareCardsGrid").innerHTML = `<div class="alert-error">${escapeHtml(err.message)}</div>`;
    $("#compareLiveOut").classList.remove("hidden");
  } finally {
    $("#compareLoading").classList.add("hidden");
  }
}

function renderCompareResults(data) {
  const gtHtml = data.ground_truth
    ? `<strong>Nhãn thực tế (Test):</strong> [${String(data.ground_truth.class_id).padStart(2, "0")}] ${escapeHtml(data.ground_truth.class_name)} • ${escapeHtml(data.ground_truth.group_name)}`
    : `<strong>Ảnh tải lên</strong> • ${data.image_size[0]}×${data.image_size[1]} px`;

  $("#compareSourceBar").innerHTML = `
    <img src="${data.input_preview}" alt="Ảnh so sánh" />
    <div>${gtHtml}</div>
  `;

  const items = data.results || [];
  const fastestMs = Math.min(...items.map((r) => r.timings_ms.total_ms));

  $("#compareCardsGrid").innerHTML = items
    .map((r) => {
      const p = r.prediction;
      const g = groupStyleFor(p.group_name);
      const isFastest = r.timings_ms.total_ms === fastestMs;
      const gcHtml = r.gradcam
        ? `<img class="cmp-gc" src="${r.gradcam.overlay_image}" alt="Grad-CAM ${escapeHtml(r.model_name)}" data-src="${r.gradcam.overlay_image}" data-cap="Grad-CAM ${escapeHtml(r.model_name)}" />`
        : "";
      const topHtml = (p.top_k || [])
        .map(
          (t) =>
            `<div>[${String(t.label_id).padStart(2, "0")}] ${escapeHtml(t.label_name)} — <span class="mono">${(t.confidence * 100).toFixed(1)}%</span></div>`
        )
        .join("");

      return `
        <article class="cmp-card">
          <div class="cmp-card-head">
            <span class="cmp-title">
              <span class="model-code">${escapeHtml(r.model_code)}</span>
              <span>${escapeHtml(r.model_name)}</span>
            </span>
            ${isFastest ? `<span class="winner-pill">Nhanh nhất</span>` : ""}
          </div>
          <span class="group-badge ${g.cls}" style="align-self:flex-start">${g.icon}<span>${escapeHtml(p.group_name)}</span></span>
          <div class="cmp-pred-name">[${String(p.label_id).padStart(2, "0")}] ${escapeHtml(p.label_name)}</div>
          <div class="cmp-metrics">
            <div class="cmp-metric-box">
              <small>Độ tin cậy</small>
              <strong>${p.confidence_pct.toFixed(2)}%</strong>
            </div>
            <div class="cmp-metric-box">
              <small>Thời gian CPU</small>
              <strong>${r.timings_ms.total_ms.toFixed(1)} ms</strong>
            </div>
          </div>
          ${gcHtml}
          <div class="cmp-mini-topk">${topHtml}</div>
        </article>
      `;
    })
    .join("");

  $("#compareCardsGrid").querySelectorAll(".cmp-gc").forEach((img) => {
    img.addEventListener("click", () => openLightbox(img.dataset.src, img.dataset.cap));
  });
  $("#compareLiveOut").classList.remove("hidden");
}

async function loadReportsIfNeeded() {
  if (state.reportsData) {
    renderReportTab(state.activeReportTab);
    return;
  }
  const res = await fetch("/api/reports");
  state.reportsData = await res.json();
  renderReportTab(state.activeReportTab);
}

function buildHtmlTable(rows, columns) {
  if (!rows || rows.length === 0) return "";
  const head = columns.map((c) => `<th>${escapeHtml(c.label)}</th>`).join("");
  const body = rows
    .map(
      (r) =>
        `<tr>${columns
          .map((c) => {
            const val = c.format ? c.format(r[c.key], r) : r[c.key];
            const cls = c.mono ? ' class="mono"' : "";
            return `<td${cls}>${escapeHtml(val)}</td>`;
          })
          .join("")}</tr>`
    )
    .join("");
  return `<div class="table-wrap"><table class="data-table"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
}

function buildFiguresGrid(figList) {
  if (!figList || figList.length === 0) return "";
  return `<div class="figures-grid">${figList
    .map(
      (f) => `
      <figure class="fig-card" data-src="${escapeHtml(f.url)}" data-cap="${escapeHtml(f.title)}">
        <img src="${escapeHtml(f.url)}" alt="${escapeHtml(f.title)}" loading="lazy" />
        <figcaption>${escapeHtml(f.title)}</figcaption>
      </figure>`
    )
    .join("")}</div>`;
}

function renderReportTab(tabKey) {
  state.activeReportTab = tabKey;
  $$("#reportTabs .sub-tab").forEach((b) => b.classList.toggle("active", b.dataset.rtab === tabKey));
  const d = state.reportsData;
  if (!d) return;

  let html = "";
  if (tabKey === "overview") {
    html += buildHtmlTable(d.model_comparison, [
      { key: "display_name", label: "Mô hình" },
      { key: "accuracy_pct", label: "Test Acc (%)", mono: true },
      { key: "group_accuracy_pct", label: "Acc 4 nhóm (%)", mono: true },
      { key: "f1_macro_pct", label: "F1-Macro (%)", mono: true },
      { key: "f1_weighted_pct", label: "F1-Weighted (%)", mono: true },
      { key: "weights_size_mb", label: "Dung lượng (MB)", mono: true },
      { key: "total_ms", label: "CPU (ms)", mono: true },
      { key: "fps", label: "FPS CPU", mono: true },
    ]);
    html += buildFiguresGrid(d.figures.overview);
  } else if (tabKey === "errors") {
    html += buildFiguresGrid(d.figures.errors);
    html += buildHtmlTable(d.top_confused, [
      { key: "true_id", label: "ID thật", mono: true },
      { key: "true_name", label: "Biển thực tế" },
      { key: "pred_id", label: "ID đoán", mono: true },
      { key: "pred_name", label: "Biển dự đoán" },
      { key: "error_count", label: "Số lần nhầm", mono: true },
    ]);
  } else if (tabKey === "robustness") {
    html += buildFiguresGrid(d.figures.robustness);
  } else if (tabKey === "ablation") {
    html += buildHtmlTable(d.ablation, [
      { key: "experiment_label", label: "Cấu hình thí nghiệm" },
      { key: "accuracy_pct", label: "Test Acc (%)", mono: true },
      { key: "delta_vs_full_pct", label: "Chênh lệch (%)", mono: true, format: (v) => (Number(v) > 0 ? `+${v}` : `${v}`) },
      { key: "f1_macro_pct", label: "F1-Macro (%)", mono: true },
      { key: "f1_weighted_pct", label: "F1-Weighted (%)", mono: true },
    ]);
    html += buildFiguresGrid(d.figures.ablation);
    html += buildHtmlTable(d.preprocessing_m1, [
      { key: "variant", label: "Tiền xử lý (M1 HOG+SVM, Val)" },
      { key: "val_accuracy", label: "Val Acc (%)", mono: true },
      { key: "val_f1_macro", label: "F1-Macro (%)", mono: true },
      { key: "val_f1_weighted", label: "F1-Weighted (%)", mono: true },
    ]);
  } else if (tabKey === "localizer") {
    html += buildHtmlTable(d.localizer_iou, [
      { key: "stage", label: "Cấu hình đánh giá (478 ảnh Test gốc)" },
      { key: "total_gt", label: "Biển GT", mono: true },
      { key: "matched_tp", label: "Khớp TP", mono: true },
      { key: "recall_pct", label: "Recall (%)", mono: true },
      { key: "precision_pct", label: "Precision (%)", mono: true },
      { key: "mean_iou", label: "Mean IoU", mono: true },
      { key: "cls_acc_on_matched_pct", label: "Acc phân loại (%)", mono: true, format: (v) => (v === "" ? "—" : v) },
      { key: "avg_time_ms", label: "CPU (ms)", mono: true },
    ]);
    html += buildFiguresGrid(d.figures.localizer);
  } else if (tabKey === "data") {
    html += buildFiguresGrid(d.figures.data);
  }

  const host = $("#reportContent");
  host.innerHTML = html;
  host.querySelectorAll(".fig-card").forEach((el) => {
    el.addEventListener("click", () => openLightbox(el.dataset.src, el.dataset.cap));
  });
}

/* ============================================================================
   VIEW 3: CAMERA GIẢ LẬP (GIẢ LẬP TEST | TẢI VIDEO | WEBCAM TRỰC TIẾP)
   ============================================================================ */

function showCamError(msg) {
  const el = $("#camErrorBanner");
  el.textContent = msg;
  el.classList.remove("hidden");
}

function hideCamError() {
  $("#camErrorBanner").classList.add("hidden");
}

function syncCameraModelButtons() {
  $$("#camModelRow .cam-m-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.cmodel === cam.model);
  });
}

function setCamLiveBadge(active, label = "LIVE") {
  const badge = $("#camLiveBadge");
  $("#camLiveBadgeText").textContent = label;
  badge.classList.toggle("hidden", !active);
}

function switchCameraSource(src) {
  stopAllCameraActivity();
  hideCamError();
  cam.source = src;

  $$("#camSourceTabs .sub-tab").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.csource === src);
  });
  $("#camBarSim").classList.toggle("hidden", src !== "sim");
  $("#camBarVideo").classList.toggle("hidden", src !== "video");
  $("#camBarWebcam").classList.toggle("hidden", src !== "webcam");
  $("#camOptGtWrap").classList.toggle("hidden", src !== "sim");
  if (src !== "sim") {
    $("#camIouPill").classList.add("hidden");
  }

  if (src === "sim") {
    if (state.streetFrames.length > 0) {
      fetchAndRenderSimFrame(cam.simIndex, { useTracker: false, resetTracker: true });
    }
  } else if (src === "video") {
    $("#camStageImg").classList.add("hidden");
    $("#camMaskWrap").classList.add("hidden");
    $("#camEmptyState").classList.remove("hidden");
    $("#camEmptyTitle").textContent = "Chọn tệp video hành trình (.mp4, .avi, .mov)";
    $("#camEmptySub").textContent = "Hệ thống đọc từng khung hình và vẽ khung biển báo trực tiếp qua MJPEG";
  } else if (src === "webcam") {
    $("#camStageImg").classList.add("hidden");
    $("#camMaskWrap").classList.add("hidden");
    $("#camEmptyState").classList.remove("hidden");
    $("#camEmptyTitle").textContent = "Webcam trực tiếp trên trình duyệt";
    $("#camEmptySub").textContent = "Bấm 'Bật Webcam trực tiếp' và đưa ảnh biển báo trước ống kính";
  }
}

function stopAllCameraActivity() {
  // 1. Dừng giả lập Test
  cam.simPlaying = false;
  updateSimPlayButton();

  // 2. Dừng Video MJPEG
  stopVideoStream();

  // 3. Dừng Webcam trực tiếp
  stopLiveWebcam();
  setCamLiveBadge(false);
}

function updateSimPlayButton() {
  const btn = $("#camSimPlayBtn");
  if (cam.simPlaying) {
    btn.innerHTML = `<svg viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/></svg><span>Tạm dừng</span>`;
  } else {
    btn.innerHTML = `<svg viewBox="0 0 24 24" fill="currentColor"><polygon points="6 4 20 12 6 20 6 4"/></svg><span>Phát hành trình</span>`;
  }
}

function ensureCameraSimReady() {
  if (!cam.simLoadedOnce && cam.source === "sim" && state.streetFrames.length > 0) {
    cam.simLoadedOnce = true;
    fetchAndRenderSimFrame(0, { useTracker: false, resetTracker: true });
  }
}

function pushCamLogEntries(detections, tagText) {
  if (!detections || detections.length === 0) return;
  for (const d of detections) {
    const p = d.prediction || d;
    const conf = p.confidence_pct !== undefined ? p.confidence_pct : Number(p.confidence || 0) * 100;
    cam.logEntries.unshift({
      label_id: p.label_id,
      label_name: p.label_name,
      group_name: p.group_name,
      confidence_pct: Number(conf).toFixed(1),
      crop_image: d.crop_image || "",
      tag: tagText,
    });
  }
  cam.logEntries = cam.logEntries.slice(0, 35);
  renderCamLog();
}

function renderCamLog() {
  const host = $("#camLogList");
  if (cam.logEntries.length === 0) {
    host.innerHTML = `<div class="cam-log-empty">Chưa có biển báo nào được ghi nhận.</div>`;
    return;
  }
  host.innerHTML = cam.logEntries
    .map((e) => {
      const g = groupStyleFor(e.group_name);
      return `
        <div class="cam-log-item">
          ${e.crop_image ? `<img src="${e.crop_image}" alt="${escapeHtml(e.label_name)}" />` : ""}
          <div class="cam-log-info">
            <div class="cam-log-title" title="${escapeHtml(e.label_name)}">[${String(e.label_id).padStart(2, "0")}] ${escapeHtml(e.label_name)}</div>
            <div class="cam-log-sub">
              <span class="group-badge ${g.cls}" style="padding:1px 7px;font-size:11px">${escapeHtml(e.group_name)}</span>
              <span class="cam-log-conf">${e.confidence_pct}%</span>
            </div>
            <div class="cam-log-sub"><span class="mono">${escapeHtml(e.tag)}</span></div>
          </div>
        </div>
      `;
    })
    .join("");
}

function applyCameraFrameResponse(data, tagText) {
  $("#camEmptyState").classList.add("hidden");
  const stageImg = $("#camStageImg");
  stageImg.src = data.annotated_image;
  stageImg.classList.remove("hidden");

  if ($("#camOptMask").checked && data.hsv_mask_image) {
    $("#camMaskImg").src = data.hsv_mask_image;
    $("#camMaskWrap").classList.remove("hidden");
  } else {
    $("#camMaskWrap").classList.add("hidden");
  }

  $("#camKpiFps").textContent = `${Number(data.fps || 0).toFixed(1)} FPS`;
  $("#camKpiDet").textContent = String((data.detections || []).length);
  $("#camKpiRaw").textContent = String(data.raw_boxes_count || 0);

  if (cam.source === "sim" && $("#camOptGt").checked && data.matched_iou_avg !== null && data.matched_iou_avg !== undefined) {
    $("#camIouVal").textContent = Number(data.matched_iou_avg).toFixed(3);
    $("#camIouPill").classList.remove("hidden");
  } else {
    $("#camIouPill").classList.add("hidden");
  }

  pushCamLogEntries(data.detections, tagText);
}

async function fetchAndRenderSimFrame(index, { useTracker = false, resetTracker = false } = {}) {
  if (state.streetFrames.length === 0 || cam.simBusy) return;
  cam.simBusy = true;
  hideCamError();

  const total = state.streetFrames.length;
  cam.simIndex = ((index % total) + total) % total;
  const meta = state.streetFrames[cam.simIndex];
  $("#camSimSlider").value = String(cam.simIndex);
  $("#camSimLabel").textContent = `${cam.simIndex + 1} / ${total} • ${meta.filename}`;

  const fd = new FormData();
  fd.append("sim_index", String(cam.simIndex));
  fd.append("model", cam.model);
  fd.append("confidence_threshold", $("#camThreshold").value);
  fd.append("use_tracker", String(useTracker));
  fd.append("show_gt", String($("#camOptGt").checked));
  fd.append("include_mask", String($("#camOptMask").checked));
  fd.append("session_id", cam.simSessionId);
  fd.append("reset_tracker", String(resetTracker));

  try {
    const res = await fetch("/api/camera/frame", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Lỗi xử lý khung hình giả lập");
    applyCameraFrameResponse(data, `Test #${cam.simIndex + 1} (${meta.filename})`);
  } catch (err) {
    showCamError(err.message);
    cam.simPlaying = false;
    updateSimPlayButton();
    setCamLiveBadge(false);
  } finally {
    cam.simBusy = false;
  }
}

async function runSimPlaybackLoop() {
  setCamLiveBadge(true, "SIM");
  let firstStep = true;
  while (cam.simPlaying && cam.source === "sim") {
    const useTrk = $("#camOptTracker").checked;
    await fetchAndRenderSimFrame(cam.simIndex, { useTracker: useTrk, resetTracker: firstStep });
    firstStep = false;
    if (!cam.simPlaying) break;
    cam.simIndex = (cam.simIndex + 1) % Math.max(1, state.streetFrames.length);
    await new Promise((r) => setTimeout(r, 120));
  }
  setCamLiveBadge(false);
}

/* --- Nguồn 2: Upload Video .mp4 (MJPEG Stream) --- */

async function handleVideoFileSelected(file) {
  hideCamError();
  stopVideoStream();
  $("#camVideoStatusLabel").textContent = "Đang tải video lên…";
  $("#camVideoPlayBtn").disabled = true;

  const fd = new FormData();
  fd.append("file", file);
  try {
    const res = await fetch("/api/camera/video", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Không tải được video");
    cam.videoJobId = data.job_id;
    $("#camVideoStatusLabel").textContent = `${data.filename} • ${data.width}×${data.height} (${data.total_frames} khung)`;
    $("#camVideoPlayBtn").disabled = false;
    $("#camEmptyTitle").textContent = `Đã sẵn sàng: ${data.filename}`;
    $("#camEmptySub").textContent = "Bấm 'Phát phân tích' để nhận dạng biển báo trên từng khung hình video";
  } catch (err) {
    showCamError(err.message);
    $("#camVideoStatusLabel").textContent = "Lỗi tải video";
  }
}

function startVideoStream() {
  if (!cam.videoJobId) return;
  hideCamError();
  cam.videoRunning = true;
  cam.logEntries = [];
  renderCamLog();

  const params = new URLSearchParams({
    model: cam.model,
    confidence_threshold: $("#camThreshold").value,
    use_tracker: String($("#camOptTracker").checked),
    show_mask: String($("#camOptMask").checked),
    target_fps: "8",
    _t: String(Date.now()),
  });

  $("#camEmptyState").classList.add("hidden");
  $("#camMaskWrap").classList.add("hidden");
  const img = $("#camStageImg");
  img.src = `/api/camera/video/${cam.videoJobId}/stream?${params.toString()}`;
  img.classList.remove("hidden");

  $("#camVideoPlayBtn").disabled = true;
  $("#camVideoStopBtn").disabled = false;
  setCamLiveBadge(true, "VIDEO");

  clearInterval(cam.videoPollTimer);
  cam.videoPollTimer = setInterval(async () => {
    if (!cam.videoJobId || !cam.videoRunning) return;
    try {
      const res = await fetch(`/api/camera/video/${cam.videoJobId}/status`);
      if (!res.ok) return;
      const st = await res.json();
      $("#camKpiFps").textContent = `${Number(st.fps || 0).toFixed(1)} FPS`;
      $("#camKpiDet").textContent = String(st.detections_count || 0);
      $("#camKpiRaw").textContent = String(st.raw_boxes_count || 0);
      $("#camVideoStatusLabel").textContent = `Khung ${st.frame_idx} / ${st.total_frames}`;

      if (st.events && st.events.length > 0) {
        cam.logEntries = st.events.map((ev) => ({
          label_id: ev.label_id,
          label_name: ev.label_name,
          group_name: ev.group_name,
          confidence_pct: Number(ev.confidence_pct).toFixed(1),
          crop_image: ev.crop_image || "",
          tag: `Video ${ev.time_sec}s (khung #${ev.frame})`,
        }));
        renderCamLog();
      }

      if (st.done && !st.running) {
        clearInterval(cam.videoPollTimer);
        cam.videoRunning = false;
        $("#camVideoPlayBtn").disabled = false;
        $("#camVideoStopBtn").disabled = true;
        setCamLiveBadge(false);
      }
    } catch (_) {
      // Bỏ qua lỗi mạng thoáng qua khi đang dừng stream
    }
  }, 450);
}

function stopVideoStream() {
  clearInterval(cam.videoPollTimer);
  cam.videoPollTimer = null;
  if (cam.videoJobId && cam.videoRunning) {
    fetch(`/api/camera/video/${cam.videoJobId}/stop`, { method: "POST" }).catch(() => {});
  }
  if (cam.videoRunning) {
    $("#camStageImg").removeAttribute("src");
  }
  cam.videoRunning = false;
  $("#camVideoPlayBtn").disabled = !cam.videoJobId;
  $("#camVideoStopBtn").disabled = true;
  setCamLiveBadge(false);
}

/* --- Nguồn 3: Webcam trực tiếp (vòng lặp không chồng chéo yêu cầu) --- */

async function startLiveWebcam() {
  hideCamError();
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showCamError("Trình duyệt không hỗ trợ truy cập Webcam.");
    return;
  }
  try {
    cam.liveStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment", width: { ideal: 960 }, height: { ideal: 540 } },
    });
    const vid = $("#camLiveVideo");
    vid.srcObject = cam.liveStream;
    await vid.play();

    cam.liveRunning = true;
    cam.liveSessionId = `live_${Date.now()}`;
    $("#camLiveStartBtn").disabled = true;
    $("#camLiveStopBtn").disabled = false;
    $("#camLiveStatusLabel").textContent = "Đang phân tích trực tiếp…";
    setCamLiveBadge(true, "LIVE");

    runLiveWebcamLoop();
  } catch (err) {
    showCamError(`Không bật được Webcam: ${err.message}`);
  }
}

function stopLiveWebcam() {
  cam.liveRunning = false;
  if (cam.liveStream) {
    cam.liveStream.getTracks().forEach((t) => t.stop());
    cam.liveStream = null;
  }
  $("#camLiveVideo").srcObject = null;
  $("#camLiveStartBtn").disabled = false;
  $("#camLiveStopBtn").disabled = true;
  $("#camLiveStatusLabel").textContent = "Đã tắt";
  setCamLiveBadge(false);
}

async function runLiveWebcamLoop() {
  const vid = $("#camLiveVideo");
  const canvas = $("#camLiveCanvas");
  const ctx = canvas.getContext("2d");
  let first = true;
  let frameNo = 0;

  while (cam.liveRunning && cam.source === "webcam") {
    const vw = vid.videoWidth || 640;
    const vh = vid.videoHeight || 480;
    const scale = Math.min(1.0, 800 / vw);
    canvas.width = Math.max(1, Math.round(vw * scale));
    canvas.height = Math.max(1, Math.round(vh * scale));
    ctx.drawImage(vid, 0, 0, canvas.width, canvas.height);

    const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.82));
    if (!blob || !cam.liveRunning) break;

    frameNo += 1;
    const fd = new FormData();
    fd.append("file", blob, "live_frame.jpg");
    fd.append("model", cam.model);
    fd.append("confidence_threshold", $("#camThreshold").value);
    fd.append("use_tracker", String($("#camOptTracker").checked));
    fd.append("include_mask", String($("#camOptMask").checked));
    fd.append("session_id", cam.liveSessionId);
    fd.append("reset_tracker", String(first));
    first = false;

    try {
      const res = await fetch("/api/camera/frame", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Lỗi khung hình Webcam");
      if (cam.liveRunning) {
        const nowStr = new Date().toLocaleTimeString("vi-VN", { hour12: false });
        applyCameraFrameResponse(data, `Webcam ${nowStr} (#${frameNo})`);
      }
    } catch (err) {
      showCamError(err.message);
      stopLiveWebcam();
      break;
    }
  }
}

/* ============================================================================
   WEBCAM SNAPSHOT MODAL (VIEW 1)
   ============================================================================ */

async function openWebcamModal() {
  hideError();
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showError("Trình duyệt không hỗ trợ Webcam.");
    return;
  }
  try {
    state.webcamStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
    $("#webcamVideo").srcObject = state.webcamStream;
    $("#webcamModal").classList.remove("hidden");
  } catch (err) {
    showError(`Không mở được Webcam: ${err.message}`);
  }
}

function closeWebcamModal() {
  if (state.webcamStream) {
    state.webcamStream.getTracks().forEach((t) => t.stop());
    state.webcamStream = null;
  }
  $("#webcamVideo").srcObject = null;
  $("#webcamModal").classList.add("hidden");
}

function captureFromWebcam() {
  const video = $("#webcamVideo");
  const canvas = $("#webcamCanvas");
  canvas.width = video.videoWidth || 640;
  canvas.height = video.videoHeight || 480;
  canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
  canvas.toBlob((blob) => {
    closeWebcamModal();
    if (!blob) return;
    const file = new File([blob], "webcam_capture.png", { type: "image/png" });
    selectUploadedFile(file);
  }, "image/png");
}

/* ============================================================================
   EVENT WIRING
   ============================================================================ */

document.addEventListener("DOMContentLoaded", () => {
  // Navigation
  $$(".nav-tab").forEach((btn) => btn.addEventListener("click", () => switchView(btn.dataset.tab)));
  $(".brand").addEventListener("click", (e) => {
    e.preventDefault();
    switchView("recognize");
  });

  // View 1 Mode Switch: Biển đã cắt vs Ảnh đường phố
  $$("#localizerSwitch .seg-btn").forEach((btn) =>
    btn.addEventListener("click", () => switchLocalizerMode(btn.dataset.loc))
  );

  // Lọc 52 ảnh mẫu theo nhóm biển & tìm kiếm tên/ID không dấu
  $$("#sampleGroupFilter .sample-chip").forEach((btn) =>
    btn.addEventListener("click", () => {
      state.sampleGroupFilter = btn.dataset.sgrp;
      $$("#sampleGroupFilter .sample-chip").forEach((b) => b.classList.toggle("active", b === btn));
      renderFilteredSampleStrip();
    })
  );
  $("#sampleSearchInput").addEventListener("input", (e) => {
    state.sampleSearchQuery = e.target.value || "";
    renderFilteredSampleStrip();
  });

  // Street Mask toggle & Lightbox
  $("#toggleStreetMaskBtn").addEventListener("click", () => {
    state.streetShowMask = !state.streetShowMask;
    $("#streetResultImg").classList.toggle("hidden", state.streetShowMask);
    $("#streetMaskImg").classList.toggle("hidden", !state.streetShowMask);
    $("#toggleStreetMaskBtn").textContent = state.streetShowMask ? "Xem ảnh kết quả" : "Xem mặt nạ HSV";
  });
  $("#streetResultImg").addEventListener("click", () =>
    openLightbox($("#streetResultImg").src, "Ảnh đường phố đã định vị & phân loại")
  );
  $("#streetMaskImg").addEventListener("click", () =>
    openLightbox($("#streetMaskImg").src, "Mặt nạ 3 màu HSV (Đỏ / Xanh lam / Vàng) sau Morphology")
  );

  // Dropzone & Upload
  const dz = $("#dropzone");
  const fi = $("#fileInput");
  dz.addEventListener("click", () => fi.click());
  dz.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fi.click();
    }
  });
  dz.addEventListener("dragover", (e) => {
    e.preventDefault();
    dz.classList.add("dragover");
  });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    const f = e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) selectUploadedFile(f);
  });
  fi.addEventListener("change", () => {
    if (fi.files && fi.files[0]) selectUploadedFile(fi.files[0]);
  });

  // View 1 Controls
  $("#optDenoise").addEventListener("change", triggerPredictIfReady);
  $("#optClahe").addEventListener("change", triggerPredictIfReady);
  $("#optGradcam").addEventListener("change", triggerPredictIfReady);
  $("#optThreshold").addEventListener("input", (e) => {
    $("#optThresholdVal").textContent = `${Math.round(Number(e.target.value) * 100)}%`;
  });
  $("#optThreshold").addEventListener("change", triggerPredictIfReady);

  // View 2 Compare Upload & Report Tabs
  $("#compareFileInput").addEventListener("change", (e) => {
    const f = e.target.files && e.target.files[0];
    if (f) runCompare({ file: f });
  });
  $$("#reportTabs .sub-tab").forEach((btn) =>
    btn.addEventListener("click", () => renderReportTab(btn.dataset.rtab))
  );

  // View 3 Camera Dashboard
  $$("#camSourceTabs .sub-tab").forEach((btn) =>
    btn.addEventListener("click", () => switchCameraSource(btn.dataset.csource))
  );
  $$("#camModelRow .cam-m-btn").forEach((btn) =>
    btn.addEventListener("click", () => {
      cam.model = btn.dataset.cmodel;
      syncCameraModelButtons();
      if (cam.source === "sim" && !cam.simPlaying && state.streetFrames.length > 0) {
        fetchAndRenderSimFrame(cam.simIndex, { useTracker: false, resetTracker: true });
      }
    })
  );
  $("#camThreshold").addEventListener("input", (e) => {
    $("#camThresholdVal").textContent = `${Math.round(Number(e.target.value) * 100)}%`;
  });
  $("#camThreshold").addEventListener("change", () => {
    if (cam.source === "sim" && !cam.simPlaying && state.streetFrames.length > 0) {
      fetchAndRenderSimFrame(cam.simIndex, { useTracker: false, resetTracker: true });
    }
  });
  $("#camOptMask").addEventListener("change", () => {
    if (cam.source === "sim" && !cam.simPlaying && state.streetFrames.length > 0) {
      fetchAndRenderSimFrame(cam.simIndex, { useTracker: false, resetTracker: false });
    }
  });
  $("#camOptGt").addEventListener("change", () => {
    if (cam.source === "sim" && !cam.simPlaying && state.streetFrames.length > 0) {
      fetchAndRenderSimFrame(cam.simIndex, { useTracker: false, resetTracker: false });
    }
  });
  $("#camMaskImg").addEventListener("click", () =>
    openLightbox($("#camMaskImg").src, "Mặt nạ 3 màu HSV trực tiếp")
  );

  // Sim playback controls
  $("#camSimPlayBtn").addEventListener("click", () => {
    if (state.streetFrames.length === 0) return;
    cam.simPlaying = !cam.simPlaying;
    updateSimPlayButton();
    if (cam.simPlaying) runSimPlaybackLoop();
  });
  $("#camSimPrevBtn").addEventListener("click", () => {
    cam.simPlaying = false;
    updateSimPlayButton();
    fetchAndRenderSimFrame(cam.simIndex - 1, { useTracker: false, resetTracker: true });
  });
  $("#camSimNextBtn").addEventListener("click", () => {
    cam.simPlaying = false;
    updateSimPlayButton();
    fetchAndRenderSimFrame(cam.simIndex + 1, { useTracker: false, resetTracker: true });
  });
  $("#camSimSlider").addEventListener("change", (e) => {
    cam.simPlaying = false;
    updateSimPlayButton();
    fetchAndRenderSimFrame(Number(e.target.value), { useTracker: false, resetTracker: true });
  });

  // Video upload controls
  $("#camVideoInput").addEventListener("change", (e) => {
    const f = e.target.files && e.target.files[0];
    if (f) handleVideoFileSelected(f);
  });
  $("#camVideoPlayBtn").addEventListener("click", startVideoStream);
  $("#camVideoStopBtn").addEventListener("click", stopVideoStream);

  // Live Webcam controls
  $("#camLiveStartBtn").addEventListener("click", startLiveWebcam);
  $("#camLiveStopBtn").addEventListener("click", stopLiveWebcam);

  // Clear Log
  $("#camClearLogBtn").addEventListener("click", () => {
    cam.logEntries = [];
    renderCamLog();
  });

  // Webcam Modal, Lightbox & Help (?)
  $("#openWebcamBtn").addEventListener("click", openWebcamModal);
  $("#closeWebcamBtn").addEventListener("click", closeWebcamModal);
  $("#cancelWebcamBtn").addEventListener("click", closeWebcamModal);
  $("#captureWebcamBtn").addEventListener("click", captureFromWebcam);
  $("#closeLightboxBtn").addEventListener("click", closeLightbox);
  $("#lightboxModal").addEventListener("click", (e) => {
    if (e.target.id === "lightboxModal") closeLightbox();
  });

  $("#openHelpBtn").addEventListener("click", () => openHelpModal("how"));
  $("#closeHelpBtn").addEventListener("click", closeHelpModal);
  $("#helpModal").addEventListener("click", (e) => {
    if (e.target.id === "helpModal") closeHelpModal();
  });
  $$(".help-tab").forEach((btn) =>
    btn.addEventListener("click", () => switchHelpTab(btn.dataset.htab))
  );
  $$(".help-dot").forEach((btn) => {
    btn.addEventListener("mouseenter", () => showFloatingTip(btn, btn.dataset.tip));
    btn.addEventListener("focus", () => showFloatingTip(btn, btn.dataset.tip));
    btn.addEventListener("mouseleave", hideFloatingTip);
    btn.addEventListener("blur", hideFloatingTip);
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      openHelpModal(btn.dataset.helpTab || "glossary");
    });
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeLightbox();
      closeWebcamModal();
      closeHelpModal();
      hideFloatingTip();
    }
  });

  initApp();
});
