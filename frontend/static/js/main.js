import {
  exportCsvUrl,
  fetchMeterDetail,
  fetchMetersPage,
  fetchModelInfo,
  rethresholdCurrent,
  saveCase,
  scoreDemo,
  scoreUpload,
} from "./api.js";
import {
  renderFleetCurve,
  renderMeterComparison,
  renderRiskHistogram,
  renderTierBar,
} from "./charts.js";

const PAGE_SIZE = 25;

const state = {
  modelInfo: null,
  summary: null,
  dropdownMeters: [],
  activeMeterId: null,
  activeTab: "overview",
  sortCol: "risk_score",
  sortDir: "desc",
  page: 1,
  totalPages: 1,
  isBusy: false,
  thresholdTimer: null,
  searchTimer: null,
  queueAbort: null,
};

const el = (id) => document.getElementById(id);

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function showToast(msg, variant = "info") {
  const toast = document.createElement("div");
  toast.className = `toast ${variant === "error" ? "toast-error" : variant === "ok" ? "toast-ok" : ""}`;
  toast.textContent = msg;
  el("toastStack").appendChild(toast);
  setTimeout(() => toast.remove(), 4200);
}

function setLoading(isLoading, text = "Scoring smart meters…") {
  state.isBusy = isLoading;
  el("loadingText").textContent = text;
  el("loadingOverlay").classList.toggle("hidden", !isLoading);
  el("csvInput").disabled = isLoading;
}

function fmtNum(v, decimals = 2) {
  return v !== null && v !== undefined && Number.isFinite(Number(v))
    ? Number(v).toFixed(decimals)
    : "—";
}

function fmtSigned(v, decimals = 1, suffix = "%") {
  if (v === null || v === undefined || !Number.isFinite(Number(v))) return "—";
  const n = Number(v);
  return `${n >= 0 ? "+" : ""}${n.toFixed(decimals)}${suffix}`;
}

function riskBadgeHtml(tier, score = null) {
  const cls = tier === "High" ? "badge-high" : tier === "Medium" ? "badge-medium" : "badge-low";
  const label = score !== null ? `${tier} Risk · ${Number(score).toFixed(3)}` : tier;
  return `<span class="badge ${cls}">${escapeHtml(label)}</span>`;
}

function caseBadgeHtml(caseObj) {
  if (!caseObj || !caseObj.status) return `<span class="badge badge-neutral">Pending</span>`;
  const st = caseObj.status;
  const cls =
    st === "Field Verified - Theft"
      ? "badge-high"
      : st === "False Alarm"
        ? "badge-ok"
        : st === "Faulty Meter"
          ? "badge-medium"
          : "badge-neutral";
  return `<span class="badge ${cls}">${escapeHtml(st)}</span>`;
}

function formatDuration(timingsMs) {
  if (!timingsMs || !Number.isFinite(timingsMs.total)) return "";
  return timingsMs.total >= 1000
    ? ` in ${(timingsMs.total / 1000).toFixed(1)}s`
    : ` in ${timingsMs.total}ms`;
}

/* ------------------------------------------------------------------ */
/* Tabs                                                               */
/* ------------------------------------------------------------------ */
function switchTab(tabName) {
  state.activeTab = tabName;
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    const active = btn.dataset.tab === tabName;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `tab-${tabName}`);
  });
  if (window.Plotly) {
    document.querySelectorAll(`#tab-${tabName} .js-plotly-plot`).forEach((node) => {
      window.Plotly.Plots.resize(node);
    });
  }
}

/* ------------------------------------------------------------------ */
/* Render Model Info & Benchmark Modal                                */
/* ------------------------------------------------------------------ */
function renderModelInfo(info) {
  state.modelInfo = info;
  el("modelName").textContent = info.model_name || "HistGradientBoosting";
  el("modelMeta").textContent = `${info.dataset_file || "SGCC"} · ${info.training_date_range || "N/A"}`;

  const m = info.metrics || {};
  el("miniMetrics").innerHTML = `
    <div class="mini-metric"><span>PR-AUC</span><strong>${fmtNum(m.test_pr_auc, 3)}</strong></div>
    <div class="mini-metric"><span>ROC-AUC</span><strong>${fmtNum(m.test_roc_auc, 3)}</strong></div>
    <div class="mini-metric"><span>Test F1</span><strong>${fmtNum(m.test_f1, 3)}</strong></div>
    <div class="mini-metric"><span>Top-5% Lift</span><strong>${m.top_5pct_lift ? Number(m.top_5pct_lift).toFixed(1) + "x" : "—"}</strong></div>
  `;

  const defThr = Number(info.default_threshold || 0.7);
  el("thresholdSlider").value = defThr.toFixed(2);
  el("thresholdValue").textContent = defThr.toFixed(2);

  const rows = info.benchmark || [];
  const thead = el("benchmarkTable").querySelector("thead");
  const tbody = el("benchmarkTable").querySelector("tbody");
  if (!rows.length) {
    thead.innerHTML = "";
    tbody.innerHTML = `<tr><td class="empty-cell">model_comparison.csv not available.</td></tr>`;
    return;
  }
  const cols = Object.keys(rows[0]);
  thead.innerHTML = `<tr>${cols.map((c) => `<th>${escapeHtml(c.replace(/_/g, " "))}</th>`).join("")}</tr>`;
  tbody.innerHTML = rows
    .map((r) => {
      const cells = cols.map((c) => {
        const val = r[c];
        const txt = typeof val === "number" ? (c.includes("threshold") ? val.toFixed(2) : val.toFixed(4)) : String(val ?? "—");
        const isNum = typeof val === "number";
        return `<td class="${isNum ? "num-col" : ""}">${escapeHtml(txt)}</td>`;
      });
      return `<tr>${cells.join("")}</tr>`;
    })
    .join("");
}

/* ------------------------------------------------------------------ */
/* Ground-Truth Evaluation                                            */
/* ------------------------------------------------------------------ */
function renderGroundTruth(gt) {
  const drawer = el("evalDrawer");
  if (!gt) {
    drawer.classList.add("hidden");
    return;
  }
  drawer.classList.remove("hidden");
  el("evalMetrics").innerHTML = `
    <div class="eval-chip"><span>Precision</span><strong>${fmtNum(gt.precision, 3)}</strong></div>
    <div class="eval-chip"><span>Recall</span><strong>${fmtNum(gt.recall, 3)}</strong></div>
    <div class="eval-chip"><span>F1-Score</span><strong>${fmtNum(gt.f1, 3)}</strong></div>
    <div class="eval-chip"><span>PR-AUC</span><strong>${gt.pr_auc !== null ? fmtNum(gt.pr_auc, 3) : "—"}</strong></div>
    <div class="eval-chip"><span>Prevalence</span><strong>${gt.positive_count.toLocaleString()}/${gt.total_count.toLocaleString()}</strong></div>
  `;
  const cm = gt.confusion_matrix;
  el("confusionMatrix").innerHTML = `
    <table class="cm-table">
      <thead><tr><th></th><th>Pred 0 (Normal)</th><th>Pred 1 (Flagged)</th></tr></thead>
      <tbody>
        <tr><th>Actual 0</th><td>${cm.tn.toLocaleString()}</td><td>${cm.fp.toLocaleString()}</td></tr>
        <tr><th>Actual 1</th><td>${cm.fn.toLocaleString()}</td><td>${cm.tp.toLocaleString()}</td></tr>
      </tbody>
    </table>
  `;
}

/* ------------------------------------------------------------------ */
/* Dropdown Helper (keeps <=500 options so Chrome stays instant)      */
/* ------------------------------------------------------------------ */
function populateMeterSelect(items, totalCount, selectedId = null) {
  const select = el("meterSelect");
  const label = document.querySelector('label[for="meterSelect"]');
  const limit = state.summary?.dropdown_limit || 500;
  if (label) {
    label.textContent =
      totalCount > limit
        ? `Select Meter (top ${limit} highest-risk shown — search all ${totalCount.toLocaleString()} in Review Queue)`
        : "Select Meter (highest risk first)";
  }

  const opts = items.map(
    (m) =>
      `<option value="${escapeHtml(m.consumer_id)}">${escapeHtml(m.consumer_id)} (${Number(m.risk_score).toFixed(3)} · ${escapeHtml(m.risk_tier)})</option>`
  );
  select.innerHTML = opts.join("");

  if (selectedId && !items.some((m) => m.consumer_id === selectedId)) {
    const extra = document.createElement("option");
    extra.value = selectedId;
    extra.textContent = `${selectedId} (selected from queue)`;
    select.prepend(extra);
  }
  if (selectedId) select.value = selectedId;
}

/* ------------------------------------------------------------------ */
/* Apply Compact Summary Payload                                      */
/* ------------------------------------------------------------------ */
async function applySummary(payload, preserveMeter = false) {
  el("emptyState")?.classList.add("hidden");
  el("dashboardContent")?.classList.remove("hidden");
  state.summary = payload;
  state.dropdownMeters = payload.dropdown_meters || [];
  if (!preserveMeter) state.page = 1;

  const timingNote = payload.timings_ms ? ` · scored${formatDuration(payload.timings_ms)}` : "";
  el("activeSourceLabel").textContent =
    `Active file: ${payload.source_name} · ${payload.num_days.toLocaleString()} daily readings per meter${timingNote}`;
  el("dateSpanBadge").textContent = payload.date_span || "—";
  el("kpiTotal").textContent = payload.kpis.total.toLocaleString();
  el("kpiFlagged").textContent = payload.kpis.flagged.toLocaleString();
  el("kpiHigh").textContent = payload.kpis.high_risk.toLocaleString();
  el("kpiRate").textContent = `${payload.kpis.flagged_rate.toFixed(1)}%`;
  el("queueTabCount").textContent = payload.kpis.flagged.toLocaleString();

  el("exportFlaggedTop").disabled = payload.kpis.flagged === 0;
  el("exportFlaggedBtn").disabled = payload.kpis.flagged === 0;
  el("exportAllBtn").disabled = payload.kpis.total === 0;

  renderGroundTruth(payload.ground_truth);

  const tc = payload.tier_counts || {};
  el("tierSummaryText").textContent =
    `High: ${(tc.High || 0).toLocaleString()} · Medium: ${(tc.Medium || 0).toLocaleString()} · Low: ${(tc.Low || 0).toLocaleString()}`;
  renderTierBar("tierBar", tc);
  renderRiskHistogram("riskHistogram", payload.histogram, payload.threshold);
  renderFleetCurve("fleetCurve", payload.fleet_curve);

  // Meter Inspector dropdown capped at top 500
  const chosen =
    preserveMeter && state.activeMeterId
      ? state.activeMeterId
      : state.dropdownMeters[0]?.consumer_id || null;
  populateMeterSelect(state.dropdownMeters, payload.kpis.total, chosen);

  await Promise.all([
    chosen ? loadMeterInspector(chosen) : Promise.resolve(),
    loadQueuePage(),
  ]);
}

/* ------------------------------------------------------------------ */
/* Meter Inspector                                                    */
/* ------------------------------------------------------------------ */
async function loadMeterInspector(consumerId) {
  if (!consumerId) return;
  state.activeMeterId = consumerId;

  // Ensure the dropdown displays the selected meter even if outside top 500
  const select = el("meterSelect");
  if (!Array.from(select.options).some((opt) => opt.value === consumerId)) {
    const extra = document.createElement("option");
    extra.value = consumerId;
    extra.textContent = `${consumerId} (selected from queue)`;
    select.prepend(extra);
  }
  select.value = consumerId;

  try {
    const smooth = el("smoothToggle").checked;
    const detail = await fetchMeterDetail(consumerId, smooth);
    const s = detail.summary || {};

    el("inspMeterId").textContent = detail.consumer_id;
    el("inspTierBadge").innerHTML = riskBadgeHtml(s.risk_tier || "Low", s.risk_score);

    const signalsText = String(s.key_indicators || "No strong standalone anomalies");
    const pills = signalsText.split(";").map((t) => t.trim()).filter(Boolean);
    el("inspSignals").innerHTML = pills.map((p) => `<span class="signal-pill">${escapeHtml(p)}</span>`).join("");

    el("statMean").textContent = fmtNum(s.mean_kwh, 2);
    el("statMedian").textContent = fmtNum(s.median_kwh, 2);
    el("statZero").textContent = s.zero_day_pct !== null ? `${Number(s.zero_day_pct).toFixed(1)}%` : "—";
    el("statShift").textContent = fmtSigned(s.half_change_pct, 1, "%");
    el("statMissing").textContent = `${detail.missing_pct.toFixed(1)}%`;

    renderMeterComparison("meterCurve", detail);

    const c = detail.case;
    el("caseStatus").value = c?.status || "Pending Review";
    el("caseNotes").value = c?.notes || "";
    el("caseUpdatedAt").textContent = c?.updated_at
      ? `Last saved: ${c.updated_at.replace("T", " ")} UTC`
      : "Stored locally in SQLite (ampera_cases.db)";
  } catch (err) {
    showToast(`Could not load meter details: ${err.message}`, "error");
  }
}

/* ------------------------------------------------------------------ */
/* Review Queue: Server-Side Filter, Sort, Paginate                   */
/* ------------------------------------------------------------------ */
async function loadQueuePage() {
  if (!state.summary) return;

  if (state.queueAbort) state.queueAbort.abort();
  const controller = new AbortController();
  state.queueAbort = controller;

  const params = {
    page: state.page,
    pageSize: PAGE_SIZE,
    search: el("queueSearch").value.trim(),
    scope: el("queueScope").value,
    tier: el("queueTier").value,
    sortBy: state.sortCol,
    sortDir: state.sortDir,
  };

  try {
    const res = await fetchMetersPage(params, controller.signal);
    state.page = res.page;
    state.totalPages = res.total_pages;
    renderQueueRows(res.items, res.total, res.page, res.page_size, res.total_pages);
  } catch (err) {
    if (err.name === "AbortError") return;
    showToast(`Failed to load review queue: ${err.message}`, "error");
  }
}

function renderQueueRows(rows, total, page, pageSize, totalPages) {
  const tbody = el("queueBody");
  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="10" class="empty-cell">No meters match the current filters and threshold.</td></tr>`;
    el("pageInfo").textContent = "0 matching meters";
    el("prevPageBtn").disabled = true;
    el("nextPageBtn").disabled = true;
    return;
  }

  const start = (page - 1) * pageSize;
  tbody.innerHTML = rows
    .map((m) => {
      const score = Number(m.risk_score || 0);
      const pct = Math.max(0, Math.min(100, score * 100));
      const fillCol = score >= 0.7 ? "#991B1B" : score >= 0.45 ? "#D97706" : "#334155";
      const revCls = m.review_status === "Review recommended" ? "badge-alert" : "badge-neutral";
      return `
        <tr>
          <td class="mono-id">${escapeHtml(m.consumer_id)}</td>
          <td class="risk-bar-cell">
            <div class="risk-bar-wrap">
              <div class="risk-track"><div class="risk-fill" style="width:${pct.toFixed(1)}%;background:${fillCol};"></div></div>
              <span class="risk-num">${score.toFixed(3)}</span>
            </div>
          </td>
          <td>${riskBadgeHtml(m.risk_tier)}</td>
          <td><span class="badge ${revCls}">${escapeHtml(m.review_status)}</span></td>
          <td class="signals-cell">${escapeHtml(m.key_indicators)}</td>
          <td class="num-col">${fmtNum(m.mean_kwh, 2)}</td>
          <td class="num-col">${m.zero_day_pct !== null ? Number(m.zero_day_pct).toFixed(1) + "%" : "—"}</td>
          <td class="num-col">${fmtSigned(m.half_change_pct, 1, "%")}</td>
          <td>${caseBadgeHtml(m.case)}</td>
          <td><button type="button" class="btn btn-ghost btn-sm inspect-btn" data-id="${escapeHtml(m.consumer_id)}">Inspect</button></td>
        </tr>
      `;
    })
    .join("");

  tbody.querySelectorAll(".inspect-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      switchTab("inspector");
      await loadMeterInspector(btn.dataset.id);
    });
  });

  el("pageInfo").textContent =
    `Showing ${(start + 1).toLocaleString()}–${(start + rows.length).toLocaleString()} of ${total.toLocaleString()} meters (Page ${page}/${totalPages})`;
  el("prevPageBtn").disabled = page <= 1;
  el("nextPageBtn").disabled = page >= totalPages;

  document.querySelectorAll("#queueTable thead th[data-sort]").forEach((th) => {
    th.classList.remove("sorted-asc", "sorted-desc");
    if (th.dataset.sort === state.sortCol) {
      th.classList.add(state.sortDir === "asc" ? "sorted-asc" : "sorted-desc");
    }
  });
}

/* ------------------------------------------------------------------ */
/* Actions                                                            */
/* ------------------------------------------------------------------ */
async function handleLoadDemo() {
  if (state.isBusy) return;
  const thr = Number(el("thresholdSlider").value);
  setLoading(true, "Scoring held-out SGCC sample (300 meters)…");
  try {
    const payload = await scoreDemo(thr);
    el("dropTitle").textContent = "Upload Smart-Meter CSV";
    await applySummary(payload, false);
    showToast(`Scored ${payload.kpis.total.toLocaleString()} meters${formatDuration(payload.timings_ms)}.`, "ok");
  } catch (err) {
    showToast(err.message, "error");
  } finally {
    setLoading(false);
  }
}

async function handleFileUpload(file) {
  if (!file || state.isBusy) return;
  const thr = Number(el("thresholdSlider").value);
  const sizeMb = (file.size / (1024 * 1024)).toFixed(1);
  setLoading(true, `Uploading & scoring ${file.name} (${sizeMb} MB)…`);
  try {
    const payload = await scoreUpload(file, thr);
    el("dropTitle").textContent = file.name;
    await applySummary(payload, false);
    showToast(
      `Scored ${payload.kpis.total.toLocaleString()} meters from ${file.name}${formatDuration(payload.timings_ms)}.`,
      "ok"
    );
  } catch (err) {
    showToast(err.message, "error");
  } finally {
    el("csvInput").value = "";
    setLoading(false);
  }
}

async function handleRethreshold(thr) {
  if (!state.summary || state.isBusy) return;
  try {
    const payload = await rethresholdCurrent(thr);
    await applySummary(payload, true);
  } catch (err) {
    showToast(`Threshold update failed: ${err.message}`, "error");
  }
}

function downloadCsv(scope) {
  window.location.href = exportCsvUrl(scope);
}

/* ------------------------------------------------------------------ */
/* Bootstrap & Events                                                 */
/* ------------------------------------------------------------------ */
function wireEvents() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  // Instant server-cached threshold update
  el("thresholdSlider").addEventListener("input", (e) => {
    const val = Number(e.target.value);
    el("thresholdValue").textContent = val.toFixed(2);
    clearTimeout(state.thresholdTimer);
    state.thresholdTimer = setTimeout(() => handleRethreshold(val), 120);
  });

  const dropzone = el("dropzone");
  const csvInput = el("csvInput");
  el("emptyUploadBtn")?.addEventListener("click", () => {
    if (!state.isBusy) csvInput.click();
  });
  dropzone.addEventListener("click", () => {
    if (!state.isBusy) csvInput.click();
  });
  dropzone.addEventListener("keydown", (e) => {
    if (!state.isBusy && (e.key === "Enter" || e.key === " ")) {
      e.preventDefault();
      csvInput.click();
    }
  });
  csvInput.addEventListener("change", (e) => handleFileUpload(e.target.files?.[0]));
  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      if (!state.isBusy) dropzone.classList.add("drag-over");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.remove("drag-over");
    });
  });
  dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) handleFileUpload(file);
  });

  el("meterSelect").addEventListener("change", (e) => loadMeterInspector(e.target.value));
  el("smoothToggle").addEventListener("change", () => {
    if (state.activeMeterId) loadMeterInspector(state.activeMeterId);
  });
  el("printReportBtn").addEventListener("click", () => window.print());

  el("caseForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.activeMeterId) return;
    const status = el("caseStatus").value;
    const notes = el("caseNotes").value.trim();
    el("saveCaseBtn").disabled = true;
    try {
      const saved = await saveCase(state.activeMeterId, status, notes);
      el("caseUpdatedAt").textContent = `Last saved: ${saved.updated_at.replace("T", " ")} UTC`;
      showToast(`Case log updated for ${state.activeMeterId}.`, "ok");
      await loadQueuePage();
    } catch (err) {
      showToast(`Save failed: ${err.message}`, "error");
    } finally {
      el("saveCaseBtn").disabled = false;
    }
  });

  // Debounced server-side queue search
  el("queueSearch").addEventListener("input", () => {
    clearTimeout(state.searchTimer);
    state.searchTimer = setTimeout(() => {
      state.page = 1;
      loadQueuePage();
    }, 200);
  });
  ["queueScope", "queueTier"].forEach((id) => {
    el(id).addEventListener("change", () => {
      state.page = 1;
      loadQueuePage();
    });
  });

  document.querySelectorAll("#queueTable thead th[data-sort]").forEach((th) => {
    th.addEventListener("click", () => {
      const col = th.dataset.sort;
      if (state.sortCol === col) {
        state.sortDir = state.sortDir === "asc" ? "desc" : "asc";
      } else {
        state.sortCol = col;
        state.sortDir = col === "consumer_id" ? "asc" : "desc";
      }
      state.page = 1;
      loadQueuePage();
    });
  });

  el("prevPageBtn").addEventListener("click", () => {
    if (state.page > 1) {
      state.page -= 1;
      loadQueuePage();
    }
  });
  el("nextPageBtn").addEventListener("click", () => {
    if (state.page < state.totalPages) {
      state.page += 1;
      loadQueuePage();
    }
  });

  el("exportFlaggedTop").addEventListener("click", () => downloadCsv("flagged"));
  el("exportFlaggedBtn").addEventListener("click", () => downloadCsv("flagged"));
  el("exportAllBtn").addEventListener("click", () => downloadCsv("all"));

  el("openBenchmarkBtn").addEventListener("click", () => el("benchmarkModal").classList.remove("hidden"));
  el("closeBenchmarkBtn").addEventListener("click", () => el("benchmarkModal").classList.add("hidden"));
  el("benchmarkModal").addEventListener("click", (e) => {
    if (e.target === el("benchmarkModal")) el("benchmarkModal").classList.add("hidden");
  });
}

async function init() {
  wireEvents();
  try {
    const info = await fetchModelInfo();
    renderModelInfo(info);
  } catch (err) {
    el("modelName").textContent = "Unavailable";
    showToast(`Failed to connect to Ampera API: ${err.message}`, "error");
  }
}

init();
