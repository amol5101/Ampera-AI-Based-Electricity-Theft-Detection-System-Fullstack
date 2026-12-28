// Clean API client module for Ampera FastAPI endpoints.

async function request(url, options = {}) {
  const res = await fetch(url, options);
  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (body && body.detail) {
        message = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
      }
    } catch {
      // Fallback to HTTP status message
    }
    throw new Error(message);
  }
  return res.json();
}

export function fetchModelInfo() {
  return request("/api/model-info");
}

export function scoreDemo(threshold) {
  const qs = new URLSearchParams({ threshold: String(threshold) });
  return request(`/api/score/demo?${qs}`, { method: "POST" });
}

export function scoreUpload(file, threshold) {
  const form = new FormData();
  form.append("file", file);
  form.append("threshold", String(threshold));
  return request("/api/score/upload", { method: "POST", body: form });
}

export function rethresholdCurrent(threshold) {
  const qs = new URLSearchParams({ threshold: String(threshold) });
  return request(`/api/score/rethreshold?${qs}`, { method: "POST" });
}

export function fetchMetersPage(params, signal) {
  const qs = new URLSearchParams({
    page: String(params.page || 1),
    page_size: String(params.pageSize || 25),
    search: params.search || "",
    scope: params.scope || "flagged",
    tier: params.tier || "all",
    sort_by: params.sortBy || "risk_score",
    sort_dir: params.sortDir || "desc",
  });
  return request(`/api/meters?${qs}`, { signal });
}

export function fetchMeterDetail(consumerId, smooth = true) {
  const qs = new URLSearchParams({ smooth: smooth ? "true" : "false" });
  return request(`/api/meter/${encodeURIComponent(consumerId)}?${qs}`);
}

export function saveCase(consumerId, status, notes) {
  return request(`/api/cases/${encodeURIComponent(consumerId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ status, notes }),
  });
}

export function exportCsvUrl(scope = "flagged") {
  return `/api/export/csv?scope=${encodeURIComponent(scope)}`;
}
