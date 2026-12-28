// Plotly.js v4 chart renderers for Ampera (server-binned histogram for instant full-dataset rendering).

const BASE_FONT = {
  family: '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif',
  color: "#0F172A",
  size: 12,
};

const PLOT_CONFIG = {
  responsive: true,
  displayModeBar: "hover",
  modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"],
  displaylogo: false,
};

export function renderTierBar(containerId, tierCounts) {
  const el = document.getElementById(containerId);
  if (!el || !window.Plotly) return;

  const high = tierCounts?.High || 0;
  const med = tierCounts?.Medium || 0;
  const low = tierCounts?.Low || 0;

  const traces = [
    { name: `High (${high.toLocaleString()})`, x: [high], y: ["Meters"], type: "bar", orientation: "h", marker: { color: "#991B1B" }, hovertemplate: "High Priority: %{x:,}<extra></extra>" },
    { name: `Medium (${med.toLocaleString()})`, x: [med], y: ["Meters"], type: "bar", orientation: "h", marker: { color: "#D97706" }, hovertemplate: "Medium Priority: %{x:,}<extra></extra>" },
    { name: `Low (${low.toLocaleString()})`, x: [low], y: ["Meters"], type: "bar", orientation: "h", marker: { color: "#334155" }, hovertemplate: "Low Priority: %{x:,}<extra></extra>" },
  ];

  const layout = {
    barmode: "stack",
    font: BASE_FONT,
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    margin: { l: 6, r: 6, t: 4, b: 30 },
    xaxis: { showgrid: false, zeroline: false, showticklabels: false },
    yaxis: { showticklabels: false },
    legend: { orientation: "h", x: 0, y: -0.15 },
    showlegend: true,
  };

  window.Plotly.react(el, traces, layout, { responsive: true, displayModeBar: false });
}

export function renderRiskHistogram(containerId, histogram, threshold) {
  const el = document.getElementById(containerId);
  if (!el || !window.Plotly || !histogram) return;

  const centers = histogram.bin_centers || [];
  const barWidth = (histogram.bin_width || 0.04) * 0.96;

  const traces = [
    {
      name: "Not flagged",
      x: centers,
      y: histogram.normal || [],
      type: "bar",
      width: barWidth,
      marker: { color: "#334155", line: { color: "#FFFFFF", width: 0.5 } },
      opacity: 0.92,
      hovertemplate: "Score ~%{x:.2f}: %{y:,} meters<extra>Not flagged</extra>",
    },
    {
      name: "Flagged",
      x: centers,
      y: histogram.flagged || [],
      type: "bar",
      width: barWidth,
      marker: { color: "#C2410C", line: { color: "#FFFFFF", width: 0.5 } },
      opacity: 0.95,
      hovertemplate: "Score ~%{x:.2f}: %{y:,} meters<extra>Flagged</extra>",
    },
  ];

  const layout = {
    barmode: "stack",
    font: BASE_FONT,
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "#FFFFFF",
    margin: { l: 54, r: 16, t: 48, b: 44 },
    xaxis: { title: "Predicted Risk Score", range: [0, 1], gridcolor: "#F1F5F9" },
    yaxis: { title: "Meters", gridcolor: "#E2E8F0", zeroline: false },
    legend: { orientation: "h", y: 1.2, x: 1, xanchor: "right" },
    shapes: [
      {
        type: "line",
        x0: threshold,
        x1: threshold,
        y0: 0,
        y1: 1,
        yref: "paper",
        line: { color: "#0F172A", width: 2, dash: "dash" },
      },
    ],
    annotations: [
      {
        x: threshold,
        y: 1.02,
        yref: "paper",
        text: `Cutoff ${threshold.toFixed(2)}`,
        showarrow: false,
        font: { size: 11, color: "#0F172A" },
        xanchor: threshold > 0.78 ? "right" : "left",
      },
    ],
  };

  window.Plotly.react(el, traces, layout, PLOT_CONFIG);
}

export function renderFleetCurve(containerId, fleetCurve) {
  const el = document.getElementById(containerId);
  if (!el || !window.Plotly || !fleetCurve) return;

  const trace = {
    x: fleetCurve.dates,
    y: fleetCurve.mean_kwh,
    type: "scatter",
    mode: "lines",
    name: "Fleet Mean",
    line: { color: "#1E3A5F", width: 2 },
    fill: "tozeroy",
    fillcolor: "rgba(30, 58, 95, 0.07)",
    connectgaps: false,
    hovertemplate: "%{y:.2f} kWh<extra>Fleet Mean</extra>",
  };

  const layout = {
    font: BASE_FONT,
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "#FFFFFF",
    margin: { l: 54, r: 16, t: 24, b: 40 },
    hovermode: "x unified",
    xaxis: { gridcolor: "#F1F5F9", automargin: true },
    yaxis: { title: "Mean kWh", gridcolor: "#E2E8F0", zeroline: false },
  };

  window.Plotly.react(el, [trace], layout, PLOT_CONFIG);
}

export function renderMeterComparison(containerId, detail) {
  const el = document.getElementById(containerId);
  if (!el || !window.Plotly || !detail) return;

  const traces = [
    {
      name: `Meter ${detail.consumer_id}`,
      x: detail.dates,
      y: detail.meter_kwh,
      type: "scatter",
      mode: "lines",
      line: { color: "#C2410C", width: 2.2 },
      connectgaps: false,
      hovertemplate: "%{y:.2f} kWh<extra>Selected Meter</extra>",
    },
    {
      name: "Fleet Median",
      x: detail.dates,
      y: detail.fleet_median_kwh,
      type: "scatter",
      mode: "lines",
      line: { color: "#64748B", width: 1.8, dash: "dot" },
      connectgaps: false,
      hovertemplate: "%{y:.2f} kWh<extra>Fleet Median</extra>",
    },
  ];

  const layout = {
    font: BASE_FONT,
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "#FFFFFF",
    margin: { l: 56, r: 16, t: 34, b: 42 },
    hovermode: "x unified",
    xaxis: { gridcolor: "#F1F5F9", automargin: true },
    yaxis: { title: "Daily kWh", gridcolor: "#E2E8F0", zeroline: false },
    legend: { orientation: "h", y: 1.14, x: 1, xanchor: "right" },
  };

  window.Plotly.react(el, traces, layout, PLOT_CONFIG);
}
