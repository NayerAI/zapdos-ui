/* Zapdos frontend — single-page dashboard for instruction-leakage analysis. */
"use strict";

// Validated categorical palette (dark-surface steps), fixed order, never cycled
// until exhausted. Order: blue, aqua, yellow, violet, red, magenta, orange, green.
const CAT = ["#3987e5", "#199e70", "#c98500", "#9085e9", "#e66767",
             "#d55181", "#d95926", "#008300", "#6da7ec", "#f5d90a",
             "#7bd0a8", "#e0a0c0"];
const ACCENT = "#f5d90a";
const HEATSCALE = "Viridis";

const PLOT_FONT = { color: "#c3c2b7", family: "-apple-system, Segoe UI, sans-serif", size: 12 };
const AXIS = { gridcolor: "#2a2a28", zerolinecolor: "#34332f", linecolor: "#34332f",
               tickfont: PLOT_FONT, titlefont: { ...PLOT_FONT, size: 12 } };
const CONFIG = { responsive: true, displayModeBar: false };

function baseLayout(extra = {}) {
  return Object.assign({
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    font: PLOT_FONT, margin: { l: 54, r: 18, t: 12, b: 44 },
    xaxis: { ...AXIS }, yaxis: { ...AXIS },
    legend: { font: PLOT_FONT, orientation: "h", y: -0.2 },
    hovermode: "closest",
  }, extra);
}

function colorFor(i) { return CAT[i % CAT.length]; }

// --------------------------------------------------------------------------
// tiny helpers
// --------------------------------------------------------------------------
const $ = (sel, el = document) => el.querySelector(sel);
const $$ = (sel, el = document) => [...el.querySelectorAll(sel)];
const el = (tag, cls, html) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (html !== undefined) n.innerHTML = html;
  return n;
};
const esc = (s) => String(s).replace(/[&<>"]/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    let msg = res.statusText;
    try { msg = (await res.json()).detail || msg; } catch (_) {}
    throw new Error(msg);
  }
  return res.status === 204 ? null : res.json();
}
const jpost = (path, body) => api(path, {
  method: "POST", headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

let toastTimer;
function toast(msg, kind = "") {
  const t = $("#toast");
  t.textContent = msg; t.className = "toast " + kind; t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.hidden = true), 3200);
}
const fmt = (n) => (n == null ? "–" : Number(n).toLocaleString());

// --------------------------------------------------------------------------
// state
// --------------------------------------------------------------------------
const state = { uploads: [], current: null, results: null, meta: null, waveletOpts: null };

// --------------------------------------------------------------------------
// upload list + polling
// --------------------------------------------------------------------------
async function refreshUploads() {
  try {
    state.uploads = await api("/api/uploads");
  } catch (e) { return; }
  renderUploadList();
  const anyBusy = state.uploads.some((u) => u.status === "pending" || u.status === "running");
  // If the selected upload just finished, reload its workspace.
  if (state.current) {
    const cur = state.uploads.find((u) => u.id === state.current);
    if (cur && cur.status === "done" && (!state.results)) selectUpload(state.current, true);
    if (cur && cur.status !== "done") updateStatusBanner(cur);
  }
  return anyBusy;
}

function renderUploadList() {
  const list = $("#uploadList");
  list.innerHTML = "";
  if (!state.uploads.length) {
    list.appendChild(el("div", "empty-note", "No uploads yet."));
    return;
  }
  for (const u of state.uploads) {
    const item = el("div", "upload-item" + (u.id === state.current ? " active" : ""));
    const ops = u.summary?.operators?.length ?? u.num_operators ?? "–";
    item.innerHTML = `
      <div class="ui-name">${esc(u.name)}</div>
      <div class="ui-meta">
        <span class="pill ${u.status}">${u.status}</span>
        <span>${fmt(u.num_npz)} files</span>
        <span>${ops} ops</span>
        ${u.comment_count ? `<span>💬 ${u.comment_count}</span>` : ""}
      </div>`;
    item.onclick = () => selectUpload(u.id);
    list.appendChild(item);
  }
}

// --------------------------------------------------------------------------
// upload handling
// --------------------------------------------------------------------------
function wireUpload() {
  const input = $("#fileInput"), dz = $("#dropzone");
  input.onchange = () => { if (input.files[0]) doUpload(input.files[0]); input.value = ""; };
  ["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => {
    e.preventDefault(); dz.classList.add("drag");
  }));
  ["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => {
    e.preventDefault(); dz.classList.remove("drag");
  }));
  dz.addEventListener("drop", (e) => {
    const f = e.dataTransfer.files[0];
    if (f && f.name.endsWith(".zip")) doUpload(f);
    else toast("Please drop a .zip file", "err");
  });
}

async function doUpload(file) {
  const fd = new FormData();
  fd.append("file", file);
  fd.append("name", file.name.replace(/\.zip$/i, ""));
  toast(`Uploading ${file.name}…`);
  try {
    const u = await api("/api/uploads", { method: "POST", body: fd });
    toast("Upload received — analysing…", "ok");
    await refreshUploads();
    selectUpload(u.id);
    startPolling();
  } catch (e) { toast("Upload failed: " + e.message, "err"); }
}

let pollTimer;
function startPolling() {
  clearInterval(pollTimer);
  pollTimer = setInterval(async () => {
    const busy = await refreshUploads();
    if (!busy) clearInterval(pollTimer);
  }, 1500);
}

// --------------------------------------------------------------------------
// select + status
// --------------------------------------------------------------------------
async function selectUpload(id, keepTab = false) {
  state.current = id;
  state.results = null; state.meta = null;
  renderUploadList();
  $("#empty").hidden = true;
  $("#workspace").hidden = false;
  const u = state.uploads.find((x) => x.id === id) || await api(`/api/uploads/${id}`);
  $("#ws-title").textContent = u.name;
  $("#ws-sub").textContent = `id ${u.id} · created ${new Date(u.created_at).toLocaleString()}`;
  if (!keepTab) switchTab("overview");
  updateStatusBanner(u);
  loadComments();
  if (u.status === "done") {
    try {
      state.results = await api(`/api/uploads/${id}/results`);
      state.meta = await api(`/api/uploads/${id}/explorer/meta`);
      renderOverview();
      renderLeakage();
      buildExplorerControls();
      buildWaveletControls();
    } catch (e) { toast("Could not load results: " + e.message, "err"); }
  } else {
    startPolling();
  }
}

function updateStatusBanner(u) {
  const b = $("#statusBanner");
  if (u.status === "done") { b.hidden = true; return; }
  b.hidden = false;
  if (u.status === "error") {
    b.className = "status-banner";
    b.innerHTML = `<span style="color:var(--danger)">✕</span>
      <div><b>Analysis failed.</b><br><span style="color:var(--text-3);font-size:12px">${esc((u.error||"").split("\n")[0])}</span></div>`;
    return;
  }
  const pct = Math.round((u.progress || 0) * 100);
  b.innerHTML = `<div class="spinner"></div>
     <div style="min-width:120px">${esc(u.stage || u.status)}</div>
     <div class="progress"><span style="width:${pct}%"></span></div>
     <div style="color:var(--text-3)">${pct}%</div>`;
}

// --------------------------------------------------------------------------
// tabs
// --------------------------------------------------------------------------
function wireTabs() {
  $$("#tabs .tab").forEach((t) => (t.onclick = () => switchTab(t.dataset.tab)));
}
function switchTab(name) {
  $$("#tabs .tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === name));
  $$(".tab-panel").forEach((p) => (p.hidden = p.dataset.panel !== name));
  // Plotly needs a resize nudge when a hidden panel becomes visible.
  setTimeout(() => window.dispatchEvent(new Event("resize")), 30);
}

// --------------------------------------------------------------------------
// OVERVIEW
// --------------------------------------------------------------------------
function renderOverview() {
  const r = state.results;
  const cards = $("#statCards");
  const atk = r.template_attack || {};
  const tiles = [
    ["Peak NICV", r.peak_nicv.toFixed(3), `sample ${r.peak_sample} / ${r.n_points}`],
    ["Operators", r.operators.length, `${fmt(r.total_instructions)} instructions`],
    ["npz files", fmt(r.num_npz), r.num_skipped ? `${r.num_skipped} skipped` : "all used"],
    ["Attack accuracy", atk.available ? (atk.accuracy * 100).toFixed(1) + "%" : "–",
      atk.available ? `baseline ${(atk.baseline * 100).toFixed(1)}%` : ""],
  ];
  cards.innerHTML = "";
  for (const [lbl, val, sub] of tiles) {
    cards.appendChild(el("div", "stat",
      `<div class="val">${val}</div><div class="lbl">${lbl}</div><div class="sub">${sub}</div>`));
  }

  // operator distribution bar
  const counts = r.operator_counts;
  const ops = Object.keys(counts);
  Plotly.react("opDistChart", [{
    type: "bar", x: ops, y: ops.map((o) => counts[o]),
    marker: { color: ops.map((_, i) => colorFor(i)) },
    hovertemplate: "%{x}: %{y} instructions<extra></extra>",
  }], baseLayout({ yaxis: { ...AXIS, title: "count" } }), CONFIG);

  // interpretation
  const p = r.params || {};
  $("#interpretation").innerHTML = `
    <div class="kv"><span class="k">Trace → instruction layout</span><span><code>${esc(r.layout || "?")}</code></span></div>
    <div class="kv"><span class="k">NICV window per instruction</span><span>${r.n_points} samples (resampled, for NICV pooling)</span></div>
    <div class="kv"><span class="k">Explorer trace resolution</span><span>${fmt(p.explorer_resolution)} samples (full recording, native)</span></div>
    <div class="kv"><span class="k">Files used / skipped</span><span>${fmt(r.num_npz)} / ${fmt(r.num_skipped)}</span></div>
    <div class="kv"><span class="k">Operator classes</span><span>${r.operators.map(esc).join(", ")}</span></div>`;
}

// --------------------------------------------------------------------------
// LEAKAGE
// --------------------------------------------------------------------------
let leakMetric = "nicv";
function renderLeakage() {
  const r = state.results;
  $$("#leakToggle .chip").forEach((c) => {
    c.onclick = () => {
      $$("#leakToggle .chip").forEach((x) => x.classList.toggle("active", x === c));
      leakMetric = c.dataset.metric; drawLeakCurve();
    };
  });
  drawLeakCurve();

  // per-operator peak NICV bar (sorted)
  const peaks = r.per_operator_nicv_peak;
  const ops = Object.keys(peaks).sort((a, b) => peaks[b] - peaks[a]);
  Plotly.react("perOpChart", [{
    type: "bar", orientation: "h",
    y: ops.slice().reverse(), x: ops.slice().reverse().map((o) => peaks[o]),
    marker: { color: ACCENT },
    hovertemplate: "%{y}: peak NICV %{x:.3f}<extra></extra>",
  }], baseLayout({ margin: { l: 70, r: 18, t: 8, b: 40 },
    xaxis: { ...AXIS, range: [0, Math.max(...Object.values(peaks)) * 1.1] } }), CONFIG);

  // template attack
  const atk = r.template_attack;
  const as = $("#attackStat");
  if (atk.available) {
    as.innerHTML = `<div><div class="big">${(atk.accuracy*100).toFixed(1)}%</div>
      <div class="lbl">balanced accuracy · random ${(atk.baseline*100).toFixed(1)}%</div></div>`;
    Plotly.react("confusionChart", [{
      type: "heatmap", z: atk.confusion, x: atk.labels, y: atk.labels,
      colorscale: HEATSCALE, zmin: 0, zmax: 1, colorbar: { tickfont: PLOT_FONT, thickness: 10 },
      hovertemplate: "true %{y} → pred %{x}: %{z:.2f}<extra></extra>",
    }], baseLayout({ margin: { l: 54, r: 10, t: 8, b: 44 },
      xaxis: { ...AXIS, title: "predicted" }, yaxis: { ...AXIS, title: "true", autorange: "reversed" } }), CONFIG);
  } else {
    as.innerHTML = `<span class="empty-note">${esc(atk.reason || "unavailable")}</span>`;
    Plotly.purge("confusionChart");
  }

  // templates: mean trace per operator
  const traces = r.operators.map((op, i) => ({
    type: "scatter", mode: "lines", name: op, x: r.sample_axis, y: r.mean_traces[op],
    line: { color: colorFor(i), width: 1.6 },
  }));
  Plotly.react("templatesChart", traces,
    baseLayout({ xaxis: { ...AXIS, title: "sample" }, yaxis: { ...AXIS, title: "amplitude" } }), CONFIG);
}

function drawLeakCurve() {
  const r = state.results;
  const y = r[leakMetric];
  const label = { nicv: "NICV", snr: "SNR", mi_bits: "MI (bits)" }[leakMetric];
  const trace = {
    type: "scatter", mode: "lines", x: r.sample_axis, y,
    line: { color: ACCENT, width: 2 }, fill: "tozeroy",
    fillcolor: "rgba(245,217,10,.10)", name: label,
    hovertemplate: `sample %{x}: %{y:.4f}<extra></extra>`,
  };
  const shapes = [{ type: "line", x0: r.peak_sample, x1: r.peak_sample, yref: "paper",
    y0: 0, y1: 1, line: { color: "#e66767", width: 1, dash: "dot" } }];
  Plotly.react("nicvChart", [trace], baseLayout({
    shapes, showlegend: false,
    xaxis: { ...AXIS, title: "sample (within instruction window)" },
    yaxis: { ...AXIS, title: label },
  }), CONFIG);
}

// --------------------------------------------------------------------------
// EXPLORER
// --------------------------------------------------------------------------
function opMultiSelect(id, ops) {
  const sel = el("select");
  sel.id = id; sel.multiple = true;
  ops.forEach((o) => { const opt = el("option"); opt.value = o; opt.textContent = o; sel.appendChild(opt); });
  return sel;
}
function selected(id) { return [...$("#" + id).selectedOptions].map((o) => o.value); }

function buildExplorerControls() {
  const m = state.meta;
  const row = $("#explorerControls");
  row.innerHTML = "";

  row.appendChild(fieldSelect("exView", "View",
    [["full", `Full trace (${fmt(m.n_points)} samples)`],
     ["instruction", "Single instruction window"]]));

  const fOps = el("div", "field"); fOps.appendChild(el("label", null, "Operators"));
  fOps.appendChild(opMultiSelect("exOps", m.operators)); row.appendChild(fOps);

  const fInstr = el("div", "field");
  fInstr.innerHTML = `<label>Instruction index (0–${m.instr_index_max}, comma list)</label>
    <input id="exInstr" type="text" placeholder="e.g. 10" />`;
  row.appendChild(fInstr);

  row.appendChild(fieldSelect("exMode", "Mode",
    [["overlay", "Overlay individual"], ["aggregate", "Aggregate (mean ± band)"]]));
  row.appendChild(fieldSelect("exGroup", "Colour / group by",
    [["file", "file"], ["operator", "operator"], ["instr_index", "instruction index"], ["none", "none"]]));
  row.appendChild(fieldSelect("exSource", "Source",
    [["mean", "per-file mean"], ["recordings", "raw recordings"]]));

  const fMax = el("div", "field");
  fMax.innerHTML = `<label>Max lines (overlay)</label><input id="exMax" type="number" value="300" min="1" max="1000" />`;
  row.appendChild(fMax);

  // In full view the natural grouping is by file; in instruction view, by operator.
  $("#exView").onchange = () => {
    $("#exGroup").value = $("#exView").value === "instruction" ? "operator" : "file";
    $("#exSource").querySelector("option[value=mean]").textContent =
      $("#exView").value === "instruction" ? "per-instruction mean" : "per-file mean";
  };

  $("#runExplorer").onclick = runExplorer;
  runExplorer();
}

function fieldSelect(id, label, options) {
  const f = el("div", "field");
  f.appendChild(el("label", null, label));
  const sel = el("select"); sel.id = id;
  options.forEach(([v, t]) => { const o = el("option"); o.value = v; o.textContent = t; sel.appendChild(o); });
  f.appendChild(sel);
  return f;
}

function parseIntList(str) {
  return (str || "").split(",").map((s) => s.trim()).filter((s) => s !== "")
    .map(Number).filter((n) => Number.isInteger(n));
}

async function runExplorer() {
  const filters = {
    operators: selected("exOps"),
    instr_indices: parseIntList($("#exInstr").value),
  };
  const body = {
    filters, view: $("#exView").value, mode: $("#exMode").value,
    group_by: $("#exGroup").value, source: $("#exSource").value,
    max_traces: Number($("#exMax").value) || 300,
  };
  $("#explorerInfo").textContent = "loading…";
  try {
    const res = await jpost(`/api/uploads/${state.current}/waveforms`, body);
    drawExplorer(res, body.group_by);
  } catch (e) { toast("Explorer error: " + e.message, "err"); $("#explorerInfo").textContent = ""; }
}

function groupColorMap(groups) {
  const uniq = [...new Set(groups)].sort();
  const map = {}; uniq.forEach((g, i) => (map[g] = colorFor(i)));
  return map;
}

function drawExplorer(res, groupBy) {
  if (!res.available) { toast(res.reason || "no data", "err"); return; }
  const info = $("#explorerInfo");
  const time = res.time || [...Array(res.n_points).keys()];
  const unit = res.view === "instruction" ? "instruction windows" : "traces";
  let traces = [];

  if (res.mode === "aggregate") {
    const cmap = groupColorMap(res.series.map((s) => s.group));
    res.series.forEach((s) => {
      const c = cmap[s.group];
      const x = s.x || time;
      traces.push({ x: x.concat(x.slice().reverse()),
        y: s.upper.concat(s.lower.slice().reverse()),
        fill: "toself", fillcolor: hexA(c, .13), line: { width: 0 },
        hoverinfo: "skip", showlegend: false, name: s.group });
      traces.push({ x, y: s.mean, mode: "lines", name: `${s.group} (n=${s.n})`,
        line: { color: c, width: 2 } });
    });
    info.textContent = `${res.series.length} groups · ${fmt(res.total_matched)} ${unit} matched`;
  } else {
    const cmap = groupColorMap(res.series.map((s) => s.group));
    const seenGroup = {};
    res.series.forEach((s) => {
      const c = cmap[s.group];
      const showLeg = !seenGroup[s.group]; seenGroup[s.group] = true;
      traces.push({ x: s.x || time, y: s.values, mode: "lines", name: s.group,
        legendgroup: s.group, showlegend: showLeg,
        line: { color: hexA(c, .55), width: 1 },
        hovertemplate: `${esc(s.label)}<extra>${esc(s.group)}</extra>` });
    });
    info.textContent = `showing ${res.shown} of ${fmt(res.total_matched)} ${unit} matched`;
  }

  // Shade the target instruction window when a single index is filtered (full view).
  const shapes = [];
  if (res.highlight) {
    shapes.push({ type: "rect", xref: "x", yref: "paper", y0: 0, y1: 1,
      x0: res.highlight.start, x1: res.highlight.end,
      fillcolor: "rgba(245,217,10,.10)", line: { width: 0 }, layer: "below" });
  }
  const showLegend = groupBy !== "none";
  Plotly.react("explorerChart", traces, baseLayout({
    showlegend: showLegend, shapes,
    xaxis: { ...AXIS, title: res.view === "instruction" ? "sample (absolute position in trace)" : "sample" },
    yaxis: { ...AXIS, title: "amplitude" },
  }), CONFIG);
}

function hexA(hex, a) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n>>16)&255},${(n>>8)&255},${n&255},${a})`;
}

// --------------------------------------------------------------------------
// WAVELET LAB
// --------------------------------------------------------------------------
async function buildWaveletControls() {
  if (!state.waveletOpts) {
    try { state.waveletOpts = await api("/api/wavelets/options"); }
    catch (e) { state.waveletOpts = { cwt: ["morl"], dwt: ["db4"] }; }
  }
  const m = state.meta;
  const row = $("#waveletControls");
  row.innerHTML = "";

  row.appendChild(fieldSelect("wvKind", "Transform",
    [["scalogram", "CWT scalogram"], ["dwt", "DWT levels"], ["nicv", "Wavelet-domain NICV"]]));

  row.appendChild(fieldSelect("wvView", "Signal",
    [["full", "Full trace"], ["instruction", "Instruction window"]]));

  const fWave = fieldSelect("wvWavelet", "Wavelet", state.waveletOpts.cwt.map((w) => [w, w]));
  row.appendChild(fWave);

  const fOps = el("div", "field"); fOps.appendChild(el("label", null, "Operators (filter)"));
  fOps.appendChild(opMultiSelect("wvOps", m.operators)); row.appendChild(fOps);

  const fInstr = el("div", "field");
  fInstr.innerHTML = `<label>Instruction index (optional)</label>
    <input id="wvInstr" type="text" placeholder="e.g. 10" />`;
  row.appendChild(fInstr);

  const fScales = el("div", "field");
  fScales.innerHTML = `<label>Scales / detail level</label><input id="wvScales" type="number" value="48" min="8" max="128" />`;
  row.appendChild(fScales);

  // wavelet list + sensible default for the shared "scales / level" field
  $("#wvKind").onchange = () => {
    const kind = $("#wvKind").value;
    const list = kind === "dwt" ? state.waveletOpts.dwt : state.waveletOpts.cwt;
    const sel = $("#wvWavelet"); sel.innerHTML = "";
    list.forEach((w) => { const o = el("option"); o.value = w; o.textContent = w; sel.appendChild(o); });
    const scales = $("#wvScales");
    scales.value = kind === "dwt" ? 5 : 48;
    scales.max = kind === "dwt" ? 12 : 128;
    scales.min = kind === "dwt" ? 1 : 8;
  };

  $("#runWavelet").onclick = runWavelet;
  runWavelet();
}

async function runWavelet() {
  const kind = $("#wvKind").value;
  const instr = parseIntList($("#wvInstr").value);
  const body = {
    kind, wavelet: $("#wvWavelet").value,
    num_scales: Number($("#wvScales").value) || 48,
    level: kind === "dwt" ? (Number($("#wvScales").value) || null) : null,
    view: $("#wvView").value,
    filters: { operators: selected("wvOps"), instr_indices: instr },
    signal: "group_mean",
  };
  if (kind === "dwt") body.level = Number($("#wvScales").value) || null;
  $("#waveletInfo").textContent = "transforming…";
  try {
    const res = await jpost(`/api/uploads/${state.current}/wavelet`, body);
    drawWavelet(kind, res);
  } catch (e) { toast("Wavelet error: " + e.message, "err"); $("#waveletInfo").textContent = ""; }
}

function drawWavelet(kind, res) {
  const info = $("#waveletInfo");
  if (kind === "scalogram") {
    Plotly.react("waveletChart", [{
      type: "heatmap", z: res.power, x: res.time, y: res.scales,
      colorscale: HEATSCALE, colorbar: { title: "|CWT|", tickfont: PLOT_FONT, thickness: 10 },
      hovertemplate: "sample %{x}, scale %{y:.1f}: %{z:.3f}<extra></extra>",
    }], baseLayout({ margin: { l: 60, r: 10, t: 8, b: 44 },
      xaxis: { ...AXIS, title: "sample" },
      yaxis: { ...AXIS, title: "scale (coarse ↑)", type: "log" } }), CONFIG);
    info.textContent = `wavelet ${res.wavelet} · ${res.scales.length} scales`;
  } else if (kind === "nicv") {
    if (!res.available) { toast(res.reason || "unavailable", "err"); info.textContent = ""; return; }
    Plotly.react("waveletChart", [{
      type: "heatmap", z: res.nicv, x: res.time, y: res.scales,
      colorscale: HEATSCALE, zmin: 0, colorbar: { title: "NICV", tickfont: PLOT_FONT, thickness: 10 },
      hovertemplate: "sample %{x}, scale %{y:.1f}: NICV %{z:.3f}<extra></extra>",
    }], baseLayout({ margin: { l: 60, r: 10, t: 8, b: 44 },
      xaxis: { ...AXIS, title: "sample" },
      yaxis: { ...AXIS, title: "scale (coarse ↑)", type: "log" } }), CONFIG);
    info.textContent = `time-frequency operator leakage · peak NICV ${res.peak_nicv.toFixed(3)} · ${res.operators.length} operators`;
  } else {
    // DWT: signal + approximation + each detail band as its own stacked strip,
    // each with an independent axis (coefficient counts differ per level).
    const bands = [{ label: "signal", data: res.signal }, { label: "approx", data: res.approx }]
      .concat(res.details.map((d, i) => ({ label: res.detail_labels[i], data: d })));
    const n = bands.length;
    const gap = 0.03;
    const h = (1 - gap * (n - 1)) / n;
    const traces = [];
    const layout = baseLayout({ margin: { l: 62, r: 14, t: 6, b: 34 }, showlegend: false });
    bands.forEach((b, i) => {
      const yName = i === 0 ? "y" : "y" + (i + 1);
      const xName = i === 0 ? "x" : "x" + (i + 1);
      const top = 1 - i * (h + gap);
      const bottom = Math.max(0, top - h);
      traces.push({
        x: b.data.map((_, k) => k), y: b.data, mode: "lines", name: b.label,
        line: { color: i === 0 ? ACCENT : colorFor(i), width: 1.4 },
        xaxis: xName, yaxis: yName,
        hovertemplate: `${esc(b.label)} [%{x}]: %{y:.3f}<extra></extra>`,
      });
      layout["yaxis" + (i === 0 ? "" : i + 1)] = {
        ...AXIS, domain: [bottom, top], title: b.label,
        titlefont: { ...PLOT_FONT, size: 10 }, tickfont: { ...PLOT_FONT, size: 9 },
      };
      layout["xaxis" + (i === 0 ? "" : i + 1)] = {
        ...AXIS, domain: [0, 1], anchor: yName, showticklabels: i === n - 1,
      };
    });
    Plotly.react("waveletChart", traces, layout, CONFIG);
    info.textContent = `${res.wavelet} · level ${res.level}/${res.max_level} · approx + ${res.details.length} detail bands`;
  }
}

// --------------------------------------------------------------------------
// COMMENTS
// --------------------------------------------------------------------------
async function loadComments() {
  try {
    const list = await api(`/api/uploads/${state.current}/comments`);
    renderComments(list);
  } catch (_) {}
  $("#addComment").onclick = submitComment;
}
function renderComments(list) {
  const c = $("#commentList");
  const badge = $("#commentBadge");
  badge.hidden = !list.length; badge.textContent = list.length;
  c.innerHTML = "";
  if (!list.length) { c.appendChild(el("div", "empty-note", "No comments yet.")); return; }
  list.forEach((cm) => {
    const n = el("div", "comment");
    n.innerHTML = `<div class="c-head">
        <span class="c-author">${esc(cm.author || "anonymous")}</span>
        <span>${new Date(cm.created_at).toLocaleString()}
          <button class="c-del" title="delete">✕</button></span>
      </div><div class="c-body">${esc(cm.body)}</div>`;
    $(".c-del", n).onclick = async () => {
      try { await api(`/api/comments/${cm.id}`, { method: "DELETE" }); loadComments(); refreshUploads(); }
      catch (e) { toast(e.message, "err"); }
    };
    c.appendChild(n);
  });
}
async function submitComment() {
  const body = $("#commentBody").value.trim();
  if (!body) { toast("Write something first", "err"); return; }
  try {
    await jpost(`/api/uploads/${state.current}/comments`,
      { body, author: $("#commentAuthor").value.trim() || null });
    $("#commentBody").value = "";
    loadComments(); refreshUploads();
    toast("Comment added", "ok");
  } catch (e) { toast(e.message, "err"); }
}

// --------------------------------------------------------------------------
// delete upload
// --------------------------------------------------------------------------
function wireDelete() {
  $("#deleteBtn").onclick = async () => {
    if (!state.current) return;
    if (!confirm("Delete this upload and all its analysis?")) return;
    try {
      await api(`/api/uploads/${state.current}`, { method: "DELETE" });
      state.current = null; state.results = null;
      $("#workspace").hidden = true; $("#empty").hidden = false;
      refreshUploads();
      toast("Deleted", "ok");
    } catch (e) { toast(e.message, "err"); }
  };
}

// --------------------------------------------------------------------------
// init
// --------------------------------------------------------------------------
function init() {
  wireUpload(); wireTabs(); wireDelete();
  refreshUploads().then((busy) => { if (busy) startPolling(); });
}
document.addEventListener("DOMContentLoaded", init);
