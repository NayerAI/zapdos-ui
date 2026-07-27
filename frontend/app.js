/* Zapdos frontend — single-page dashboard for instruction-leakage analysis. */
"use strict";

// Validated categorical palette (dark-surface steps), fixed order, never cycled
// until exhausted. Order: blue, aqua, yellow, violet, red, magenta, orange, green.
const CAT = ["#3987e5", "#199e70", "#c98500", "#9085e9", "#e66767",
             "#d55181", "#d95926", "#008300", "#6da7ec", "#f5d90a",
             "#7bd0a8", "#e0a0c0"];
const ACCENT = "#f5d90a";
const HEATSCALE = "Viridis";
// Diverging scale for scalogram differences: blue (B>A) → dark (equal) → red (A>B).
const DIFF_SCALE = [[0.0, "#2a6fd6"], [0.5, "#1a1a19"], [1.0, "#e0603f"]];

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
const state = {
  uploads: [], current: null, results: null, meta: null, waveletOpts: null,
  selectedDef: null, wvSelected: null, wvCompare: [], wvTraces: [], sweepMeta: null,
};

// Format a frequency for display (Hz -> kHz/MHz/GHz, or cycles/sample if unknown).
function fmtHz(hz, known) {
  if (hz == null) return "–";
  if (!known) return `${Number(hz).toPrecision(3)} cyc/sample`;
  const a = Math.abs(hz);
  if (a >= 1e9) return `${(hz / 1e9).toFixed(3)} GHz`;
  if (a >= 1e6) return `${(hz / 1e6).toFixed(2)} MHz`;
  if (a >= 1e3) return `${(hz / 1e3).toFixed(1)} kHz`;
  return `${hz.toFixed(1)} Hz`;
}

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
      buildSweepControls();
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
function topDef() {
  const r = state.results;
  if (!r.class_defs || !r.class_defs.length) return null;
  return r.class_defs.find((d) => d.id === r.default_class_def) || r.class_defs[0];
}

function renderOverview() {
  const r = state.results;
  const cards = $("#statCards");
  const top = topDef();
  const atk = (top && top.template_attack) || {};
  const tiles = [
    ["Peak NICV", (r.peak_nicv || 0).toFixed(3), top ? `${top.label} · sample ${top.peak_sample}` : ""],
    ["Operators", r.operators.length, `${fmt(r.num_recordings)} recordings`],
    ["npz files", fmt(r.num_npz), r.num_skipped ? `${r.num_skipped} skipped` : "all used"],
    ["Attack accuracy", atk.available ? (atk.accuracy * 100).toFixed(1) + "%" : "–",
      atk.available ? `baseline ${(atk.baseline * 100).toFixed(1)}%` : ""],
  ];
  cards.innerHTML = "";
  for (const [lbl, val, sub] of tiles) {
    cards.appendChild(el("div", "stat",
      `<div class="val">${val}</div><div class="lbl">${lbl}</div><div class="sub">${esc(sub)}</div>`));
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
    <div class="kv"><span class="k">Full-trace resolution</span><span>${fmt(r.n_points)} samples (NICV is over the whole trace)</span></div>
    <div class="kv"><span class="k">Candidate NICV classes</span><span>${fmt((r.class_defs || []).length)} (operator/operand @ each instruction with ≥2 values)</span></div>
    <div class="kv"><span class="k">Aggregators available</span><span>${(r.aggregators || []).join(", ")}</span></div>
    <div class="kv"><span class="k">Files used / skipped</span><span>${fmt(r.num_npz)} / ${fmt(r.num_skipped)}</span></div>
    <div class="kv"><span class="k">Operators seen</span><span>${r.operators.map(esc).join(", ")}</span></div>`;
}

// --------------------------------------------------------------------------
// LEAKAGE
// --------------------------------------------------------------------------
let leakMetric = "nicv";
function currentDef() {
  const r = state.results;
  return (r.class_defs || []).find((d) => d.id === state.selectedDef) || topDef();
}

function renderLeakage() {
  const r = state.results;
  const sel = $("#classDefSelect");
  sel.innerHTML = "";
  if (!r.class_defs || !r.class_defs.length) {
    $("#classDefInfo").textContent = "No class has ≥2 distinct values — nothing to compare.";
    ["nicvChart", "perOpChart", "confusionChart", "templatesChart"].forEach((id) => Plotly.purge(id));
    return;
  }
  r.class_defs.forEach((d) => {
    const o = el("option"); o.value = d.id;
    o.textContent = `${d.label}  —  peak NICV ${d.peak_nicv.toFixed(3)} · ${d.n_classes} classes`;
    sel.appendChild(o);
  });
  state.selectedDef = r.default_class_def || r.class_defs[0].id;
  sel.value = state.selectedDef;
  sel.onchange = () => { state.selectedDef = sel.value; renderDef(); };

  $$("#leakToggle .chip").forEach((c) => {
    c.onclick = () => {
      $$("#leakToggle .chip").forEach((x) => x.classList.toggle("active", x === c));
      leakMetric = c.dataset.metric; drawLeakCurve();
    };
  });
  renderDef();
}

function renderDef() {
  const d = currentDef();
  if (!d) return;
  $("#classDefInfo").textContent =
    `classes: ${d.classes.join(", ")} · ${fmt(d.total)} recordings`;
  drawLeakCurve();

  // per-class peak NICV bar
  const peaks = d.per_class_nicv_peak;
  const cls = Object.keys(peaks).sort((a, b) => peaks[b] - peaks[a]);
  Plotly.react("perOpChart", [{
    type: "bar", orientation: "h",
    y: cls.slice().reverse(), x: cls.slice().reverse().map((o) => peaks[o]),
    marker: { color: ACCENT },
    hovertemplate: "%{y}: peak NICV %{x:.3f}<extra></extra>",
  }], baseLayout({ margin: { l: 80, r: 18, t: 8, b: 40 },
    xaxis: { ...AXIS, range: [0, Math.max(...Object.values(peaks)) * 1.1] } }), CONFIG);

  // template attack
  const atk = d.template_attack || {};
  const as = $("#attackStat");
  if (atk.available) {
    as.innerHTML = `<div><div class="big">${(atk.accuracy*100).toFixed(1)}%</div>
      <div class="lbl">balanced accuracy · random ${(atk.baseline*100).toFixed(1)}%</div></div>`;
    Plotly.react("confusionChart", [{
      type: "heatmap", z: atk.confusion, x: atk.labels, y: atk.labels,
      colorscale: HEATSCALE, zmin: 0, zmax: 1, colorbar: { tickfont: PLOT_FONT, thickness: 10 },
      hovertemplate: "true %{y} → pred %{x}: %{z:.2f}<extra></extra>",
    }], baseLayout({ margin: { l: 60, r: 10, t: 8, b: 44 },
      xaxis: { ...AXIS, title: "predicted" }, yaxis: { ...AXIS, title: "true", autorange: "reversed" } }), CONFIG);
  } else {
    as.innerHTML = `<span class="empty-note">${esc(atk.reason || "unavailable")}</span>`;
    Plotly.purge("confusionChart");
  }

  // class templates
  const axis = [...Array(d.n_points).keys()];
  const traces = d.classes.map((c, i) => ({
    type: "scatter", mode: "lines", name: c, x: axis, y: d.mean_traces[c],
    line: { color: colorFor(i), width: 1.4 },
  }));
  Plotly.react("templatesChart", traces,
    baseLayout({ xaxis: { ...AXIS, title: "sample (full trace)" }, yaxis: { ...AXIS, title: "amplitude" } }), CONFIG);
}

function drawLeakCurve() {
  const d = currentDef();
  if (!d) return;
  const axis = [...Array(d.n_points).keys()];
  const y = d[leakMetric];
  const label = { nicv: "NICV", snr: "SNR", mi_bits: "MI (bits)" }[leakMetric];
  const trace = {
    type: "scatter", mode: "lines", x: axis, y,
    line: { color: ACCENT, width: 1.6 }, fill: "tozeroy",
    fillcolor: "rgba(245,217,10,.10)", name: label,
    hovertemplate: `sample %{x}: %{y:.4f}<extra></extra>`,
  };
  const shapes = [{ type: "line", x0: d.peak_sample, x1: d.peak_sample, yref: "paper",
    y0: 0, y1: 1, line: { color: "#e66767", width: 1, dash: "dot" } }];
  Plotly.react("nicvChart", [trace], baseLayout({
    shapes, showlegend: false,
    xaxis: { ...AXIS, title: "sample (full trace)" },
    yaxis: { ...AXIS, title: label },
  }), CONFIG);
}

// --------------------------------------------------------------------------
// EXPLORER
// --------------------------------------------------------------------------
// ---- shared filter-clause builder (operator and/or operands @ instruction) ----
function operatorOptions() {
  return `<option value="">any operator</option>` +
    state.meta.operators.map((o) => `<option value="${esc(o)}">${esc(o)}</option>`).join("");
}
function addClauseRow(listId, clause) {
  const list = $("#" + listId);
  const max = state.meta.instr_index_max;
  const row = el("div", "clause");
  row.innerHTML = `
    <span class="cl-lab">instr</span>
    <input type="number" class="cl-idx" min="0" max="${max}" placeholder="idx"
           value="${clause && clause.instr_index != null ? clause.instr_index : ""}" />
    <select class="cl-op">${operatorOptions()}</select>
    <input type="text" class="cl-o1" placeholder="operand 1 (any)"
           value="${clause && clause.o1 ? esc(clause.o1) : ""}" />
    <input type="text" class="cl-o2" placeholder="operand 2 (any)"
           value="${clause && clause.o2 ? esc(clause.o2) : ""}" />
    <button class="cl-rm" title="remove filter">✕</button>`;
  if (clause && clause.operator) row.querySelector(".cl-op").value = clause.operator;
  row.querySelector(".cl-rm").onclick = () => row.remove();
  list.appendChild(row);
}
function readClauses(listId) {
  const out = [];
  $$("#" + listId + " .clause").forEach((row) => {
    const idxStr = row.querySelector(".cl-idx").value.trim();
    if (idxStr === "") return;                    // an instruction index is required
    const operands = [];
    const o1 = row.querySelector(".cl-o1").value.trim();
    const o2 = row.querySelector(".cl-o2").value.trim();
    if (o1) operands.push({ slot: 0, value: o1 });
    if (o2) operands.push({ slot: 1, value: o2 });
    out.push({ instr_index: Number(idxStr),
               operator: row.querySelector(".cl-op").value || undefined, operands });
  });
  return out;
}

function buildExplorerControls() {
  const m = state.meta;
  const row = $("#explorerControls");
  row.innerHTML = "";
  row.appendChild(fieldSelect("exAgg", "Aggregator (over recordings)", m.aggregators.map((a) => [a, a])));
  row.appendChild(fieldSelect("exMode", "Mode",
    [["overlay", "Overlay each file"], ["aggregate", "Aggregate (mean ± band)"]]));
  row.appendChild(fieldSelect("exGroup", "Colour / group by",
    [["file", "file"], ["operator", "operator @ instr"], ["none", "none"]]));
  const fGi = el("div", "field");
  fGi.innerHTML = `<label>Group: operator @ instr</label>
    <input id="exGroupIdx" type="number" min="0" max="${m.instr_index_max}" placeholder="idx" />`;
  row.appendChild(fGi);
  const fMax = el("div", "field");
  fMax.innerHTML = `<label>Max lines</label><input id="exMax" type="number" value="300" min="1" max="1000" />`;
  row.appendChild(fMax);

  $("#exClauses").innerHTML = "";
  addClauseRow("exClauses");
  $("#exAddClause").onclick = () => addClauseRow("exClauses");
  wireSeg("exCombine", runExplorer);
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

async function runExplorer() {
  const gi = $("#exGroupIdx").value;
  const body = {
    clauses: readClauses("exClauses"),
    combine: segValue("exCombine") || "and",
    aggregator: $("#exAgg").value,
    mode: $("#exMode").value,
    group_by: $("#exGroup").value,
    group_index: gi === "" ? null : Number(gi),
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
  let traces = [];

  if (res.mode === "aggregate") {
    const cmap = groupColorMap(res.series.map((s) => s.group));
    res.series.forEach((s) => {
      const c = cmap[s.group];
      traces.push({ x: time.concat(time.slice().reverse()),
        y: s.upper.concat(s.lower.slice().reverse()),
        fill: "toself", fillcolor: hexA(c, .13), line: { width: 0 },
        hoverinfo: "skip", showlegend: false, name: s.group });
      traces.push({ x: time, y: s.mean, mode: "lines", name: `${s.group} (n=${s.n})`,
        line: { color: c, width: 2 } });
    });
    info.textContent = `${res.aggregator} · ${res.series.length} groups · ${fmt(res.total_matched)} files matched`;
  } else {
    const cmap = groupColorMap(res.series.map((s) => s.group));
    const seenGroup = {};
    res.series.forEach((s) => {
      const c = cmap[s.group];
      const showLeg = !seenGroup[s.group]; seenGroup[s.group] = true;
      traces.push({ x: time, y: s.values, mode: "lines", name: s.group,
        legendgroup: s.group, showlegend: showLeg,
        line: { color: hexA(c, groupBy === "none" ? .5 : .6), width: 1 },
        hovertemplate: `${esc(s.label)}<extra>${esc(s.group)}</extra>` });
    });
    info.textContent = `${res.aggregator} · showing ${res.shown ?? res.series.length} of ${fmt(res.total_matched)} files matched`;
  }

  // Shade the target instruction window when a single index is filtered.
  const shapes = [];
  if (res.highlight) {
    shapes.push({ type: "rect", xref: "x", yref: "paper", y0: 0, y1: 1,
      x0: res.highlight.start, x1: res.highlight.end,
      fillcolor: "rgba(245,217,10,.10)", line: { width: 0 }, layer: "below" });
  }
  Plotly.react("explorerChart", traces, baseLayout({
    showlegend: groupBy !== "none", shapes,
    xaxis: { ...AXIS, title: "sample (full trace)" },
    yaxis: { ...AXIS, title: "amplitude" },
  }), CONFIG);
}

function hexA(hex, a) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n>>16)&255},${(n>>8)&255},${n&255},${a})`;
}

// segmented AND/OR-style toggles
function segValue(id) { const b = $("#" + id + " .chip.active"); return b ? b.dataset.v : null; }
function wireSeg(id, onChange) {
  $$("#" + id + " .chip").forEach((c) => (c.onclick = () => {
    $$("#" + id + " .chip").forEach((x) => x.classList.toggle("active", x === c));
    if (onChange) onChange(c.dataset.v);
  }));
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
  state.wvSelected = null;
  state.wvCompare = [];
  const row = $("#waveletControls");
  row.innerHTML = "";
  row.appendChild(fieldSelect("wvAgg", "Aggregator", m.aggregators.map((a) => [a, a])));
  row.appendChild(fieldSelect("wvKind", "Transform",
    [["scalogram", "CWT scalogram"], ["dwt", "DWT levels"]]));
  row.appendChild(fieldSelect("wvWavelet", "Wavelet", state.waveletOpts.cwt.map((w) => [w, w])));
  row.appendChild(numField("wvNumScales", "Scales", 64, 8, 256));
  row.appendChild(numField("wvMinScale", "Min scale", "", 0, 100000, "auto"));
  row.appendChild(numField("wvMaxScale", "Max scale", "", 0, 100000, "auto"));
  row.appendChild(numField("wvLevel", "DWT level", "", 1, 16, "auto"));
  row.appendChild(checkField("wvNorm", "Mean-center"));
  row.appendChild(checkField("wvLog", "Log power"));

  const toggleFields = () => {
    const dwt = $("#wvKind").value === "dwt";
    ["wvNumScales", "wvMinScale", "wvMaxScale", "wvNorm", "wvLog"].forEach((id) =>
      ($("#" + id).closest(".field").style.display = dwt ? "none" : ""));
    $("#wvLevel").closest(".field").style.display = dwt ? "" : "none";
  };
  $("#wvKind").onchange = () => {
    const dwt = $("#wvKind").value === "dwt";
    const list = dwt ? state.waveletOpts.dwt : state.waveletOpts.cwt;
    const sel = $("#wvWavelet"); sel.innerHTML = "";
    list.forEach((w) => { const o = el("option"); o.value = w; o.textContent = w; sel.appendChild(o); });
    toggleFields(); rerunWavelet();
  };
  // Any parameter change re-renders the current selection + comparison.
  ["wvAgg", "wvWavelet", "wvNumScales", "wvMinScale", "wvMaxScale", "wvLevel", "wvNorm", "wvLog"]
    .forEach((id) => ($("#" + id).onchange = rerunWavelet));
  toggleFields();

  $("#wvClauses").innerHTML = "";
  addClauseRow("wvClauses");
  $("#wvAddClause").onclick = () => addClauseRow("wvClauses");
  wireSeg("wvCombine", refreshWaveletTraceList);
  wireSeg("wvCompareMode", renderCompareGrid);
  $("#wvApply").onclick = refreshWaveletTraceList;
  $("#wvClearCompare").onclick = () => { state.wvCompare = []; renderCompareGrid(); refreshTraceListMarks(); };
  refreshWaveletTraceList();
}

function numField(id, label, value, min, max, placeholder) {
  const f = el("div", "field");
  f.innerHTML = `<label>${label}</label><input id="${id}" type="number" value="${value}"
     ${min != null ? `min="${min}"` : ""} ${max != null ? `max="${max}"` : ""}
     placeholder="${placeholder || ""}" style="width:100px" />`;
  return f;
}
function checkField(id, label) {
  const f = el("div", "field");
  f.innerHTML = `<label>${label}</label>
     <label class="chk"><input id="${id}" type="checkbox" /> <span></span></label>`;
  return f;
}
function numOrNull(id) { const v = $("#" + id).value; return v === "" ? null : Number(v); }

function waveletParams() {
  const kind = $("#wvKind").value;
  return {
    kind, wavelet: $("#wvWavelet").value, aggregator: $("#wvAgg").value,
    num_scales: Number($("#wvNumScales").value) || 64,
    min_scale: numOrNull("wvMinScale"), max_scale: numOrNull("wvMaxScale"),
    normalize: $("#wvNorm").checked, logpower: $("#wvLog").checked,
    level: kind === "dwt" ? numOrNull("wvLevel") : null,
  };
}

async function refreshWaveletTraceList() {
  const clauses = readClauses("wvClauses");
  const combine = segValue("wvCombine") || "and";
  $("#waveletInfo").textContent = "filtering…";
  let res;
  try { res = await jpost(`/api/uploads/${state.current}/traces`, { clauses, combine }); }
  catch (e) { toast("Filter error: " + e.message, "err"); return; }
  $("#waveletInfo").textContent = "";
  state.wvTraces = res.items || [];
  $("#wvTraceCount").textContent = `${fmt(res.total)} match`;
  const list = $("#wvTraceList"); list.innerHTML = "";
  if (!state.wvTraces.length) { list.appendChild(el("div", "empty-note", "No traces match.")); return; }
  state.wvTraces.forEach((it) => {
    const item = el("div", "trace-item");
    item.dataset.index = it.index;
    item.innerHTML = `<span class="ti-name">${esc(it.name)}</span>
       <span class="ti-sum">${esc(it.summary)}</span>
       <button class="ti-cmp" title="add to comparison">⊕</button>`;
    item.onclick = (e) => { if (e.target.classList.contains("ti-cmp")) return; selectWaveletTrace(it); };
    item.querySelector(".ti-cmp").onclick = (e) => { e.stopPropagation(); toggleCompare(it); };
    list.appendChild(item);
  });
  const keep = state.wvTraces.find((i) => i.index === state.wvSelected);
  selectWaveletTrace(keep || state.wvTraces[0]);
}

function refreshTraceListMarks() {
  $$("#wvTraceList .trace-item").forEach((item) => {
    const idx = Number(item.dataset.index);
    item.classList.toggle("active", idx === state.wvSelected);
    item.classList.toggle("cmp", state.wvCompare.some((c) => c.index === idx));
  });
}

async function selectWaveletTrace(it) {
  if (!it) return;
  state.wvSelected = it.index;
  refreshTraceListMarks();
  $("#wvScaloTitle").textContent = `${it.name} · ${it.summary}`;
  const body = { ...waveletParams(), file_index: it.index };
  $("#waveletInfo").textContent = "transforming…";
  try {
    const res = await jpost(`/api/uploads/${state.current}/wavelet`, body);
    if (body.kind === "dwt") drawDwt("waveletChart", res);
    else drawScalogram("waveletChart", res);
  } catch (e) { toast("Wavelet error: " + e.message, "err"); $("#waveletInfo").textContent = ""; }
}

function rerunWavelet() {
  const cur = (state.wvTraces || []).find((i) => i.index === state.wvSelected);
  if (cur) selectWaveletTrace(cur);
  renderCompareGrid();
}

function toggleCompare(it) {
  const i = state.wvCompare.findIndex((c) => c.index === it.index);
  if (i >= 0) state.wvCompare.splice(i, 1);
  else if (state.wvCompare.length < 8) state.wvCompare.push(it);
  else { toast("Up to 8 traces in comparison", "err"); return; }
  refreshTraceListMarks();
  renderCompareGrid();
}

function cmpCell(grid, name, removeIt) {
  const cell = el("div", "cmp-cell");
  const rm = removeIt ? `<button class="cmp-rm" title="remove">✕</button>` : "";
  cell.innerHTML = `<div class="cmp-name"><span>${esc(name)}</span>${rm}</div><div class="cmp-plot"></div>`;
  if (removeIt) cell.querySelector(".cmp-rm").onclick = () => toggleCompare(removeIt);
  grid.appendChild(cell);
  return cell.querySelector(".cmp-plot");
}
function diffParams() {
  const p = waveletParams();
  return { aggregator: p.aggregator, wavelet: p.wavelet, num_scales: p.num_scales,
           min_scale: p.min_scale, max_scale: p.max_scale,
           normalize: p.normalize, logpower: p.logpower };
}

let cmpToken = 0;
async function renderCompareGrid() {
  const card = $("#wvCompareCard"), grid = $("#wvCompareGrid");
  const token = ++cmpToken;                    // guard against overlapping renders
  const mode = segValue("wvCompareMode") || "individual";
  $("#wvCompareCount").textContent = state.wvCompare.length ? `· ${state.wvCompare.length} selected` : "";
  if (!state.wvCompare.length) { card.hidden = true; grid.innerHTML = ""; return; }
  card.hidden = false;
  grid.innerHTML = "";
  const params = { ...waveletParams(), kind: "scalogram" };

  if (mode === "difference") {
    if (state.wvCompare.length !== 2) {
      grid.innerHTML = `<div class="empty-note">Difference needs exactly 2 traces —
        select ${state.wvCompare.length < 2 ? "one more" : "fewer"}
        (currently ${state.wvCompare.length}). A − B uses the first two marked.</div>`;
      return;
    }
    const [A, B] = state.wvCompare;
    const pa = cmpCell(grid, `${A.name} · ${A.summary}  (A)`, A);
    const pb = cmpCell(grid, `${B.name} · ${B.summary}  (B)`, B);
    const pd = cmpCell(grid, `A − B:  ${A.name} − ${B.name}`, null);
    try {
      const [ra, rb, rd] = await Promise.all([
        jpost(`/api/uploads/${state.current}/wavelet`, { ...params, file_index: A.index }),
        jpost(`/api/uploads/${state.current}/wavelet`, { ...params, file_index: B.index }),
        jpost(`/api/uploads/${state.current}/wavelet/diff`,
          { ...diffParams(), file_a: A.index, file_b: B.index, label_a: A.name, label_b: B.name }),
      ]);
      if (token !== cmpToken) return;
      drawScalogram(pa, ra, { small: true });
      drawScalogram(pb, rb, { small: true });
      drawScaloDiff(pd, rd);
    } catch (e) { toast("Difference error: " + e.message, "err"); }
    return;
  }

  // individual: build cells up-front so concurrent calls can't duplicate them
  const cells = state.wvCompare.map((it) => ({
    it, plot: cmpCell(grid, `${it.name} · ${it.summary}`, it),
  }));
  for (const { it, plot } of cells) {
    try {
      const res = await jpost(`/api/uploads/${state.current}/wavelet`, { ...params, file_index: it.index });
      if (token !== cmpToken) return;          // a newer render superseded this one
      drawScalogram(plot, res, { small: true });
    } catch (e) { plot.innerHTML = `<span class="empty-note">${esc(e.message)}</span>`; }
  }
}

function drawScaloDiff(container, res) {
  const amax = res.peak_abs || 1;
  Plotly.react(container, [{
    type: "heatmap", z: res.diff, x: res.time, y: res.scales,
    colorscale: DIFF_SCALE, zmid: 0, zmin: -amax, zmax: amax,
    colorbar: { tickfont: PLOT_FONT, thickness: 8 },
    hovertemplate: "sample %{x}, scale %{y:.1f}: Δ %{z:.3f}<extra></extra>",
  }], baseLayout({ margin: { l: 42, r: 10, t: 6, b: 26 },
    xaxis: { ...AXIS, title: "" }, yaxis: { ...AXIS, title: "", type: "log" } }), CONFIG);
}

function drawScalogram(container, res, opts = {}) {
  Plotly.react(container, [{
    type: "heatmap", z: res.power, x: res.time, y: res.scales, colorscale: HEATSCALE,
    colorbar: { tickfont: PLOT_FONT, thickness: 8 },
    hovertemplate: "sample %{x}, scale %{y:.1f}: %{z:.3f}<extra></extra>",
  }], baseLayout({ margin: { l: opts.small ? 42 : 60, r: 10, t: 6, b: opts.small ? 26 : 42 },
    xaxis: { ...AXIS, title: opts.small ? "" : "sample" },
    yaxis: { ...AXIS, title: opts.small ? "" : "scale (coarse ↑)", type: "log" } }), CONFIG);
  if (!opts.small) {
    $("#waveletInfo").textContent =
      `${res.wavelet} · ${res.scales.length} scales · peak |CWT| ${res.peak_power.toFixed(3)}`;
  }
}

function drawDwt(container, res) {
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
  Plotly.react(container, traces, layout, CONFIG);
  $("#waveletInfo").textContent =
    `${res.wavelet} · level ${res.level}/${res.max_level} · approx + ${res.details.length} detail bands`;
}

// --------------------------------------------------------------------------
// HARMONIC SWEEP
// --------------------------------------------------------------------------
async function buildSweepControls() {
  const row = $("#sweepControls");
  try { state.sweepMeta = await api(`/api/uploads/${state.current}/sweep/meta`); }
  catch (e) { row.innerHTML = `<span class="empty-note">${esc(e.message)}</span>`; return; }
  const m = state.sweepMeta;
  row.innerHTML = "";

  if (!m.has_recordings || !m.class_defs.length) {
    row.innerHTML = `<span class="empty-note">No raw recordings or class definitions
      available for a sweep (re-upload to enable).</span>`;
    return;
  }

  row.appendChild(fieldSelect("swDef", "NICV class",
    m.class_defs.map((d) => [d.id, `${d.label} (${d.n_classes} classes)`])));
  $("#swDef").value = m.default_class_def || m.class_defs[0].id;

  const known = m.fs_known;
  const fsF = el("div", "field");
  fsF.innerHTML = `<label>Sample rate ${known ? "(Hz)" : "(cyc/sample=1)"}</label>
    <input id="swFs" type="number" value="${m.fs}" step="any" style="width:150px" />`;
  row.appendChild(fsF);

  const fcF = el("div", "field");
  fcF.innerHTML = `<label>Clock f_clk ${known ? "(Hz)" : "(cyc/sample)"} · auto</label>
    <input id="swFclk" type="number" value="${m.f_clk_est ?? ""}" step="any" style="width:150px" />`;
  row.appendChild(fcF);

  row.appendChild(numField("swKmin", "k min", 1, 1, 32));
  row.appendChild(numField("swKmax", "k max", 12, 1, 32));

  const qF = el("div", "field");
  qF.innerHTML = `<label>Q values (comma)</label>
    <input id="swQ" type="text" value="1, 2, 3, 4, 6, 8" style="width:150px" />`;
  row.appendChild(qF);

  row.appendChild(numField("swC", "cmor C", 1, 0.1, 10));

  $("#runSweep").onclick = runSweep;
  $("#sweepInfo").textContent = m.fs_known
    ? `fs ${fmtHz(m.fs, true)} · f_clk auto ≈ ${fmtHz(m.f_clk_est, true)}`
    : `normalized units · f_clk auto ≈ ${fmtHz(m.f_clk_est, false)}`;
}

async function runSweep() {
  const q = ($("#swQ").value || "").split(",").map((s) => Number(s.trim())).filter((n) => n > 0);
  const body = {
    class_def: $("#swDef").value,
    fs: Number($("#swFs").value) || 1,
    f_clk: Number($("#swFclk").value),
    k_min: Number($("#swKmin").value) || 1,
    k_max: Number($("#swKmax").value) || 12,
    q_values: q.length ? q : [1, 2, 3, 4, 6, 8],
    c: Number($("#swC").value) || 1,
  };
  if (!body.f_clk) { toast("Set a clock frequency (f_clk)", "err"); return; }
  $("#sweepInfo").textContent = "sweeping…";
  try {
    const res = await jpost(`/api/uploads/${state.current}/sweep`, body);
    drawSweep(res);
  } catch (e) { toast("Sweep error: " + e.message, "err"); $("#sweepInfo").textContent = ""; }
}

function drawSweep(res) {
  if (!res.available) { toast(res.reason || "sweep unavailable", "err"); $("#sweepInfo").textContent = res.reason || ""; return; }
  const known = state.sweepMeta.fs_known;

  // Heatmap: leakage over (harmonic k, Q) + the Q = k feasibility line.
  const heat = {
    type: "heatmap", z: res.leakage, x: res.harmonics, y: res.q_values,
    colorscale: HEATSCALE, zmin: 0, colorbar: { title: "NICV", tickfont: PLOT_FONT, thickness: 10 },
    hovertemplate: "k=%{x}, Q=%{y}: peak NICV %{z:.3f}<extra></extra>",
  };
  const qmax = res.q_values[res.q_values.length - 1];
  const line = {
    type: "scatter", mode: "lines", name: "Q = k",
    x: res.harmonics, y: res.harmonics.map((k) => Math.min(k, qmax)),
    line: { color: "#e66767", width: 1.5, dash: "dash" }, hoverinfo: "skip",
  };
  Plotly.react("sweepHeatmap", [heat, line], baseLayout({
    showlegend: true, margin: { l: 48, r: 10, t: 8, b: 44 },
    xaxis: { ...AXIS, title: "harmonic k", dtick: 1 },
    yaxis: { ...AXIS, title: "quality factor Q" },
  }), CONFIG);

  // Best summary + NICV-over-time at the winner.
  const b = res.best;
  $("#sweepBest").innerHTML = `<div><div class="big">${(b.peak_nicv * 100).toFixed(1)}%</div>
    <div class="lbl">peak NICV · harmonic <b>k=${b.k}</b> (${fmtHz(b.center_freq, known)}) ·
    Q=${b.q} · ${esc(b.wavelet)}</div></div>`;
  const axis = [...Array(res.best_nicv_curve.length).keys()];
  Plotly.react("sweepCurve", [{
    type: "scatter", mode: "lines", x: axis, y: res.best_nicv_curve,
    line: { color: ACCENT, width: 1.6 }, fill: "tozeroy", fillcolor: "rgba(245,217,10,.10)",
    hovertemplate: "sample %{x}: NICV %{y:.4f}<extra></extra>",
  }], baseLayout({ showlegend: false,
    shapes: [{ type: "line", x0: b.peak_sample, x1: b.peak_sample, yref: "paper", y0: 0, y1: 1,
      line: { color: "#e66767", width: 1, dash: "dot" } }],
    xaxis: { ...AXIS, title: "sample (full trace)" }, yaxis: { ...AXIS, title: "NICV" },
  }), CONFIG);

  // Demodulated class-mean envelopes at the best (k, Q).
  const traces = res.classes.map((c, i) => ({
    type: "scatter", mode: "lines", name: c, x: axis, y: res.best_templates[c],
    line: { color: colorFor(i), width: 1.4 },
  }));
  Plotly.react("sweepTemplates", traces, baseLayout({
    xaxis: { ...AXIS, title: "sample (full trace)" }, yaxis: { ...AXIS, title: "envelope |CWT|" },
  }), CONFIG);

  $("#sweepInfo").textContent =
    `${res.n_recordings} recordings · ${res.classes.length} classes · best k=${b.k}, Q=${b.q}`;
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
