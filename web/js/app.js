// XY Sonification: page wiring. Synthesis runs in a Web Worker (worker.js);
// this module handles data loading, routing, controls, plots and audio.
import { parseCsv, extractColumns, toNumber } from "./csv.js";
import { STRATEGY_UI, snap } from "./params.js";
import { SAMPLE_RATE } from "./dsp.js";
import { N_FFT, HOP } from "./spectrum.js";
import { spectrogram, linePlot, scatterPlot, histogram } from "./plot.js";
import { toInt16, peakNormalise, encodeWav } from "./wav.js";

const $ = (sel, root = document) => root.querySelector(sel);
const DEFAULT_CSV = "data/fig3b_multilevel.csv";

// --- Compute engine: module worker, with a main-thread fallback -------------
const engine = (() => {
  let worker = null, seq = 0, local = null;
  const pending = new Map();
  try {
    worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
    worker.onmessage = (e) => {
      const p = pending.get(e.data.id);
      if (!p) return;
      pending.delete(e.data.id);
      e.data.error ? p.reject(new Error(e.data.error)) : p.resolve(e.data);
    };
    worker.onerror = (e) => {
      e.preventDefault();
      worker = null;
      for (const [id, p] of pending) { pending.delete(id); run(p.job).then(p.resolve, p.reject); }
    };
  } catch { worker = null; }
  async function run(job) {
    if (worker) {
      const id = ++seq;
      return new Promise((resolve, reject) => { pending.set(id, { resolve, reject, job }); worker.postMessage({ id, ...job }); });
    }
    local ??= await import("./render.js");
    await new Promise((r) => setTimeout(r)); // let the UI paint first
    return local.render(job);
  }
  return { run };
})();

// --- State ------------------------------------------------------------------
const state = {
  data: null,          // { x, y, columns, rows, source }
  dataVersion: 0,
  route: "",
  activeStrategy: STRATEGY_UI[0].id,
  viz: "ts",
  current: null,       // { strategy, spec, samples }
  urls: [],
};
const strategies = new Map(); // id -> { ui, params, result, key, timer, panel, canvas, button }

// --- Data ---------------------------------------------------------------------
function setStatus(text, isError = false) {
  const el = $("#data-status");
  el.textContent = text;
  el.classList.toggle("error", isError);
}

function useData(text, source) {
  const table = parseCsv(text);
  const { x, y } = extractColumns(table);
  state.data = { ...table, x, y, source };
  state.dataVersion++;
  setStatus(`${x.length} points · ${source}`);
  clearCurrent();
  for (const s of strategies.values()) { s.result = null; s.key = null; }
  render();
}

function noData(message, isError = false) {
  state.data = null;
  state.dataVersion++;
  setStatus(message, isError);
  clearCurrent();
  render();
}

async function loadDefault() {
  try {
    const res = await fetch(DEFAULT_CSV);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    useData(await res.text(), DEFAULT_CSV);
  } catch (err) {
    $("#use-default").checked = false;
    $("#upload-wrap").hidden = false;
    noData(`Default data not found (${err.message}). Please upload a CSV file.`, true);
  }
}

async function loadFile(file) {
  try { useData(await file.text(), file.name); }
  catch (err) { noData(`Error reading CSV file: ${err.message}`, true); }
}

function wireDataSource() {
  const box = $("#use-default"), wrap = $("#upload-wrap"), input = $("#upload");
  box.addEventListener("change", () => {
    wrap.hidden = box.checked;
    if (box.checked) loadDefault();
    else if (input.files[0]) loadFile(input.files[0]);
    else noData("Please upload a CSV file or use the default data.");
  });
  input.addEventListener("change", () => { if (input.files[0]) loadFile(input.files[0]); });
}

// --- Strategy panels -------------------------------------------------------------
const decimals = (step) => (String(step).split(".")[1] || "").length;

function buildPanels() {
  const tabs = $("#strategy-tabs"), panels = $("#strategy-panels"), tpl = $("#tpl-panel");
  for (const ui of STRATEGY_UI) {
    const tab = document.createElement("button");
    tab.type = "button";
    tab.setAttribute("role", "tab");
    tab.id = `tab-${ui.id}`;
    tab.textContent = ui.label;
    tab.dataset.strategy = ui.id;
    tab.setAttribute("aria-controls", `panel-${ui.id}`);
    tabs.append(tab);

    const panel = tpl.content.firstElementChild.cloneNode(true);
    panel.id = `panel-${ui.id}`;
    panel.setAttribute("aria-labelledby", tab.id);
    $(".blurb", panel).innerHTML = ui.blurb;
    const params = { ...(ui.fixed || {}) };
    const sliders = $(".sliders", panel);
    for (const p of ui.sliders) {
      params[p.key] = p.value;
      const id = `${ui.id}-${p.key}`;
      const wrap = document.createElement("div");
      wrap.className = "slider";
      wrap.innerHTML = `<div class="slider-head"><label for="${id}"></label><output for="${id}"></output></div>
        <input type="range" id="${id}" min="${p.min}" max="${p.max}" step="${p.step}" value="${p.value}" aria-describedby="${id}-help">
        <p class="help" id="${id}-help"></p>`;
      $("label", wrap).textContent = p.label;
      $(".help", wrap).textContent = p.help;
      const out = $("output", wrap), input = $("input", wrap);
      const show = () => { out.textContent = params[p.key].toFixed(decimals(p.step)); };
      show();
      input.addEventListener("input", () => {
        params[p.key] = snap(p, Number(input.value));
        show();
        schedulePreview(ui.id);
      });
      sliders.append(wrap);
    }
    const button = $("button.load", panel);
    button.textContent = `▶ Load ${ui.label} Audio`;
    button.addEventListener("click", () => loadAudio(ui.id));
    panels.append(panel);
    strategies.set(ui.id, { ui, params, panel, canvas: $("canvas", panel), button, result: null, key: null, timer: 0, token: 0 });
  }
  tabs.addEventListener("click", (e) => {
    const t = e.target.closest("button[data-strategy]");
    if (t) selectStrategy(t.dataset.strategy);
  });
  tabs.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
    const ids = STRATEGY_UI.map((s) => s.id);
    const i = ids.indexOf(state.activeStrategy) + (e.key === "ArrowRight" ? 1 : -1);
    const next = ids[(i + ids.length) % ids.length];
    selectStrategy(next);
    $(`#tab-${next}`).focus();
  });
}

function selectStrategy(id) {
  state.activeStrategy = id;
  for (const [sid, s] of strategies) {
    const on = sid === id;
    s.panel.hidden = !on;
    const tab = $(`#tab-${sid}`);
    tab.setAttribute("aria-selected", String(on));
    tab.tabIndex = on ? 0 : -1;
  }
  const s = strategies.get(id);
  if (s.result && s.key === keyOf(id)) drawPreview(id);
  else schedulePreview(id, 0);
}

const keyOf = (id) => `${state.dataVersion}|${JSON.stringify(strategies.get(id).params)}`;

function job(id) {
  const s = strategies.get(id);
  return { strategy: id, params: { ...s.params }, x: state.data.x, y: state.data.y };
}

function schedulePreview(id, delay = 90) {
  const s = strategies.get(id);
  clearTimeout(s.timer);
  if (!state.data) return;
  s.timer = setTimeout(() => computeFor(id).then(() => drawPreview(id)).catch(showError), delay);
}

/** Compute (or reuse) the result for the strategy's current params. */
async function computeFor(id) {
  const s = strategies.get(id);
  const key = keyOf(id);
  if (s.result && s.key === key) return s.result;
  const token = ++s.token;
  s.panel.querySelector(".preview").classList.add("busy");
  try {
    const result = await engine.run(job(id));
    if (token === s.token && key === keyOf(id)) { s.result = result; s.key = key; }
    return result;
  } finally {
    if (token === s.token) s.panel.querySelector(".preview").classList.remove("busy");
  }
}

function drawPreview(id) {
  const s = strategies.get(id);
  if (!s.result || s.panel.hidden || state.route !== "") return;
  spectrogram(s.canvas, { spec: s.result.spec, sampleRate: SAMPLE_RATE, hop: HOP, nFft: N_FFT, samples: s.result.audio.length });
}

async function loadAudio(id) {
  const s = strategies.get(id);
  if (!state.data) return;
  s.button.disabled = true;
  try {
    const result = await computeFor(id);
    setCurrent(s.ui, result);
    drawPreview(id);
  } catch (err) { showError(err); }
  finally { s.button.disabled = false; }
}

// --- Current audio ----------------------------------------------------------------
function setCurrent(ui, { audio, spec }) {
  for (const u of state.urls) URL.revokeObjectURL(u);
  const pcm = toInt16(audio);
  const download = URL.createObjectURL(new Blob([encodeWav(pcm, SAMPLE_RATE)], { type: "audio/wav" }));
  const play = URL.createObjectURL(new Blob([encodeWav(peakNormalise(pcm), SAMPLE_RATE)], { type: "audio/wav" }));
  state.urls = [download, play];
  state.current = { label: ui.label, spec, samples: audio.length };
  $("#current-title").textContent = `Current Audio: ${ui.label}`;
  const el = $("#audio");
  el.src = play;
  const a = $("#download");
  a.href = download;
  a.download = ui.file;
  a.textContent = `Download ${ui.file}`;
  $("#player").hidden = false;
  $("#player-empty").hidden = true;
  $("#current-spec").hidden = false;
  $("#current-spec-empty").hidden = true;
  drawCurrent();
}

function clearCurrent() {
  for (const u of state.urls) URL.revokeObjectURL(u);
  state.urls = [];
  state.current = null;
  $("#current-title").textContent = "Current Audio";
  $("#audio").removeAttribute("src");
  $("#player").hidden = true;
  $("#player-empty").hidden = false;
  $("#current-spec").hidden = true;
  $("#current-spec-empty").hidden = false;
}

function drawCurrent() {
  if (!state.current || state.route !== "") return;
  spectrogram($("#current-spec"), { spec: state.current.spec, sampleRate: SAMPLE_RATE, hop: HOP, nFft: N_FFT, samples: state.current.samples });
}

function showError(err) {
  console.error(err);
  setStatus(`Error: ${err.message || err}`, true);
}

// --- Data exploration ---------------------------------------------------------------
function renderExplore() {
  const d = state.data;
  if (!d) return;
  const [xmin, xmax] = [Math.min(...d.x), Math.max(...d.x)], [ymin, ymax] = [Math.min(...d.y), Math.max(...d.y)];
  const stats = $("#stats");
  stats.replaceChildren(...[
    ["Number of data points:", String(d.x.length)],
    ["X range:", `[${xmin.toFixed(4)}, ${xmax.toFixed(4)}]`],
    ["Y range:", `[${ymin.toFixed(4)}, ${ymax.toFixed(4)}]`],
    ["Data source:", d.source],
  ].map(([k, v]) => {
    const li = document.createElement("li");
    const b = document.createElement("strong");
    b.textContent = k;
    li.append(b, ` ${v}`);
    return li;
  }));
  // df.head(): first five rows, numbers shown the way pandas prints floats.
  const table = $("#head-table");
  const cell = (tag, text) => { const c = document.createElement(tag); c.textContent = text; return c; };
  const head = document.createElement("tr");
  head.append(cell("th", ""), ...d.columns.map((c) => cell("th", c)));
  const numericCol = d.columns.map((_, j) => d.rows.every((r) => !Number.isNaN(toNumber(r[j]))));
  const rows = d.rows.slice(0, 5).map((r, i) => {
    const tr = document.createElement("tr");
    tr.append(cell("td", String(i)), ...d.columns.map((_, j) =>
      cell("td", numericCol[j] ? toNumber(r[j]).toFixed(6) : (r[j] ?? ""))));
    return tr;
  });
  table.replaceChildren(head, ...rows);
  drawViz();
}

function drawViz() {
  const d = state.data;
  if (!d || state.route !== "explore") return;
  const canvas = $("#viz");
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const [xName, yName] = d.columns;
  if (state.viz === "ts") {
    const idx = Float64Array.from(d.x, (_, i) => i);
    linePlot(canvas, {
      series: [{ x: idx, y: d.x, color: css("--series-1"), label: xName }, { x: idx, y: d.y, color: css("--series-2"), label: yName }],
      xlabel: "Time (index)", ylabel: "Value", title: "Time Series Plot of Data",
    });
  } else if (state.viz === "scatter") {
    scatterPlot(canvas, { x: d.x, y: d.y, color: css("--scatter"), xlabel: xName, ylabel: yName, title: "Scatter Plot of Data" });
  } else {
    histogram(canvas, { values: d.y, bins: 20, color: css("--hist"), xlabel: yName, ylabel: "Frequency", title: `Histogram of ${yName}` });
  }
}

function wireViz() {
  $("#viz-tabs").addEventListener("click", (e) => {
    const t = e.target.closest("button[data-viz]");
    if (!t) return;
    state.viz = t.dataset.viz;
    for (const b of $("#viz-tabs").children) b.setAttribute("aria-selected", String(b === t));
    drawViz();
  });
}

// --- Routing and redraws ---------------------------------------------------------------
function render() {
  const route = state.route;
  for (const sec of document.querySelectorAll(".page")) sec.hidden = sec.dataset.page !== route;
  for (const a of document.querySelectorAll(".top nav a")) {
    if (a.dataset.route === route) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
  $("#data-source").hidden = !(route === "" || route === "explore");
  for (const el of document.querySelectorAll(".needs-data")) el.hidden = !state.data;
  const titles = { "": "Data Sonification Playground", explore: "Data Exploration", "how-to": "How to Use", about: "About" };
  document.title = route ? `${titles[route]} · XY Sonification` : titles[""];
  if (!state.data) return;
  if (route === "") {
    drawCurrent();
    selectStrategy(state.activeStrategy);
  } else if (route === "explore") renderExplore();
}

function onRoute() {
  const r = location.hash.replace(/^#\/?/, "");
  state.route = ["explore", "how-to", "about"].includes(r) ? r : "";
  render();
  window.scrollTo(0, 0);
}

function redraw() {
  if (state.route === "") { drawCurrent(); drawPreview(state.activeStrategy); }
  else if (state.route === "explore") drawViz();
}

let lastWidth = 0, raf = 0;
new ResizeObserver(([entry]) => {
  const w = Math.round(entry.contentRect.width);
  if (w === lastWidth) return;
  lastWidth = w;
  cancelAnimationFrame(raf);
  raf = requestAnimationFrame(redraw);
}).observe($("main"));
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redraw);

buildPanels();
wireDataSource();
wireViz();
window.addEventListener("hashchange", onRoute);
onRoute();
loadDefault();
