// Minimal canvas charts: line, scatter, histogram and a log-frequency
// spectrogram with a colour bar. Colours come from CSS custom properties so
// the plots follow the light/dark theme.

const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

function theme() {
  return {
    fg: css("--fg"), muted: css("--muted"), grid: css("--grid"), plotBg: css("--plot-bg"),
    font: `12px ${css("--font")}`, titleFont: `600 13px ${css("--font")}`,
  };
}

/** Size the backing store to the CSS box at device-pixel resolution. */
function setup(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(200, canvas.clientWidth), h = Math.max(120, canvas.clientHeight);
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h, dpr };
}

/** Round tick values ("nice numbers") spanning [lo, hi]. */
export function niceTicks(lo, hi, target = 6) {
  if (!(hi > lo)) { const d = Math.abs(lo) || 1; lo -= d / 2; hi += d / 2; }
  const raw = (hi - lo) / target;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw);
  const ticks = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) ticks.push(+v.toPrecision(12));
  return ticks;
}

const fmt = (v) => {
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a >= 1e5 || a < 1e-3) return v.toExponential(1);
  return String(+v.toPrecision(4));
};

function extent(arrs) {
  let lo = Infinity, hi = -Infinity;
  for (const a of arrs) for (const v of a) { if (v < lo) lo = v; if (v > hi) hi = v; }
  return [lo, hi];
}

/** Axes frame, grid, ticks, labels and title. Returns data->pixel mappers. */
function axes(ctx, t, box, { xr, yr, xticks, yticks, xlabel, ylabel, title, xfmt = fmt, yfmt = fmt, ymap, grid = true }) {
  const { l, top, w, h } = box;
  const X = (v) => l + ((v - xr[0]) / (xr[1] - xr[0])) * w;
  const Y = ymap ? (v) => top + h - ymap(v) * h : (v) => top + h - ((v - yr[0]) / (yr[1] - yr[0])) * h;
  ctx.fillStyle = t.plotBg;
  ctx.fillRect(l, top, w, h);
  ctx.font = t.font;
  ctx.lineWidth = 1;
  ctx.fillStyle = t.muted;
  ctx.strokeStyle = t.grid;
  ctx.textAlign = "center"; ctx.textBaseline = "top";
  for (const v of xticks) {
    const px = Math.round(X(v)) + 0.5;
    if (px < l - 1 || px > l + w + 1) continue;
    if (grid) { ctx.beginPath(); ctx.moveTo(px, top); ctx.lineTo(px, top + h); ctx.stroke(); }
    ctx.fillText(xfmt(v), px, top + h + 5);
  }
  ctx.textAlign = "right"; ctx.textBaseline = "middle";
  for (const v of yticks) {
    const py = Math.round(Y(v)) + 0.5;
    if (py < top - 1 || py > top + h + 1) continue;
    if (grid) { ctx.beginPath(); ctx.moveTo(l, py); ctx.lineTo(l + w, py); ctx.stroke(); }
    ctx.fillText(yfmt(v), l - 6, py);
  }
  ctx.strokeStyle = t.muted;
  ctx.strokeRect(l + 0.5, top + 0.5, w - 1, h - 1);
  ctx.fillStyle = t.fg;
  if (xlabel) { ctx.textAlign = "center"; ctx.textBaseline = "bottom"; ctx.fillText(xlabel, l + w / 2, top + h + 38); }
  if (ylabel) {
    ctx.save(); ctx.translate(12, top + h / 2); ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText(ylabel, 0, 0); ctx.restore();
  }
  if (title) { ctx.font = t.titleFont; ctx.textAlign = "center"; ctx.textBaseline = "top"; ctx.fillText(title, l + w / 2, 6); }
  return { X, Y };
}

function legend(ctx, t, box, items) {
  ctx.font = t.font;
  const wMax = Math.max(...items.map((i) => ctx.measureText(i.label).width));
  const bw = wMax + 40, bh = items.length * 18 + 8;
  const x0 = box.l + box.w - bw - 8, y0 = box.top + 8;
  ctx.fillStyle = t.plotBg; ctx.strokeStyle = t.grid;
  ctx.fillRect(x0, y0, bw, bh); ctx.strokeRect(x0 + 0.5, y0 + 0.5, bw, bh);
  items.forEach((it, i) => {
    const y = y0 + 13 + i * 18;
    ctx.strokeStyle = it.color; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(x0 + 8, y); ctx.lineTo(x0 + 28, y); ctx.stroke();
    ctx.fillStyle = t.fg; ctx.textAlign = "left"; ctx.textBaseline = "middle";
    ctx.fillText(it.label, x0 + 34, y);
  });
}

const BOX = (w, h, right = 16) => ({ l: 64, top: 28, w: w - 64 - right, h: h - 28 - 46 });

export function linePlot(canvas, { series, xlabel, ylabel, title }) {
  const { ctx, w, h } = setup(canvas);
  const t = theme(), box = BOX(w, h);
  const xr = extent(series.map((s) => s.x)), yr = extent(series.map((s) => s.y));
  const px = (xr[1] - xr[0]) * 0.05 || 1, py = (yr[1] - yr[0]) * 0.05 || 1;
  const xR = [xr[0] - px, xr[1] + px], yR = [yr[0] - py, yr[1] + py];
  const { X, Y } = axes(ctx, t, box, { xr: xR, yr: yR, xticks: niceTicks(...xR), yticks: niceTicks(...yR), xlabel, ylabel, title });
  ctx.save(); ctx.beginPath(); ctx.rect(box.l, box.top, box.w, box.h); ctx.clip();
  for (const s of series) {
    ctx.strokeStyle = s.color; ctx.lineWidth = 1.5; ctx.beginPath();
    for (let i = 0; i < s.x.length; i++) (i ? ctx.lineTo : ctx.moveTo).call(ctx, X(s.x[i]), Y(s.y[i]));
    ctx.stroke();
  }
  ctx.restore();
  legend(ctx, t, box, series);
}

export function scatterPlot(canvas, { x, y, color, xlabel, ylabel, title }) {
  const { ctx, w, h } = setup(canvas);
  const t = theme(), box = BOX(w, h);
  const xr = extent([x]), yr = extent([y]);
  const px = (xr[1] - xr[0]) * 0.04 || 1, py = (yr[1] - yr[0]) * 0.05 || 1;
  const xR = [xr[0] - px, xr[1] + px], yR = [yr[0] - py, yr[1] + py];
  const { X, Y } = axes(ctx, t, box, { xr: xR, yr: yR, xticks: niceTicks(...xR), yticks: niceTicks(...yR), xlabel, ylabel, title });
  ctx.fillStyle = color; ctx.globalAlpha = 0.6;
  for (let i = 0; i < x.length; i++) { ctx.beginPath(); ctx.arc(X(x[i]), Y(y[i]), 3, 0, 2 * Math.PI); ctx.fill(); }
  ctx.globalAlpha = 1;
}

/** np.histogram(values, bins) counts with edges linspace(min, max, bins+1). */
export function histogramCounts(values, bins) {
  const [lo, hi] = extent([values]);
  const counts = new Array(bins).fill(0);
  const span = hi - lo || 1;
  for (const v of values) counts[Math.min(bins - 1, Math.floor(((v - lo) / span) * bins))]++;
  return { counts, lo, hi: hi > lo ? hi : lo + 1 };
}

export function histogram(canvas, { values, bins = 20, color, xlabel, ylabel, title }) {
  const { ctx, w, h } = setup(canvas);
  const t = theme(), box = BOX(w, h);
  const { counts, lo, hi } = histogramCounts(values, bins);
  const pad = (hi - lo) * 0.05;
  const xR = [lo - pad, hi + pad], yR = [0, Math.max(...counts) * 1.05];
  const { X, Y } = axes(ctx, t, box, { xr: xR, yr: yR, xticks: niceTicks(...xR), yticks: niceTicks(...yR), xlabel, ylabel, title });
  ctx.fillStyle = color; ctx.globalAlpha = 0.7;
  const bw = (hi - lo) / bins;
  counts.forEach((c, i) => {
    const x0 = X(lo + i * bw), x1 = X(lo + (i + 1) * bw);
    ctx.fillRect(x0, Y(c), x1 - x0, Y(0) - Y(c));
  });
  ctx.globalAlpha = 1;
}

// Magma colour map (matplotlib), 9 stops interpolated linearly.
const MAGMA = ["#000004", "#1c1044", "#4f127b", "#812581", "#b5367a", "#e55064", "#fb8761", "#fec287", "#fcfdbf"]
  .map((hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16)));
const LUT = (() => {
  const lut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const p = (i / 255) * (MAGMA.length - 1), k = Math.min(MAGMA.length - 2, Math.floor(p)), f = p - k;
    for (let c = 0; c < 3; c++) lut[i * 3 + c] = MAGMA[k][c] + (MAGMA[k + 1][c] - MAGMA[k][c]) * f;
  }
  return lut;
})();

// librosa's y_axis="log": matplotlib symlog, base 2, linthresh C2 (65.4 Hz), linscale 0.5.
const LINTHRESH = 65.40639132514966, LINSCALE_ADJ = 0.5 / (1 - 1 / 2);
const symlog = (f) => (f <= LINTHRESH ? f * LINSCALE_ADJ : LINTHRESH * (LINSCALE_ADJ + Math.log2(f / LINTHRESH)));
const symlogInv = (v) => (v <= LINTHRESH * LINSCALE_ADJ ? v / LINSCALE_ADJ : LINTHRESH * 2 ** (v / LINTHRESH - LINSCALE_ADJ));

export function spectrogram(canvas, { spec, sampleRate, hop, nFft, samples, title = "Spectrogram" }) {
  const { ctx, w, h, dpr } = setup(canvas);
  const t = theme();
  const narrow = w < 420;
  ctx.font = t.font;
  const box = BOX(w, h, 12 + 12 + 6 + Math.ceil(ctx.measureText("-80 dB").width) + 4);
  const { db, frames, bins } = spec;
  const nyq = sampleRate / 2, vmax = symlog(nyq), binHz = sampleRate / nFft;
  const duration = (samples ?? (frames - 1) * hop) / sampleRate;
  const yticks = [0, 64, 128, 256, 512, 1024, 2048, 4096, 8192].filter((f) => f <= nyq);
  axes(ctx, t, box, {
    xr: [0, duration], yr: [0, nyq], xticks: niceTicks(0, duration, narrow ? 4 : 7), yticks,
    xlabel: "Time (s)", ylabel: "Hz", title, ymap: (f) => symlog(f) / vmax, grid: false,
  });

  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < db.length; i++) { if (db[i] < lo) lo = db[i]; if (db[i] > hi) hi = db[i]; }
  const range = hi - lo || 1;

  // Rasterise at device resolution: each pixel row is one frequency, each
  // column the loudest of the frames it covers.
  const pw = Math.round(box.w * dpr), ph = Math.round(box.h * dpr);
  const img = ctx.createImageData(pw, ph);
  const rowBin = new Int32Array(ph);
  for (let r = 0; r < ph; r++) {
    const f = symlogInv((1 - (r + 0.5) / ph) * vmax);
    rowBin[r] = Math.min(bins - 1, Math.max(0, Math.round(f / binHz)));
  }
  // Frames are centred on t = f*hop/sr; map columns over [0, duration].
  const framesSpan = (duration * sampleRate) / hop;
  for (let c = 0; c < pw; c++) {
    const f0 = Math.min(frames - 1, Math.floor((c / pw) * framesSpan + 0.5));
    const f1 = Math.max(f0 + 1, Math.min(frames, Math.floor(((c + 1) / pw) * framesSpan + 0.5)));
    for (let r = 0; r < ph; r++) {
      const b = rowBin[r];
      let v = -Infinity;
      for (let f = f0; f < f1; f++) { const d = db[f * bins + b]; if (d > v) v = d; }
      const k = Math.round(((v - lo) / range) * 255) * 3, o = (r * pw + c) * 4;
      img.data[o] = LUT[k]; img.data[o + 1] = LUT[k + 1]; img.data[o + 2] = LUT[k + 2]; img.data[o + 3] = 255;
    }
  }
  ctx.putImageData(img, Math.round(box.l * dpr), Math.round(box.top * dpr));
  ctx.strokeStyle = t.muted; ctx.strokeRect(box.l + 0.5, box.top + 0.5, box.w - 1, box.h - 1);

  // Colour bar, labelled like matplotlib's "%+2.0f dB".
  const cx = box.l + box.w + 12, cw = 12;
  const grad = ctx.createLinearGradient(0, box.top + box.h, 0, box.top);
  for (let i = 0; i < MAGMA.length; i++) grad.addColorStop(i / (MAGMA.length - 1), `rgb(${MAGMA[i].join(",")})`);
  ctx.fillStyle = grad; ctx.fillRect(cx, box.top, cw, box.h);
  ctx.strokeRect(cx + 0.5, box.top + 0.5, cw, box.h - 1);
  ctx.font = t.font; ctx.fillStyle = t.muted; ctx.textAlign = "left"; ctx.textBaseline = "middle";
  for (let v = Math.ceil(hi / 10) * 10; v >= lo; v -= narrow ? 20 : 10) {
    const y = box.top + ((hi - v) / range) * box.h;
    ctx.fillText(`${v >= 0 ? "+" : ""}${v.toFixed(0)} dB`, cx + cw + 4, y);
  }
}
