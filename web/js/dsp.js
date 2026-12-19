// Sonification strategies, ported from Sonification.py (numpy) to plain JS.
// Every array op follows numpy's evaluation order so the output matches the
// Python implementation to within a few ulps (see scripts/compare_py_js.py).
// Pure functions, no DOM: used by the Web Worker and by Node for testing.

export const SAMPLE_RATE = 22050;

const TAU = 2 * Math.PI;

/** np.min / np.max over a numeric array. */
function minMax(a) {
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < a.length; i++) {
    const v = a[i];
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  return [lo, hi];
}

/** normalize_data: scale to [minVal, maxVal]; constant input -> midpoint. */
export function normalizeData(data, minVal = 0, maxVal = 1) {
  const [dmin, dmax] = minMax(data);
  const out = new Float64Array(data.length);
  if (dmin === dmax) return out.fill((minVal + maxVal) / 2);
  const range = maxVal - minVal, span = dmax - dmin;
  for (let i = 0; i < data.length; i++) out[i] = minVal + ((data[i] - dmin) * range) / span;
  return out;
}

/** np.linspace(start, stop, num, endpoint=False): t[i] = i * (delta / num) + start. */
function linspaceOpen(start, stop, num) {
  const out = new Float64Array(num);
  const step = (stop - start) / num;
  for (let i = 0; i < num; i++) out[i] = i * step + start;
  return out;
}

/** np.linspace(start, stop, num) with endpoint: last element forced to stop. */
function linspaceClosed(start, stop, num) {
  const out = new Float64Array(num);
  if (num === 1) { out[0] = start; return out; }
  const step = (stop - start) / (num - 1);
  for (let i = 0; i < num; i++) out[i] = i * step + start;
  out[num - 1] = stop;
  return out;
}

/** np.hanning(M), computed the way numpy does (0.5 + 0.5*cos(pi*n/(M-1)), n = 1-M..M-1 step 2). */
export function hanning(M) {
  if (M < 1) return new Float64Array(0);
  if (M === 1) return Float64Array.of(1);
  const out = new Float64Array(M);
  for (let i = 0; i < M; i++) {
    const n = 1 - M + 2 * i;
    out[i] = 0.5 + 0.5 * Math.cos((Math.PI * n) / (M - 1));
  }
  return out;
}

/** The 10% linear fade in/out every tone-based strategy applies. */
function envelope(len) {
  const env = new Float64Array(len).fill(1);
  const fade = Math.trunc(0.1 * len);
  if (fade > 0) {
    const up = linspaceClosed(0, 1, fade), down = linspaceClosed(1, 0, fade);
    env.set(up, 0);
    env.set(down, len - fade);
  }
  return env;
}

/**
 * Shared skeleton of the tone-per-point strategies: one segment per value,
 * each `toneDuration` long, written (not mixed) into the output buffer.
 * `render(i, t, env, seg)` fills `seg` for point i.
 */
function tonePerPoint(n, toneDuration, sampleRate, render) {
  const total = Math.trunc(n * toneDuration * sampleRate);
  const audio = new Float64Array(total);
  for (let i = 0; i < n; i++) {
    const start = Math.trunc(i * toneDuration * sampleRate);
    let end = Math.trunc((i + 1) * toneDuration * sampleRate);
    if (end > total) end = total;
    const len = Math.max(0, end - start);
    const t = linspaceOpen(0, toneDuration, len);
    const env = envelope(len);
    const seg = new Float64Array(len);
    render(i, t, env, seg);
    audio.set(seg.subarray(0, Math.max(0, Math.min(len, total - start))), start);
  }
  return audio;
}

export function sineWave(x, y, { toneDuration = 0.05, minFreq = 220, maxFreq = 880, sampleRate = SAMPLE_RATE } = {}) {
  const freqs = normalizeData(y, minFreq, maxFreq);
  return tonePerPoint(x.length, toneDuration, sampleRate, (i, t, env, seg) => {
    const w = 2 * Math.PI * freqs[i];
    for (let k = 0; k < t.length; k++) seg[k] = 32767 * Math.sin(w * t[k]) * env[k];
  });
}

export function fmSynthesis(x, y, {
  toneDuration = 0.05, carrierFreq = 440, modIndexMin = 1, modIndexMax = 5,
  amplitudeScale = 0.8, sampleRate = SAMPLE_RATE,
} = {}) {
  const modIdx = normalizeData(y, modIndexMin, modIndexMax);
  const wc = 2 * Math.PI * carrierFreq;
  const wm = 2 * Math.PI * (carrierFreq / 2);
  const amp = amplitudeScale * 32767;
  return tonePerPoint(x.length, toneDuration, sampleRate, (i, t, env, seg) => {
    const m = modIdx[i];
    for (let k = 0; k < t.length; k++) {
      const phase = wc * t[k] + m * Math.sin(wm * t[k]);
      seg[k] = amp * Math.sin(phase) * env[k];
    }
  });
}

export function granularSynthesis(x, y, {
  grainSize = 0.02, density = 0.5, amplitudeScale = 0.8, recursionLevel = 0,
  sampleRate = SAMPLE_RATE,
} = {}) {
  const normX = normalizeData(x), normY = normalizeData(y);
  const totalDuration = x.length * grainSize * (1 + density);
  const total = Math.trunc(totalDuration * sampleRate);
  let grainSamples = Math.trunc(grainSize * sampleRate);
  if (grainSamples === 0) grainSamples = 1;
  const win = hanning(grainSamples);

  const positionOf = (xv) => {
    let p = Math.trunc(xv * (total - grainSamples));
    if (p < 0) p = 0;
    if (p >= total) p = total - 1;
    return p;
  };

  // First pass: windowed sine grains, pitch from y, position from x.
  const pass1 = new Float64Array(total);
  const t = linspaceOpen(0, grainSize, grainSamples);
  const amp = amplitudeScale * 32767;
  for (let i = 0; i < normX.length; i++) {
    const freq = 110 + (880 - 110) * normY[i];
    const w = 2 * Math.PI * freq;
    const start = positionOf(normX[i]);
    const n = Math.min(start + grainSamples, total) - start;
    for (let k = 0; k < n; k++) pass1[start + k] += amp * Math.sin(w * t[k]) * win[k];
  }

  let out = pass1;
  // Recursive pass: re-granulate pass 1, reading from a y-chosen offset.
  if (recursionLevel > 0 && total > grainSamples) {
    const pass2 = new Float64Array(total);
    let peak = 0;
    for (let k = 0; k < total; k++) peak = Math.max(peak, Math.abs(pass1[k]));
    let source = pass1;
    if (peak > 1e-6) {
      const f = peak > 30000 ? 30000 / peak : 1.0;
      source = new Float64Array(total);
      for (let k = 0; k < total; k++) source[k] = pass1[k] * f;
    }
    const maxSrc = total - grainSamples;
    for (let i = 0; i < normX.length; i++) {
      const start = positionOf(normX[i]);
      let src = Math.trunc(normY[i] * maxSrc);
      src = Math.max(0, Math.min(src, maxSrc));
      const n = Math.min(start + grainSamples, total) - start;
      for (let k = 0; k < n; k++) {
        const s = src + k < total ? source[src + k] : 0; // zero pad past the end
        pass2[start + k] += s * win[k];
      }
    }
    out = new Float64Array(total);
    const a = 1.0 - recursionLevel;
    for (let k = 0; k < total; k++) out[k] = a * pass1[k] + recursionLevel * pass2[k];
  }

  // Final normalisation: clip-proof loud results, lift near-silent ones.
  let maxAbs = 0;
  for (let k = 0; k < out.length; k++) maxAbs = Math.max(maxAbs, Math.abs(out[k]));
  if (maxAbs > 32767) {
    for (let k = 0; k < out.length; k++) out[k] = (32767 * out[k]) / maxAbs;
  } else if (maxAbs > 0 && maxAbs < 1.0) {
    const g = Math.min(32767 / maxAbs, 5.0);
    for (let k = 0; k < out.length; k++) out[k] *= g;
  }
  return out;
}

export function harmonicMapping(x, y, {
  toneDuration = 0.05, baseFreq = 110, numHarmonics = 8, amplitudeScale = 0.9,
  sampleRate = SAMPLE_RATE,
} = {}) {
  const normY = normalizeData(y);
  const amp = amplitudeScale * 32767;
  return tonePerPoint(x.length, toneDuration, sampleRate, (i, t, env, seg) => {
    const count = Math.max(1, Math.trunc(Math.ceil(normY[i] * numHarmonics)));
    for (let h = 1; h <= count; h++) {
      const w = 2 * Math.PI * (baseFreq * h);
      const ha = 1.0 / h;
      for (let k = 0; k < t.length; k++) seg[k] += ha * Math.sin(w * t[k]);
    }
    const norm = Math.sqrt(count);
    for (let k = 0; k < t.length; k++) {
      const v = amp * (seg[k] / norm) * env[k];
      seg[k] = v > 32767 ? 32767 : v < -32767 ? -32767 : v;
    }
  });
}

export function euclideanDistance(x, y, {
  toneDuration = 0.05, minFreq = 110, maxFreq = 1760, amplitudeScale = 0.8,
  sampleRate = SAMPLE_RATE,
} = {}) {
  const d = new Float64Array(x.length);
  for (let i = 1; i < x.length; i++) {
    const dx = x[i] - x[i - 1], dy = y[i] - y[i - 1];
    d[i] = Math.sqrt(dx * dx + dy * dy);
  }
  const freqs = normalizeData(d, minFreq, maxFreq);
  const amp = amplitudeScale * 32767;
  return tonePerPoint(x.length, toneDuration, sampleRate, (i, t, env, seg) => {
    const w = 2 * Math.PI * freqs[i];
    for (let k = 0; k < t.length; k++) seg[k] = amp * Math.sin(w * t[k]) * env[k];
  });
}

export const STRATEGIES = {
  sine: sineWave,
  fm: fmSynthesis,
  granular: granularSynthesis,
  harmonic: harmonicMapping,
  distance: euclideanDistance,
};
