// Small radix-2 FFT and an STFT/dB pipeline matching what the original app
// drew with librosa: stft(n_fft=2048, hop=512, periodic Hann, center=True,
// zero padding) then amplitude_to_db(ref=np.max, amin=1e-5, top_db=80).

export const N_FFT = 2048;
export const HOP = 512;

const tables = new Map();

function fftTables(n) {
  let t = tables.get(n);
  if (t) return t;
  const bits = Math.log2(n);
  const rev = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    let r = 0;
    for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b);
    rev[i] = r;
  }
  const cos = new Float64Array(n / 2), sin = new Float64Array(n / 2);
  for (let i = 0; i < n / 2; i++) {
    cos[i] = Math.cos((2 * Math.PI * i) / n);
    sin[i] = -Math.sin((2 * Math.PI * i) / n);
  }
  t = { rev, cos, sin };
  tables.set(n, t);
  return t;
}

/** In-place iterative radix-2 FFT of (re, im); n must be a power of two. */
export function fft(re, im) {
  const n = re.length;
  const { rev, cos, sin } = fftTables(n);
  for (let i = 0; i < n; i++) {
    const j = rev[i];
    if (j > i) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  for (let size = 2; size <= n; size *= 2) {
    const half = size / 2, step = n / size;
    for (let start = 0; start < n; start += size) {
      for (let k = 0; k < half; k++) {
        const wr = cos[k * step], wi = sin[k * step];
        const a = start + k, b = a + half;
        const xr = re[b] * wr - im[b] * wi;
        const xi = re[b] * wi + im[b] * wr;
        re[b] = re[a] - xr; im[b] = im[a] - xi;
        re[a] += xr; im[a] += xi;
      }
    }
  }
}

/**
 * Magnitude spectrogram in dB, relative to its own peak, floored at -80 dB.
 * Returns { db: Float32Array (frames x bins, frame-major), frames, bins }.
 */
export function spectrogramDb(signal, nFft = N_FFT, hop = HOP) {
  const pad = nFft / 2;
  const frames = 1 + Math.floor(signal.length / hop);
  const bins = nFft / 2 + 1;
  const win = new Float64Array(nFft);
  for (let i = 0; i < nFft; i++) win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / nFft);
  const db = new Float32Array(frames * bins);
  const re = new Float64Array(nFft), im = new Float64Array(nFft);
  const amin = 1e-10; // power floor = (1e-5 amplitude)^2
  let peak = 0;
  const power = new Float64Array(frames * bins);
  for (let f = 0; f < frames; f++) {
    const off = f * hop - pad;
    for (let i = 0; i < nFft; i++) {
      const s = off + i;
      re[i] = s >= 0 && s < signal.length ? signal[s] * win[i] : 0;
      im[i] = 0;
    }
    fft(re, im);
    for (let b = 0; b < bins; b++) {
      const p = re[b] * re[b] + im[b] * im[b];
      power[f * bins + b] = p;
      if (p > peak) peak = p;
    }
  }
  const ref = 10 * Math.log10(Math.max(amin, peak));
  let top = -Infinity;
  for (let i = 0; i < power.length; i++) {
    const v = 10 * Math.log10(Math.max(amin, power[i])) - ref;
    db[i] = v;
    if (v > top) top = v;
  }
  const floor = top - 80;
  for (let i = 0; i < db.length; i++) if (db[i] < floor) db[i] = floor;
  return { db, frames, bins };
}
