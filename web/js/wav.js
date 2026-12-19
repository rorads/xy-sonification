// 16-bit mono PCM WAV encoding.
//
// The original app produced two different WAVs from the same samples:
//  - download: audio.astype(np.int16) (truncate toward zero, wrap on overflow)
//  - player:   st.audio() re-scaled that int16 data to a full-scale peak
// toInt16 / peakNormalise reproduce both.

/** numpy float64 -> int16 cast: truncate toward zero, two's-complement wrap. */
export function toInt16(audio) {
  const out = new Int16Array(audio.length);
  for (let i = 0; i < audio.length; i++) out[i] = Math.trunc(audio[i]) | 0; // Int16Array wraps
  return out;
}

/** Streamlit's st.audio normalisation: (x / max|x|) * 32767, then int16. */
export function peakNormalise(pcm) {
  let peak = 0;
  for (let i = 0; i < pcm.length; i++) peak = Math.max(peak, Math.abs(pcm[i]));
  const out = new Int16Array(pcm.length);
  if (peak === 0) return out;
  for (let i = 0; i < pcm.length; i++) out[i] = Math.trunc((pcm[i] / peak) * 32767);
  return out;
}

/** Wrap int16 samples in a RIFF/WAVE container; returns an ArrayBuffer. */
export function encodeWav(pcm, sampleRate) {
  const dataBytes = pcm.length * 2;
  const buf = new ArrayBuffer(44 + dataBytes);
  const v = new DataView(buf);
  const str = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  str(0, "RIFF"); v.setUint32(4, 36 + dataBytes, true); str(8, "WAVE");
  str(12, "fmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, sampleRate, true); v.setUint32(28, sampleRate * 2, true);
  v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  str(36, "data"); v.setUint32(40, dataBytes, true);
  new Int16Array(buf, 44, pcm.length).set(pcm);
  return buf;
}
