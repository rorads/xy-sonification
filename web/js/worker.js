// Synthesis + spectrogram off the main thread.
// In:  { id, strategy, params, x, y }   Out: { id, audio, spec } or { id, error }
import { render } from "./render.js";

self.onmessage = (e) => {
  const { id } = e.data;
  try {
    const out = render(e.data);
    self.postMessage({ id, ...out }, [out.audio.buffer, out.spec.db.buffer]);
  } catch (err) {
    self.postMessage({ id, error: String(err && err.message || err) });
  }
};
