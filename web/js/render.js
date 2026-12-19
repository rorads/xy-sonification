// One render job: run a strategy and compute its spectrogram. Shared by the
// worker and the main-thread fallback.
import { STRATEGIES } from "./dsp.js";
import { spectrogramDb } from "./spectrum.js";

export function render({ strategy, params, x, y }) {
  const fn = STRATEGIES[strategy];
  if (!fn) throw new Error(`Unknown strategy ${strategy}`);
  const audio = fn(x, y, params);
  const spec = spectrogramDb(audio);
  return { audio, spec };
}
