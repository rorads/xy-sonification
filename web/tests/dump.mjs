// Render every strategy with the app's default parameters on a CSV and write
// raw float64 samples (and the spectrogram dB of each) for comparison with the
// Python original. Usage: node web/tests/dump.mjs data/fig3b_multilevel.csv OUTDIR
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { parseCsv, extractColumns } from "../js/csv.js";
import { STRATEGIES } from "../js/dsp.js";
import { DEFAULTS } from "../js/params.js";
import { spectrogramDb } from "../js/spectrum.js";

const [csvPath, outDir, extra] = process.argv.slice(2);
mkdirSync(outDir, { recursive: true });
const { x, y } = extractColumns(parseCsv(readFileSync(csvPath, "utf8")));
const runs = Object.entries(DEFAULTS).map(([k, p]) => [k, p]);
// Extra non-default cases exercise branches the defaults skip.
if (extra !== "--defaults-only") {
  runs.push(["granular_recursion", { ...DEFAULTS.granular, recursionLevel: 0.6 }, "granular"]);
  runs.push(["fm_custom", { ...DEFAULTS.fm, toneDuration: 0.13, carrierFreq: 700, modIndexMin: 2.3, modIndexMax: 9.5 }, "fm"]);
  runs.push(["harmonic_custom", { ...DEFAULTS.harmonic, toneDuration: 0.07, baseFreq: 230, numHarmonics: 16 }, "harmonic"]);
}
for (const [name, params, strat] of runs) {
  const audio = STRATEGIES[strat || name](x, y, params);
  writeFileSync(`${outDir}/${name}.f64`, Buffer.from(audio.buffer));
  const { db, frames, bins } = spectrogramDb(audio);
  writeFileSync(`${outDir}/${name}.spec.f32`, Buffer.from(db.buffer));
  console.log(name, audio.length, frames, bins);
}
