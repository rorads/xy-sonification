// CSV loading: delimiter sniffing (like pandas read_csv(sep=None)), first row
// as header, and extract_columns(): the first two columns coerced to numbers,
// dropping rows where either is not numeric.

const CANDIDATES = [",", ";", "\t", "|"];

/** Split one line on `sep`, honouring double quotes. */
function splitLine(line, sep) {
  if (sep === null) return line.trim().split(/\s+/);
  const out = [];
  let cur = "", q = false;
  for (let i = 0; i < line.length; i++) {
    const c = line[i];
    if (q) {
      if (c === '"' && line[i + 1] === '"') { cur += '"'; i++; }
      else if (c === '"') q = false;
      else cur += c;
    } else if (c === '"') q = true;
    else if (c === sep) { out.push(cur); cur = ""; }
    else cur += c;
  }
  out.push(cur);
  return out.map((s) => s.trim());
}

/** Pick the delimiter whose per-line count is most consistent and non-zero. */
function sniff(lines) {
  const sample = lines.slice(0, 50);
  let best = null, bestScore = 0;
  for (const sep of CANDIDATES) {
    const counts = sample.map((l) => splitLine(l, sep).length - 1);
    const freq = new Map();
    for (const c of counts) if (c > 0) freq.set(c, (freq.get(c) || 0) + 1);
    for (const [, n] of freq) {
      if (n > bestScore) { bestScore = n; best = sep; }
    }
  }
  return bestScore >= Math.ceil(sample.length / 2) ? best : null;
}

/** Parse CSV text into { columns: string[], rows: string[][], delimiter }. */
export function parseCsv(text) {
  const lines = text.replace(/^﻿/, "").split(/\r\n|\n|\r/).filter((l) => l.trim() !== "");
  if (lines.length === 0) throw new Error("The file is empty.");
  const sep = sniff(lines);
  const columns = splitLine(lines[0], sep);
  const rows = lines.slice(1).map((l) => splitLine(l, sep));
  return { columns, rows, delimiter: sep === null ? "whitespace" : sep };
}

const NUMERIC = /^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$|^[+-]?(inf|infinity)$/i;

/** pd.to_numeric(errors="coerce") for a single cell. */
export function toNumber(s) {
  if (s === undefined) return NaN;
  const t = s.trim();
  if (!NUMERIC.test(t)) return NaN;
  if (/inf/i.test(t)) return t.startsWith("-") ? -Infinity : Infinity;
  return Number(t);
}

/** extract_columns(): first two columns as Float64Arrays, NaN rows dropped. */
export function extractColumns(table) {
  if (table.columns.length < 2) throw new Error("CSV file must have at least two columns");
  const xs = [], ys = [];
  for (const r of table.rows) {
    const x = toNumber(r[0]), y = toNumber(r[1]);
    if (Number.isNaN(x) || Number.isNaN(y)) continue;
    xs.push(x); ys.push(y);
  }
  if (xs.length === 0) throw new Error("Could not extract valid numerical data from the CSV file.");
  return { x: Float64Array.from(xs), y: Float64Array.from(ys) };
}
