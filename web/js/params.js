// Strategy metadata: tab labels, blurbs, slider ranges/defaults/steps and help
// text, copied from the Streamlit app (Sonification.py).

export const STRATEGY_UI = [
  {
    id: "sine",
    label: "Sine Wave",
    file: "sine_wave_sonification.wav",
    blurb: "Imagine reading the data points like musical notes on a scale. Higher data values correspond to higher pitched notes, creating a simple melody from the data.",
    sliders: [
      { key: "toneDuration", label: "Tone Duration (seconds)", min: 0.01, max: 0.2, value: 0.05, step: 0.01,
        help: "Controls how long each data point sounds. Shorter durations create more staccato sounds, while longer durations create smoother transitions." },
      { key: "minFreq", label: "Minimum Frequency (Hz)", min: 50, max: 500, value: 220, step: 10,
        help: "The lowest frequency that will be used in the sonification. 220 Hz is approximately A3 on a piano." },
      { key: "maxFreq", label: "Maximum Frequency (Hz)", min: 200, max: 2000, value: 880, step: 50,
        help: "The highest frequency that will be used in the sonification. 880 Hz is approximately A5 on a piano." },
    ],
  },
  {
    id: "fm",
    label: "FM Synthesis",
    file: "fm_synthesis_sonification.wav",
    blurb: "Think of a base musical tone that gets 'wobbled' or warped. The data values control how much wobble is applied, making the sound richer or more complex.",
    fixed: { amplitudeScale: 0.8 },
    sliders: [
      { key: "toneDuration", label: "Tone Duration (seconds)", min: 0.01, max: 0.2, value: 0.05, step: 0.01,
        help: "Controls how long each data point sounds. Shorter durations create more percussive sounds, while longer durations allow hearing the modulation effects more clearly." },
      { key: "carrierFreq", label: "Carrier Frequency (Hz)", min: 20, max: 1000, value: 440, step: 20,
        help: "The base frequency that gets modulated. This is the primary pitch you hear. 440 Hz is A4 (concert A)." },
      { key: "modIndexMin", label: "Min Modulation Index", min: 0.1, max: 5.0, value: 1.0, step: 0.1,
        help: "The minimum amount of frequency modulation. Lower values create more subtle timbral variations." },
      { key: "modIndexMax", label: "Max Modulation Index", min: 1.0, max: 10.0, value: 5.0, step: 0.5,
        help: "The maximum amount of frequency modulation. Higher values create more dramatic timbral changes and complex sounds." },
    ],
  },
  {
    id: "granular",
    label: "Granular Synthesis",
    file: "granular_synthesis_sonification.wav",
    blurb: "This method breaks the data into tiny sound fragments or 'grains'. Data points influence the pitch of these grains, which are then scattered over time to create a textured soundscape.",
    sliders: [
      { key: "grainSize", label: "Grain Size (seconds)", min: 0.005, max: 0.1, value: 0.02, step: 0.005,
        help: "Controls the duration of each sound 'grain'. Smaller grains create more textural, cloud-like sounds. Larger grains create more distinct, recognizable tones." },
      { key: "density", label: "Grain Density", min: 0.1, max: 1.0, value: 0.5, step: 0.1,
        help: "Controls how much the grains overlap. Higher values create denser, more continuous textures. Lower values create more sparse, distinct grains." },
      { key: "recursionLevel", label: "Recursion Level", min: 0.0, max: 1.0, value: 0.0, step: 0.05,
        help: "Controls the amount of recursive granulation. 0 is standard granular synthesis, 1 uses only the second pass. Intermediate values mix the two." },
    ],
  },
  {
    id: "harmonic",
    label: "Harmonic Mapping",
    file: "harmonic_mapping_sonification.wav",
    blurb: "Like adjusting the overtones of an instrument to change its sound colour, this strategy uses data to shape the harmonic content (timbre) of a base frequency.",
    sliders: [
      { key: "toneDuration", label: "Tone Duration (seconds)", min: 0.01, max: 0.2, value: 0.05, step: 0.01,
        help: "Controls how long each data point sounds. Longer durations allow better perception of the harmonic content." },
      { key: "baseFreq", label: "Base Frequency (Hz)", min: 50, max: 440, value: 110, step: 10,
        help: "The fundamental frequency upon which harmonics are built. 110 Hz is approximately A2 on a piano." },
      { key: "numHarmonics", label: "Number of Harmonics", min: 2, max: 16, value: 8, step: 1,
        help: "Controls how many harmonic overtones are included. More harmonics create richer, more complex timbres." },
    ],
  },
  {
    id: "distance",
    label: "Euclidean Distance",
    file: "euclidean_distance_sonification.wav",
    blurb: "This approach listens to the <em>change</em> between data points, not their absolute value. Larger jumps or differences in the data create higher-pitched sounds, highlighting volatility.",
    sliders: [
      { key: "toneDuration", label: "Tone Duration (seconds)", min: 0.01, max: 0.2, value: 0.05, step: 0.01,
        help: "Controls how long each data point sounds. Shorter durations emphasize rapid changes in the data." },
      { key: "minFreq", label: "Minimum Frequency (Hz)", min: 20, max: 500, value: 110, step: 10,
        help: "The frequency used for the smallest distances between data points. 110 Hz is approximately A2 on a piano." },
      { key: "maxFreq", label: "Maximum Frequency (Hz)", min: 50, max: 2000, value: 1760, step: 50,
        help: "The frequency used for the largest distances between data points. 1760 Hz is approximately A6 on a piano." },
    ],
  },
];

/** Default parameter set per strategy, as passed by the app's callbacks. */
export const DEFAULTS = Object.fromEntries(
  STRATEGY_UI.map((s) => [s.id, { ...Object.fromEntries(s.sliders.map((p) => [p.key, p.value])), ...(s.fixed || {}) }]),
);

/** Slider values are snapped to min + k*step like Streamlit; avoid 0.30000000000000004. */
export function snap(p, raw) {
  const decimals = (String(p.step).split(".")[1] || "").length;
  const k = Math.round((raw - p.min) / p.step);
  const v = Math.min(p.max, Math.max(p.min, p.min + k * p.step));
  return Number(v.toFixed(decimals));
}
