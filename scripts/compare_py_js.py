"""Compare the JS port (web/js) against the original numpy implementation.

Renders every strategy with the app's default slider values (plus a few
non-default cases) on data/fig3b_multilevel.csv in both languages, then
reports sample-level differences, the int16 WAV difference, and the
spectrogram dB difference against librosa.

    uv run python scripts/compare_py_js.py
"""

import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import librosa  # noqa: E402

import Sonification as S  # noqa: E402  (Streamlit calls at import are harmless)

CSV = ROOT / "data" / "fig3b_multilevel.csv"
df = S.read_csv_data(str(CSV))
x, y = S.extract_columns(df)

# Exactly the arguments the Streamlit callbacks pass with default sliders.
CASES = {
    "sine": lambda: S.sine_wave_strategy(x, y, tone_duration=0.05, min_freq=220, max_freq=880),
    "fm": lambda: S.fm_synthesis_strategy(
        x, y, tone_duration=0.05, carrier_freq=440, mod_index_min=1.0, mod_index_max=5.0, amplitude_scale=0.8
    ),
    "granular": lambda: S.granular_synthesis_strategy(x, y, grain_size=0.02, density=0.5, recursion_level=0.0),
    "harmonic": lambda: S.harmonic_mapping_strategy(x, y, tone_duration=0.05, base_freq=110, num_harmonics=8),
    "distance": lambda: S.euclidean_distance_strategy(x, y, tone_duration=0.05, min_freq=110, max_freq=1760),
    "granular_recursion": lambda: S.granular_synthesis_strategy(
        x, y, grain_size=0.02, density=0.5, recursion_level=0.6
    ),
    "fm_custom": lambda: S.fm_synthesis_strategy(
        x, y, tone_duration=0.13, carrier_freq=700, mod_index_min=2.3, mod_index_max=9.5, amplitude_scale=0.8
    ),
    "harmonic_custom": lambda: S.harmonic_mapping_strategy(x, y, tone_duration=0.07, base_freq=230, num_harmonics=16),
}


def spec_db(audio):
    return librosa.amplitude_to_db(np.abs(librosa.stft(audio)), ref=np.max)


def main():
    out = Path(tempfile.mkdtemp(prefix="xy-compare-"))
    subprocess.run(["node", str(ROOT / "web/tests/dump.mjs"), str(CSV), str(out)], check=True, capture_output=True)
    print(f"{len(x)} points from {CSV.name}\n")
    hdr = f"{'case':<20}{'samples':>9}{'max |diff|':>12}{'rel to peak':>13}{'exact %':>9}{'int16 diff':>11}{'spec dB diff':>14}"
    print(hdr)
    print("-" * len(hdr))
    ok = True
    for name, fn in CASES.items():
        py = fn()
        js = np.fromfile(out / f"{name}.f64", dtype=np.float64)
        if py.shape != js.shape:
            print(f"{name:<20} LENGTH MISMATCH py={py.shape} js={js.shape}")
            ok = False
            continue
        d = np.abs(py - js)
        peak = np.max(np.abs(py)) or 1.0
        exact = 100.0 * np.mean(py == js)
        i16 = np.max(np.abs(py.astype(np.int16).astype(int) - np.trunc(js).astype(np.int16).astype(int)))
        js_spec = np.fromfile(out / f"{name}.spec.f32", dtype=np.float32)
        ps = spec_db(py)
        js_spec = js_spec.reshape(ps.shape[1], ps.shape[0]).T
        sd = np.max(np.abs(ps - js_spec))
        print(f"{name:<20}{len(py):>9}{d.max():>12.3e}{d.max() / peak:>13.2e}{exact:>9.2f}{i16:>11}{sd:>14.2e}")
        ok &= d.max() / peak < 1e-9 and i16 <= 1
    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
