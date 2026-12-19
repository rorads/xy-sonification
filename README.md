# XY Sonification

A data sonification tool that converts quantum physics data (specifically Rabi oscillation patterns) into sound. It lets you explore different methods of sonification in the browser.

**Live: https://sonify.rorads.com/**

![XY Sonification](static/screenshot_audio.png)

## Overview

This application provides multiple sonification strategies to transform data into sound:
- **Sine Wave**: Maps data to simple sine wave tones
- **FM Synthesis**: Uses frequency modulation for more complex sounds
- **Granular Synthesis**: Creates textural sounds from small sound "grains"
- **Harmonic Mapping**: Maps data to harmonic content for rich timbral variations
- **Euclidean Distance**: Sonifies the distance between consecutive data points

Each strategy has its own sliders and a live spectrogram preview; the loaded sound gets a player, a spectrogram and a WAV download. A Data Exploration page shows statistics, a preview table and time-series, scatter and histogram charts.

Currently it's assumed that the X will be time (or analogous), and the Y will be the data to sonify.

## The web app (`web/`)

A static, client-side app: plain HTML, CSS and JavaScript modules, no framework, no build step and no runtime dependencies. Uploaded CSV files are read in the browser and never leave it.

| File | Role |
| --- | --- |
| `web/index.html` | The page, including the How to and About content |
| `web/css/style.css` | Styles; light/dark via `prefers-color-scheme` |
| `web/js/app.js` | Routing (`#/explore`, `#/how-to`, `#/about`), data loading, controls, audio |
| `web/js/dsp.js` | The five strategies, ported line by line from `Sonification.py` |
| `web/js/spectrum.js` | Radix-2 FFT and STFT/dB, matching `librosa.stft` + `amplitude_to_db(ref=np.max)` |
| `web/js/plot.js` | Canvas charts, including a log-frequency spectrogram (magma) |
| `web/js/csv.js`, `wav.js`, `params.js` | CSV parsing, 16-bit WAV encoding, slider definitions |
| `web/js/worker.js`, `render.js` | Synthesis and spectrograms run in a Web Worker |
| `web/data/fig3b_multilevel.csv` | Symlink to the default dataset in `data/` |

### Run locally

Any static file server will do, for example:

```bash
python3 -m http.server 8765 -d web
# open http://localhost:8765/
```

(Opening `index.html` from disk won't work: browsers block module workers and `fetch` on `file://`.)

### Tests

```bash
# JS port vs the numpy original, sample by sample, for every strategy
uv run python scripts/compare_py_js.py

# Browser check (system Chrome via Playwright) against a running server;
# screenshots go to drafts/
uv run --with playwright python web/tests/e2e.py http://localhost:8765/
```

### Hosting

S3 + CloudFront + ACM + Route 53, in Terraform under [`infra/`](infra/README.md). Deploy with `infra/deploy.sh`.

## Data Format

The application expects CSV files with at least two columns:
- The first column is typically a time or x-coordinate value
- The second column is the data to be sonified (typically y-coordinate values)

Example:
```csv
microseconds, optical_contrast
1.500000000000000118e-02, -4.925499858765510774e-01
1.750000000000000167e-02, -4.933005565083004584e-01
2.000000000000000042e-02, -6.617802563678457650e-01
```

The delimiter is detected automatically (comma, semicolon, tab, pipe or whitespace). Rows where either of the first two columns is not numeric are skipped.

## Legacy Streamlit app

The original Streamlit dashboard (`Sonification.py` and `pages/`) is kept for reference and for the numerical comparison above. It was hosted on Streamlit Community Cloud at https://xy-sonification.streamlit.app/; the scheduled workflow that kept it awake has been removed.

<details>
<summary>Running the Streamlit app</summary>

With Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync --python 3.12
uv run streamlit run Sonification.py
# http://localhost:8501
```

Or with Docker: `make up` (see the `Makefile`).

</details>

The `drafting/` directory holds the original experiments and notebook.

## License

MIT

## Contact

[Rory Scott](https://github.com/rorads)
