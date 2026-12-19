"""Browser check for the static app (Playwright + system Chrome).

    uv run --with playwright python web/tests/e2e.py [BASE_URL] [SHOT_DIR]

Defaults: http://localhost:8765/ and drafts/. Exercises every strategy
(preview + load + playback), the WAV download (compared sample-for-sample
with the Python original), CSV upload, and the exploration charts; fails on
any console error. Screenshots go to SHOT_DIR.
"""

import io
import sys
import wave
import warnings
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8765/"
SHOTS = Path(sys.argv[2] if len(sys.argv) > 2 else ROOT / "drafts")
SHOTS.mkdir(parents=True, exist_ok=True)
CSV = ROOT / "data" / "fig3b_multilevel.csv"

STRATS = ["sine", "fm", "granular", "harmonic", "distance"]
LABELS = ["Sine Wave", "FM Synthesis", "Granular Synthesis", "Harmonic Mapping", "Euclidean Distance"]


def python_reference():
    sys.path.insert(0, str(ROOT))
    import Sonification as S

    x, y = S.extract_columns(S.read_csv_data(str(CSV)))
    return S.sine_wave_strategy(x, y, tone_duration=0.05, min_freq=220, max_freq=880).astype(np.int16)


def canvas_has_ink(page, selector):
    """True if the canvas has been drawn with more than one colour."""
    return page.eval_on_selector(
        selector,
        """c => { if (!c.width) return false;
             const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
             const seen = new Set(); for (let i = 0; i < d.length; i += 4 * 97) seen.add(d[i] << 16 | d[i+1] << 8 | d[i+2]);
             return seen.size > 20; }""",
    )


def main():
    errors, results = [], []
    check = lambda name, ok, detail="": results.append((name, bool(ok), detail))  # noqa: E731
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        ctx = browser.new_context(viewport={"width": 1280, "height": 900}, device_scale_factor=1, accept_downloads=True)
        page = ctx.new_page()
        page.on("console", lambda m: m.type == "error" and errors.append(m.text))
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(BASE)
        page.wait_for_function("document.querySelector('#data-status').textContent.includes('395 points')")
        check("default CSV loads", True, page.text_content("#data-status"))

        for sid, label in zip(STRATS, LABELS):
            page.click(f"#tab-{sid}")
            panel = f"#panel-{sid}"
            page.wait_for_function(f"!document.querySelector('{panel} .preview').classList.contains('busy')")
            page.wait_for_timeout(150)
            check(f"{sid}: preview plot", canvas_has_ink(page, f"{panel} canvas"))
            page.click(f"{panel} button.load")
            page.wait_for_function(f"document.querySelector('#current-title').textContent.endsWith('{label}')")
            page.wait_for_function("document.querySelector('#audio').readyState >= 1")
            dur = page.eval_on_selector("#audio", "a => a.duration")
            check(f"{sid}: audio generated", dur > 1, f"{dur:.2f}s")
            check(f"{sid}: current spectrogram", canvas_has_ink(page, "#current-spec"))
            if sid == "sine":
                page.screenshot(path=str(SHOTS / "desktop-playground.png"), full_page=True)
                played = page.evaluate(
                    "async () => { const a = document.querySelector('#audio'); await a.play();"
                    " await new Promise(r => setTimeout(r, 600)); a.pause(); return a.currentTime; }"
                )
                check("playback advances", played > 0.2, f"currentTime {played:.2f}s")
                with page.expect_download() as dl:
                    page.click("#download")
                path = dl.value.path()
                with wave.open(str(path)) as w:
                    params = (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes())
                    js = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
                ref = python_reference()
                check("download is a valid WAV", params[:3] == (1, 2, 22050), f"{dl.value.suggested_filename} {params}")
                diff = int(np.max(np.abs(js.astype(int) - ref.astype(int)))) if js.shape == ref.shape else None
                check("download == Python int16 output", diff == 0, f"max diff {diff}, {len(js)} samples")

        # Slider changes re-render the preview.
        page.click("#tab-fm")
        page.fill("#fm-carrierFreq", "800")
        page.dispatch_event("#fm-carrierFreq", "input")
        page.wait_for_timeout(400)
        check("slider updates value", page.text_content("#panel-fm output[for=fm-carrierFreq]") == "800")

        # Upload the default CSV through the file input.
        page.uncheck("#use-default")
        page.wait_for_selector("#upload", state="visible")
        page.set_input_files("#upload", str(CSV))
        page.wait_for_function("document.querySelector('#data-status').textContent.includes('fig3b_multilevel.csv') && !document.querySelector('#data-status').textContent.includes('data/')")
        check("upload parses", True, page.text_content("#data-status"))
        page.click("#tab-harmonic")
        page.click("#panel-harmonic button.load")
        page.wait_for_function("document.querySelector('#current-title').textContent.endsWith('Harmonic Mapping')")
        check("upload -> audio", page.eval_on_selector("#audio", "a => !!a.src"))

        # Exploration page.
        page.goto(BASE + "#/explore")
        page.wait_for_selector("#stats li")
        check("explore stats", "395" in page.text_content("#stats"))
        for v in ["ts", "scatter", "hist"]:
            page.click(f"#viz-tabs button[data-viz={v}]")
            check(f"explore chart {v}", canvas_has_ink(page, "#viz"))
            if v == "ts":
                page.screenshot(path=str(SHOTS / "desktop-explore.png"), full_page=True)
        page.goto(BASE + "#/how-to")
        check("how-to page", "Sonification Methods Explained" in page.text_content("#page-how-to"))
        page.goto(BASE + "#/about")
        check("about page", "What is Data Sonification?" in page.text_content("#page-about"))

        # iPhone-sized viewport.
        iphone = {**p.devices["iPhone 13"], "device_scale_factor": 1}
        iphone.pop("default_browser_type", None)
        m = browser.new_context(**iphone)
        mp = m.new_page()
        mp.on("console", lambda msg: msg.type == "error" and errors.append(msg.text))
        mp.on("pageerror", lambda e: errors.append(str(e)))
        mp.goto(BASE)
        mp.wait_for_function("document.querySelector('#data-status').textContent.includes('395 points')")
        mp.click("#tab-fm")
        mp.click("#panel-fm button.load")
        mp.wait_for_function("document.querySelector('#current-title').textContent.endsWith('FM Synthesis')")
        mp.wait_for_timeout(300)
        overflow = mp.evaluate("document.documentElement.scrollWidth - window.innerWidth")
        check("mobile: no horizontal overflow", overflow <= 0, f"{overflow}px")
        check("mobile: preview + current plots", canvas_has_ink(mp, "#panel-fm canvas") and canvas_has_ink(mp, "#current-spec"))
        mp.screenshot(path=str(SHOTS / "iphone-playground.png"), full_page=True)
        mp.goto(BASE + "#/explore")
        mp.wait_for_selector("#stats li")
        mp.wait_for_timeout(200)
        mp.screenshot(path=str(SHOTS / "iphone-explore.png"), full_page=True)
        dark = browser.new_context(viewport={"width": 1280, "height": 900}, device_scale_factor=1, color_scheme="dark")
        dp = dark.new_page()
        dp.on("pageerror", lambda e: errors.append(str(e)))
        dp.goto(BASE)
        dp.wait_for_function("document.querySelector('#data-status').textContent.includes('395 points')")
        dp.click("#tab-granular")
        dp.click("#panel-granular button.load")
        dp.wait_for_function("document.querySelector('#current-title').textContent.endsWith('Granular Synthesis')")
        dp.wait_for_timeout(300)
        dp.screenshot(path=str(SHOTS / "desktop-dark-playground.png"), full_page=True)
        browser.close()

    check("no console errors", not errors, "; ".join(errors[:5]))
    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    print(f"\nscreenshots: {SHOTS}")
    return 0 if all(ok for _, ok, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
