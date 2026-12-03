"""Browser tests of the application page, in headless Chrome.

They run only when ``BAYMORPH_BROWSER_TESTS=1`` is set, ``websocket-client``
is installed and Chrome is found (see ``tests/app_browser.py``); otherwise the
module is skipped. Screenshots go to ``$BAYMORPH_BROWSER_SHOTS`` when it is
set, else to a temporary folder.

The server runs in this process on port 0, in a temporary project holding the
packaged example configuration (edited by text, comments kept) and a small
synthetic FITS image. No fit runs: the job runner starts a fake child that
follows a plan written by the test (lines to print, products to write, exit
code, and a release file it waits for), and the engine's product loaders are
replaced by synthetic products built from a real ``InferenceResult``. Every
other engine function is the real one.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import textwrap
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

import baymorph
from baymorph.app import engine, jobs
from baymorph.app import server as server_module
from baymorph.fitting import fast
from baymorph.models import get_model
from baymorph.pipeline.outputs import pipeline_paths
from baymorph.results.fit import RealFitProducts
from baymorph.results.inference import InferenceResult
from baymorph.results.samples import PosteriorSamples
from baymorph.runner import BayMorphRunner

if os.environ.get("BAYMORPH_BROWSER_TESTS") != "1":
    pytest.skip(
        "The browser tests run with BAYMORPH_BROWSER_TESTS=1.",
        allow_module_level=True,
    )

pytest.importorskip("websocket")

from app_browser import Browser, find_chrome  # noqa: E402

if find_chrome() is None:
    pytest.skip("Chrome is not installed.", allow_module_level=True)

EXAMPLE_CONFIG = (
    Path(baymorph.__file__).resolve().parent
    / "resources"
    / "configs"
    / "simulated_galaxy.yaml"
)
MODEL = "single_sersic"
IMAGE_ROWS, IMAGE_COLUMNS = 64, 96
SOURCE_X, SOURCE_Y, SOURCE_SIDE, SOURCE_VALUE = 8, 4, 8, 100.0
TARGET_X, TARGET_Y, CUTOUT_SIZE = 12, 8, 15
CUTOUT_X, CUTOUT_Y = TARGET_X - CUTOUT_SIZE // 2, TARGET_Y - CUTOUT_SIZE // 2
# Header values with more than four significant digits: the page shows them
# as written, never rounded.
HEADER_GAIN, HEADER_EXPOSURE_TIME = 1.23456, 1234.5678
FAST_FLAGS = [
    fast.FLAG_PARETO,
    fast.FLAG_EFFECTIVE_SAMPLE_SIZE_CATASTROPHIC,
    fast.FLAG_SEVERAL_MODES,
    fast.FLAG_HESSIAN,
    fast.FLAG_OPTIMIZER,
    fast.FLAG_HESSIAN_SUPPORT,
    fast.FLAG_INTERVALS_IMPRECISE,
    fast.FLAG_OUTSIDE_EXTENSION_DOMAIN,
]
REUSED_LINE = "✓ Accepted fit of model 'single_sersic' reused"
UNRELIABLE_TEXT = (
    "finished, the fast posterior is unreliable: for that target, run the "
    "evidence mode"
)

STATE = "window.__baymorph.store.get()"
INSPECTOR = '[data-region="inspector"]'

CHILD_SCRIPT = textwrap.dedent(
    """\
    import json
    import sys
    import time
    from pathlib import Path

    plan = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))

    for model in plan["models"]:
        Path(model["complete"]).unlink(missing_ok=True)

    for line in plan["lines_before"]:
        print(line, flush=True)

    if plan["wait"]:
        release = Path(plan["release"])
        deadline = time.monotonic() + 120.0

        while not release.exists():
            if time.monotonic() > deadline:
                print("The release file never came.", flush=True)
                sys.exit(1)

            time.sleep(0.02)

    for line in plan["lines"]:
        print(line, flush=True)

    if plan["write"] is not None:
        for model in plan["models"]:
            summary = Path(model["fit_summary"])
            summary.parent.mkdir(parents=True, exist_ok=True)
            summary.write_text(json.dumps(model["summary"]), encoding="utf-8")
            Path(model["complete"]).write_text(
                json.dumps(model["marker"]), encoding="utf-8"
            )

    sys.exit(plan["exit_code"])
    """
)

# The flagged rectangle of every element that reaches past the right edge of
# its window, after clipping by every ancestor whose overflow is not visible.
OVERFLOW = """
((win) => {
  const doc = win.document;
  const limit = win.innerWidth + 1;
  const found = [];
  for (const element of doc.body.querySelectorAll("*")) {
    const style = win.getComputedStyle(element);
    if (style.display === "none" || style.visibility === "hidden") continue;
    const box = element.getBoundingClientRect();
    if (box.width === 0 && box.height === 0) continue;
    let left = box.left;
    let right = box.right;
    for (let parent = element.parentElement; parent; parent = parent.parentElement) {
      const outer = win.getComputedStyle(parent);
      if (outer.overflowX !== "visible" || outer.overflowY !== "visible") {
        const clip = parent.getBoundingClientRect();
        left = Math.max(left, clip.left);
        right = Math.min(right, clip.right);
      }
    }
    if (right > left && right > limit) {
      const name = element.tagName.toLowerCase();
      const marks = ["region", "component", "fn", "out", "field", "ctl"]
        .filter((key) => element.dataset[key] !== undefined)
        .map((key) => key + "=" + element.dataset[key]);
      found.push(name + "[" + marks.join(",") + "." + element.className + "] right " +
        Math.round(right));
    }
  }
  const scroll = doc.documentElement.scrollWidth;
  if (scroll > win.innerWidth) found.push("scrollWidth " + scroll);
  return found.slice(0, 12);
})(%s)
"""

# Whether the narrow notice is shown inside the given window.
NARROW_SHOWN = """
((win) => {
  const notice = win.document.querySelector('[data-out="narrow-notice"]');
  if (notice === null) return false;
  const style = win.getComputedStyle(notice);
  const box = notice.getBoundingClientRect();
  return style.display !== "none" && style.visibility !== "hidden" &&
    box.width > 0 && box.height > 0 && box.left >= 0 && box.right <= win.innerWidth + 1;
})(%s)
"""

# The geometry of the first panel the centre shows, its pixels in the top
# colour of the current map (centroid in CSS px of the panel), and the canvas
# colours at the centres of the image pixels (11, 7) and (70, 50).
PANEL = """
(async () => {
  const viewer = await import("/js/components/viewer.js");
  const maps = await (await fetch("/maps/bm_maps.json")).json();
  const state = window.__baymorph.store.get();
  const [panel] = viewer.currentPanels();
  if (panel === undefined) return null;
  const top = maps.maps[state.ui.map].hex256[255].toLowerCase();
  const rgb = [1, 3, 5].map((index) => parseInt(top.slice(index, index + 2), 16));
  const canvas = panel.element;
  const box = canvas.getBoundingClientRect();
  const context = canvas.getContext("2d");
  const pixels = context.getImageData(0, 0, canvas.width, canvas.height);
  let count = 0;
  let sumX = 0;
  let sumY = 0;
  for (let y = 0; y < canvas.height; y += 1) {
    for (let x = 0; x < canvas.width; x += 1) {
      const at = 4 * (y * canvas.width + x);
      const data = pixels.data;
      if (data[at] === rgb[0] && data[at + 1] === rgb[1] && data[at + 2] === rgb[2]) {
        count += 1;
        sumX += x;
        sumY += y;
      }
    }
  }
  const ratioX = canvas.width / box.width;
  const ratioY = canvas.height / box.height;
  const point = (x, y) => {
    const at = viewer.imageToScreen(panel.transform, x, y, panel);
    return {x: box.left + at.x, y: box.top + at.y};
  };
  const colourAt = (x, y) => {
    const at = viewer.imageToScreen(panel.transform, x, y, panel);
    const sample = canvas.getContext("2d").getImageData(
      Math.floor(at.x * ratioX), Math.floor(at.y * ratioY), 1, 1).data;
    return [sample[0], sample[1], sample[2]];
  };
  return {
    name: panel.name,
    top: rgb,
    count: count,
    centroid: count ? {x: sumX / count / ratioX, y: sumY / count / ratioY} : null,
    size: {width: box.width, height: box.height},
    source: point(11, 7),
    sourceColour: colourAt(11, 7),
    background: point(70, 50),
    backgroundColour: colourAt(70, 50),
  };
})()
"""


# -- the project, the fake child and the synthetic products --------------------


def _replace_once(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, old
    return text.replace(old, new, 1)


def galaxy_text() -> str:
    """The packaged example, fitted to the synthetic image, comments kept."""
    text = EXAMPLE_CONFIG.read_text(encoding="utf-8")

    for old, new in (
        ("  name: simulated_galaxy\n", "  name: galaxy\n"),
        (
            "  image_path: runs/simulated_galaxy/input/simulated_galaxy.fits\n",
            "  image_path: data/galaxy.fits\n",
        ),
        (
            "  target_position:\n    x: 100\n    y: 100\n",
            f"  target_position:\n    x: {TARGET_X}\n    y: {TARGET_Y}\n",
        ),
        (
            "    size: 201\n",
            f"    size: {CUTOUT_SIZE}\n",
        ),
    ):
        text = _replace_once(text, old, new)

    assert "#" in text
    return text


def _write_image(path: Path) -> None:
    data = np.zeros((IMAGE_ROWS, IMAGE_COLUMNS), dtype=np.float32)
    data[
        SOURCE_Y : SOURCE_Y + SOURCE_SIDE, SOURCE_X : SOURCE_X + SOURCE_SIDE
    ] = SOURCE_VALUE
    header = fits.Header()
    header["GAIN"] = HEADER_GAIN
    header["EXPTIME"] = HEADER_EXPOSURE_TIME
    fits.PrimaryHDU(data, header=header).writeto(path)


def _synthetic_products(project: Path) -> tuple[RealFitProducts, SimpleNamespace]:
    """Fit and preparation products on the cutout of the synthetic image."""
    with fits.open(project / "data" / "galaxy.fits") as stored:
        image = np.asarray(stored[0].data, dtype=float)

    cutout = image[
        CUTOUT_Y : CUTOUT_Y + CUTOUT_SIZE, CUTOUT_X : CUTOUT_X + CUTOUT_SIZE
    ].copy()
    mask = np.zeros(cutout.shape, dtype=bool)
    mask[0, :4] = True
    mask[11:14, 11:14] = True
    model = 0.96 * cutout
    residual = cutout - model
    names = [*get_model(MODEL).parameter_names, "background_level"]
    centres = {
        "flux": 6400.0,
        "re": 3.0,
        "n": 1.2,
        "q": 0.9,
        "theta": 0.4,
        "x0": TARGET_X - 0.5,
        "y0": TARGET_Y - 0.5,
        "background_level": 0.0,
    }
    rng = np.random.default_rng(5)
    samples = np.column_stack(
        [rng.normal(centres[name], 0.02 * abs(centres[name]) + 0.01, 2000)
         for name in names]
    )
    posterior = InferenceResult(
        PosteriorSamples(samples, rng.uniform(0.5, 1.0, 2000), names),
        diagnostics={"modes": [{"weight": 1.0}]},
    )
    fit = RealFitProducts(
        posterior=posterior,
        best_parameters=dict(centres),
        best_model_image=model,
        residual=residual,
        norm_residual=np.where(mask, np.nan, residual / 2.0),
        chi2=210.4,
        ndof=204,
        reduced_chi2=210.4 / 204,
        model_name=MODEL,
    )
    prepared = SimpleNamespace(
        prepared_data=cutout,
        fitting_mask=mask,
        cutout_bounds={
            "xmin": CUTOUT_X,
            "xmax": CUTOUT_X + CUTOUT_SIZE,
            "ymin": CUTOUT_Y,
            "ymax": CUTOUT_Y + CUTOUT_SIZE,
        },
    )
    return fit, prepared


def _summary(mode: str, write: str) -> dict:
    """fit_summary.json of a fake fit, in the package's shape."""
    reliable = write == "complete"
    return {
        "chi2": 210.4,
        "ndof": 204,
        "reduced_chi2": 210.4 / 204,
        "logz": None,
        "logzerr": None,
        "evidence_method": None,
        "inference": {
            "mode": mode,
            "evidence": None,
            "reliable": reliable,
            "flags": [] if reliable else [fast.FLAG_SEVERAL_MODES],
            "pareto_k": 0.31,
            "effective_sample_size": 1520.0,
            "calls": 4200,
            "seconds": 12.5,
        },
        "likelihood": None,
        "prior_boundary_diagnostics": {
            "status": "clear",
            "flagged_parameters": [],
            "evidence_prior_sensitivity_warning": False,
            "parameters": {},
            "not_evaluated_parameters": [],
            "prior_data_conflict": {
                "status": "not_evaluated",
                "flagged_parameters": [],
                "parameters": {},
                "not_evaluated_parameters": [],
            },
        },
    }


class Harness:
    """The plan of the next fake child, and the release file it waits for."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.release_file = folder / "release"
        self.plans = 0
        self.plan()

    def plan(
        self,
        *,
        exit_code: int = 0,
        lines: tuple[str, ...] = ("Fitting model 'single_sersic'", "fit done"),
        lines_before: tuple[str, ...] = (),
        write: str | None = "complete",
        wait: bool = False,
    ) -> None:
        """Set what the next child does."""
        self.release_file.unlink(missing_ok=True)
        self.settings = {
            "exit_code": exit_code,
            "lines": list(lines),
            "lines_before": list(lines_before),
            "write": write,
            "wait": wait,
        }

    def release(self) -> None:
        """Let a waiting child go on."""
        self.release_file.write_text("go", encoding="utf-8")

    def job_file(self, config: Path, mode: str) -> Path:
        """Write the plan of one run, with its output paths."""
        runner = BayMorphRunner(config, verbose=False)
        runner.set_inference_mode(mode)
        mapping = runner.config
        paths = pipeline_paths(mapping)["fits"]
        write = self.settings["write"]
        models = []

        for model in mapping["fit"]["models"]:
            marker = {
                "schema_version": 2,
                "model": model,
                "config_sha256": "0" * 64,
                "logz": None,
                "logz_error": None,
                "evidence_method": None,
                "mode": mapping["fit"]["mode"],
                "status": write,
            }
            models.append(
                {
                    "complete": str(paths[model]["complete"]),
                    "fit_summary": str(paths[model]["fit_summary"]),
                    "summary": _summary(mapping["fit"]["mode"], write or ""),
                    "marker": marker,
                }
            )

        self.plans += 1
        path = self.folder / f"plan_{self.plans}.json"
        plan = {
            **self.settings,
            "release": str(self.release_file),
            "models": models,
        }
        path.write_text(json.dumps(plan), encoding="utf-8")
        return path


@pytest.fixture
def app(tmp_path, monkeypatch):
    """The server of a temporary project, with the fake child and products."""
    project = tmp_path / "project"
    (project / "configs").mkdir(parents=True)
    (project / "data").mkdir()
    (project / "configs" / "galaxy.yaml").write_text(galaxy_text(), encoding="utf-8")
    _write_image(project / "data" / "galaxy.fits")
    child = tmp_path / "child.py"
    child.write_text(CHILD_SCRIPT, encoding="utf-8")
    harness = Harness(tmp_path)
    fit, prepared = _synthetic_products(project)

    class Runner(jobs.JobRunner):
        interrupt_grace_seconds = 1.0
        terminate_grace_seconds = 1.0
        poll_seconds = 0.02

        def _command(self, config: Path, mode: str) -> list[str]:
            plan = harness.job_file(Path(config), mode)
            return [sys.executable, "-u", str(child), str(plan)]

        def _verified_environment(self) -> dict[str, str]:
            return jobs.child_environment(self.env)

    def load_fit(mapping, model, *, allow_unreliable=False):
        return fit

    def load_preparation(mapping):
        return prepared

    monkeypatch.setattr(jobs, "JobRunner", Runner)
    monkeypatch.setattr(engine, "load_real_fit_products", load_fit)
    monkeypatch.setattr(engine, "load_image_preparation_products", load_preparation)
    monkeypatch.setattr(engine, "_CORNER_CACHE", type(engine._CORNER_CACHE)())

    server = server_module.make_server(project, port=0, environment=dict(os.environ))
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()

    try:
        yield SimpleNamespace(
            url=server.url,
            token=server.token,
            base=f"http://127.0.0.1:{server.port}",
            project=project,
            server=server,
            plan=harness.plan,
            release=harness.release,
        )
    finally:
        harness.release()
        server.stop_job()
        server.shutdown()
        server.close()
        thread.join(10)


@pytest.fixture
def browser():
    with Browser() as opened:
        yield opened


@pytest.fixture(scope="session")
def shots(tmp_path_factory) -> Path:
    folder = os.environ.get("BAYMORPH_BROWSER_SHOTS")

    if folder:
        path = Path(folder)
        path.mkdir(parents=True, exist_ok=True)
        return path

    return tmp_path_factory.mktemp("browser_shots")


# -- page steps ----------------------------------------------------------------


def start_page(browser: Browser, app, width: int, height: int) -> None:
    browser.viewport(width, height)
    browser.go(app.url)
    browser.wait(
        f"window.__baymorph && {STATE}.connection === 'open' && {STATE}.session"
    )


def press(browser: Browser, selector: str) -> None:
    """Click an element once it is present, shown and enabled."""
    browser.click(selector, seconds=10.0)


def step(browser: Browser, name: str) -> None:
    """Go to a step with its tab and wait for the router to show it."""
    press(browser, f'[data-fn="steps"][data-arg="{name}"]')
    browser.wait(f"{STATE}.ui.step === '{name}'")


def open_image(browser: Browser) -> None:
    step(browser, "open")
    browser.type('[data-field="open-path"]', "data/galaxy.fits", seconds=10.0)
    press(browser, f'{INSPECTOR} [data-fn="open"]:not([data-arg])')
    browser.wait(f"{STATE}.session.image && {STATE}.image.pixels", 15)


def load_config(browser: Browser) -> None:
    step(browser, "open")
    browser.type('[data-field="config-path"]', "configs/galaxy.yaml", seconds=10.0)
    press(browser, '[data-fn="config_load"]')
    browser.wait(f"{STATE}.session.config && {STATE}.summary.data", 15)


def run_fast(browser: Browser) -> str:
    """Start a fast run from the Run inspector; return its id."""
    before = browser.eval(f"{STATE}.session.runs.length")
    step(browser, "run")
    press(browser, '[data-field="mode"][data-arg="fast"]')
    browser.wait(f"{STATE}.ui.mode === 'fast'")
    press(browser, f'{INSPECTOR} [data-fn="run_fast"]')
    browser.wait(f"{STATE}.session.runs.length > {before}", 15)
    return browser.eval(
        f"{STATE}.session.runs.slice().sort((a, b) => a.started < b.started ? -1 : 1)"
        ".slice(-1)[0].id"
    )


def run_state(browser: Browser, kind: str, seconds: float = 20.0) -> None:
    status = "document.querySelector('[data-out=\"run-status\"]')"
    browser.wait(f"{status} && {status}.dataset.state === '{kind}'", seconds)


def results_loaded(browser: Browser, run_id: str) -> None:
    """Wait until the results of a run, its arrays and its thumbnail are in."""
    browser.wait(
        f"(() => {{ const r = {STATE}.results; return r.key !== null && "
        f"r.key.startsWith('{run_id}|') && r.payload !== null && "
        "Object.keys(r.arrays).length === 5 && "
        "(r.payload.table === null || r.cornerUrl !== null); })()",
        20,
    )


def overflow(browser: Browser, window: str = "window") -> list[str]:
    return browser.eval(OVERFLOW % window)


def text_of(browser: Browser, selector: str) -> str:
    return browser.eval(
        f"(document.querySelector({json.dumps(selector)}) || {{}}).textContent || ''"
    )


def bounds_of(browser: Browser, name: str) -> str:
    """The bounds cell of a priors row of the inspector, once it is shown."""
    cell = f'{INSPECTOR} tr[data-arg="{name}"] td.bd'
    browser.wait(f"document.querySelector({json.dumps(cell)}) !== null")
    return text_of(browser, cell)


# -- tests -------------------------------------------------------------------------


@pytest.mark.parametrize(("width", "height"), [(1440, 900), (1280, 800)])
def test_the_flow_from_the_image_to_the_results(
    app, browser, shots, width, height
) -> None:
    start_page(browser, app, width, height)
    assert browser.eval("window.__baymorph.completeness.pro") is True

    open_image(browser)
    # The header facts read as written in the header, never rounded.
    facts = browser.wait(
        "(() => { const f = document.querySelector('[data-out=\"facts\"]');"
        " return f !== null && f.textContent.includes('GAIN in the header') &&"
        " f.textContent; })()"
    )
    assert "GAIN in the header 1.23456" in facts
    assert "exposure time 1234.5678" in facts

    if width == 1440:
        browser.screenshot(shots / "pro_1440_open.png")

    load_config(browser)

    press(browser, '[data-field="gain-source"][data-arg="declared"]')
    browser.type('[data-field="gain-value"]', "2.5", seconds=10.0)
    press(browser, '[data-fn="gain"]')
    browser.wait(
        "document.querySelector('[data-field=\"yaml\"]').value.includes('gain: 2.5')"
    )
    browser.wait(
        "(() => { const w = document.querySelector('[data-out=\"comments-warning\"]');"
        " return w !== null && w.getBoundingClientRect().height > 0 &&"
        " w.textContent.includes('The comments of the file are lost'); })()"
    )

    press(browser, '[data-fn="config_save"]')
    browser.wait(
        "(document.querySelector('[data-out=\"gain-chip\"]') || {}).textContent"
        " === 'effective gain: declared 2.5'"
    )
    saved = (app.project / "configs" / "galaxy.yaml").read_text(encoding="utf-8")
    assert "      source: declared\n      gain: 2.5\n" in saved

    app.plan(wait=True)
    run_id = run_fast(browser)
    run_state(browser, "running")
    # The declared prior bounds read as declared, never rounded (the separator
    # is an en dash, U+2013, with a space on each side).
    assert bounds_of(browser, "n") == "0.8 – 4"
    assert bounds_of(browser, "flux") == "5000 – 50000"
    assert bounds_of(browser, "theta") == "-pi/2 – pi/2"

    if width == 1440:
        browser.screenshot(shots / "pro_1440_run.png")

    app.release()
    run_state(browser, "finished")
    step(browser, "results")
    results_loaded(browser, run_id)
    browser.wait(
        "document.querySelectorAll('[data-out=\"param-table\"] tr[data-arg]').length"
        " === 8"
    )
    browser.wait(
        "(() => { const t = document.querySelector('[data-out=\"triptych\"]');"
        " return t !== null && t.getBoundingClientRect().width > 0 &&"
        " t.querySelectorAll('canvas').length >= 3; })()"
    )
    panels = browser.eval(
        "import('/js/components/viewer.js').then((m) => m.currentPanels()"
        ".map((p) => [p.name, p.frame, p.origin.x, p.origin.y]))"
    )
    assert [panel[0] for panel in panels] == ["data", "model", "residual"]
    assert all(panel[1:] == ["cutout", CUTOUT_X, CUTOUT_Y] for panel in panels)

    flags = browser.eval(
        "Array.from(document.querySelectorAll('[data-out=\"flags\"] li[data-arg]'))"
        ".map((item) => item.dataset.arg)"
    )
    assert flags == FAST_FLAGS

    press(browser, '[data-tab="figures"]')
    browser.wait(
        "(() => { const img = document.querySelector('[data-out=\"corner-thumb\"]');"
        " return img !== null && img.complete && img.naturalWidth > 0; })()"
    )
    browser.screenshot(shots / f"pro_{width}_results.png")

    assert browser.eval("window.__baymorph.completeness.pro") is True
    assert overflow(browser) == []
    assert browser.problems() == []


def test_a_layout_switch_keeps_the_view_and_the_running_fit(
    app, browser, shots
) -> None:
    start_page(browser, app, 1440, 900)
    open_image(browser)
    load_config(browser)

    press(browser, '[data-fn="zoom"][data-arg="2"]')
    browser.wait(f"{STATE}.ui.zoom === 2")
    box = browser.eval(
        "(() => { const b = document.querySelector('[data-region=\"centre\"] canvas')"
        ".getBoundingClientRect(); return [b.left, b.top, b.width, b.height]; })()"
    )
    centre = (box[0] + box[2] / 2, box[1] + box[3] / 2)
    browser.drag(centre, (centre[0] + 40, centre[1] - 24))
    view = browser.wait(
        f"(() => {{ const ui = {STATE}.ui; return (ui.pan.x !== 0 || ui.pan.y !== 0)"
        " && {zoom: ui.zoom, pan: ui.pan}; })()"
    )

    app.plan(wait=True, lines_before=("Preparing the image", "Fitting started"))
    run_id = run_fast(browser)
    run_state(browser, "running")
    browser.wait(
        "document.querySelectorAll('[data-out=\"console-lines\"] li').length >= 2"
    )
    pid = browser.eval(
        f"{STATE}.session.runs.find((run) => run.id === '{run_id}').pid"
    )

    # Through every layout and back to Pro, while the fit runs: each switch remounts
    # the page, and the view, the step, the run and its log must survive it.
    for layout in ("steps", "simple", "pro"):
        mounts = browser.eval("window.__baymorph.mounts")
        press(browser, f'[data-fn="switch_layout"][data-arg="{layout}"]')
        browser.wait(f"window.__baymorph.mounts > {mounts}")
        browser.wait(f"document.body.dataset.layout === '{layout}'")
        browser.wait(f"{STATE}.ui.step === 'run'")

        assert browser.eval(f"{STATE}.ui.zoom") == view["zoom"]
        assert browser.eval(f"{STATE}.ui.pan") == view["pan"]
        run_state(browser, "running")
        os.kill(pid, 0)
        record = browser.eval(
            f"{STATE}.session.runs.find((run) => run.id === '{run_id}')"
        )
        assert record["status"] == "running"
        assert not record.get("cancelled")
        lines = browser.eval(
            "Array.from(document.querySelectorAll('[data-out=\"console-lines\"] li'))"
            ".map((item) => item.textContent)"
        )
        assert "Preparing the image" in " ".join(lines)
        assert "Fitting started" in " ".join(lines)
        browser.screenshot(shots / f"layout_switch_{layout}.png")

    app.release()
    run_state(browser, "finished")
    results_loaded(browser, run_id)
    assert browser.problems() == []


def test_the_narrow_notice_in_a_390_px_frame(
    app, browser, shots, tmp_path, monkeypatch
) -> None:
    static = tmp_path / "static"
    shutil.copytree(Path(server_module.__file__).resolve().parent / "static", static)
    (static / "frame390.html").write_text(
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
        "<title>390 px frame</title>\n"
        "<link rel=\"icon\" href=\"/icons/favicon.svg\" type=\"image/svg+xml\">\n"
        "<script type=\"module\" src=\"/frame390.js\"></script>\n</head>\n<body>\n"
        "<iframe width=\"390\" height=\"844\" title=\"BayMorph\"></iframe>\n"
        "</body>\n</html>\n",
        encoding="utf-8",
    )
    (static / "frame390.js").write_text(
        "const token = new URLSearchParams(location.search).get(\"token\") || \"\";\n"
        "document.querySelector(\"iframe\").src = "
        "\"/?token=\" + encodeURIComponent(token);\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(server_module, "STATIC_ROOT", static)

    browser.viewport(470, 920)
    browser.go(f"{app.base}/frame390.html?token={app.token}")
    frame = "document.querySelector('iframe').contentWindow"
    browser.wait(f"{frame}.__baymorph && {frame}.__baymorph.store.get().session", 15)
    assert browser.eval(f"{frame}.innerWidth") == 390
    browser.wait(NARROW_SHOWN % frame)
    browser.screenshot(shots / "narrow_390_iframe.png")

    assert overflow(browser, frame) == []
    assert browser.problems() == []


def test_the_narrow_notice_in_a_390_px_window(app, browser, shots) -> None:
    start_page(browser, app, 390, 844)
    browser.wait(NARROW_SHOWN % "window")
    browser.screenshot(shots / "narrow_390_emulated.png")

    assert overflow(browser) == []
    assert browser.problems() == []


def test_the_image_is_drawn_with_row_0_at_the_bottom(app, browser, shots) -> None:
    hint = "(document.querySelector('.viewer .strip .hint') || {}).textContent"
    limits_hint = "display limits: 0.5 and 99.5 percentiles"
    sky_hint = (
        "display: black at the clipped median − 2σ, "
        "white at the 99.97th percentile"
    )
    undefined = dict.fromkeys(("median", "scale", "black", "white"))
    position = '[data-out="position"]'
    readout = f"(document.querySelector('{position}') || {{dataset: {{}}}})"

    def readouts(panel) -> None:
        browser.mouse_move(panel["source"]["x"], panel["source"]["y"])
        browser.wait(f"{readout}.dataset.x === '11'")
        assert browser.eval(f"document.querySelector('{position}').dataset.y") == "7"

        browser.mouse_move(panel["background"]["x"], panel["background"]["y"])
        browser.wait(f"document.querySelector('{position}').dataset.x === '70'")
        assert browser.eval(f"document.querySelector('{position}').dataset.y") == "50"

    # Part 1, the fixture's image: more than half of its pixels are 0, so the
    # scale of the sky is 0, the display statistics are undefined and the page
    # falls back to the p0.5 and p99.5 limits.
    start_page(browser, app, 1440, 900)
    open_image(browser)
    browser.wait(f"{STATE}.ui.zoom === 'fit'")
    panel = browser.wait(f"({PANEL})", 15)

    assert browser.eval(f"{STATE}.image.meta.image.display") == undefined
    assert browser.wait(hint) == limits_hint
    assert panel["name"] == "image"
    # The 8 x 8 source of value 100 tops the display stretch: its pixels take
    # the top colour, and their centroid is in the lower-left quadrant.
    assert panel["count"] > 0
    assert panel["centroid"]["x"] < panel["size"]["width"] / 2
    assert panel["centroid"]["y"] > panel["size"]["height"] / 2
    assert panel["sourceColour"] == panel["top"]

    readouts(panel)
    browser.screenshot(shots / "orientation.png")

    # Part 2, a noisy image: a Gaussian sky of level 20 and sigma 2 (seed 13)
    # and the flat 8 x 8 source at the same place, at 500. Its 64 pixels are
    # the 64 largest of 6144, so the 99.97th percentile, white, is 500.
    noisy = np.random.default_rng(13).normal(20.0, 2.0, (IMAGE_ROWS, IMAGE_COLUMNS))
    noisy = noisy.astype(np.float32)
    noisy[
        SOURCE_Y : SOURCE_Y + SOURCE_SIDE, SOURCE_X : SOURCE_X + SOURCE_SIDE
    ] = 500.0
    fits.PrimaryHDU(noisy).writeto(app.project / "data" / "noisy.fits")

    step(browser, "open")
    browser.type('[data-field="open-path"]', "data/noisy.fits", seconds=10.0)
    press(browser, f'{INSPECTOR} [data-fn="open"]:not([data-arg])')
    # Redrawn: the pixels and the meta of the new image are in, and the strip
    # holds a hint that is not the fallback one (drawn with the canvas).
    browser.wait(
        f"(() => {{ const s = {STATE}; const h = {hint};"
        " return s.session.image.path.endsWith('noisy.fits') && s.image.pixels"
        " && s.image.meta && s.image.key === s.session.image.sha256"
        f" && h !== undefined && h !== {limits_hint!r}; }})()",
        15,
    )
    panel = browser.wait(f"({PANEL})", 15)
    display = browser.eval(f"{STATE}.image.meta.image.display")

    # a. Four finite numbers, white at the source value, and the new hint.
    assert all(
        isinstance(display[name], (int, float)) and np.isfinite(display[name])
        for name in undefined
    )
    assert display["white"] == 500.0
    assert display["black"] == display["median"] - 2 * display["scale"]
    assert browser.eval(hint) == sky_hint

    # b. The source takes the top colour (entry 255); the readouts still read.
    assert panel["name"] == "image"
    assert panel["count"] > 0
    assert panel["centroid"]["x"] < panel["size"]["width"] / 2
    assert panel["centroid"]["y"] > panel["size"]["height"] / 2
    assert panel["sourceColour"] == panel["top"]
    readouts(panel)

    # c. The sky pixel (70, 50) takes the entry the asinh stretch predicts,
    # floor(255 t + 0.5) as JavaScript's Math.round for t >= 0, read in the
    # packaged colour table of the current map (smoothing is off).
    value = float(noisy[50, 70])
    x = (value - display["median"]) / display["scale"]
    top = (display["white"] - display["median"]) / display["scale"]
    floor = np.arcsinh(-1.0)
    t = min(1.0, max(0.0, (np.arcsinh(x / 2) - floor) / (np.arcsinh(top / 2) - floor)))
    shifted = 255 * t + 0.5
    entry = int(np.floor(shifted))
    # The prediction is far from a rounding tie, so a last-digit difference
    # between two asinh implementations cannot change the entry.
    assert min(shifted - entry, entry + 1 - shifted) > 1e-6
    tables = json.loads(
        (Path(server_module.STATIC_ROOT) / "maps" / "bm_maps.json").read_text("utf-8")
    )
    colour = tables["maps"][browser.eval(f"{STATE}.ui.map")]["hex256"][entry]
    expected = [int(colour[index : index + 2], 16) for index in (1, 3, 5)]
    assert 0 < entry < 255
    assert panel["backgroundColour"] == expected

    # d. Parity: the viewer's own statistics of the same float32 pixels agree
    # with the server's to a relative 1e-6.
    computed = browser.eval(
        "import('/js/components/viewer.js').then((viewer) =>"
        f" viewer.displayStatistics({STATE}.image.pixels.values))"
    )
    for name in undefined:
        assert computed[name] == pytest.approx(display[name], rel=1e-6, abs=0.0)

    browser.screenshot(shots / "orientation_noisy.png")
    assert browser.problems() == []


def test_the_run_states_read_as_the_package_means_them(app, browser) -> None:
    start_page(browser, app, 1440, 900)
    load_config(browser)

    app.plan()
    first = run_fast(browser)
    run_state(browser, "finished")
    results_loaded(browser, first)

    app.plan(lines=("Preparing the image", REUSED_LINE))
    second = run_fast(browser)
    run_state(browser, "finished")
    browser.wait(
        f"document.querySelector('{INSPECTOR}').textContent"
        ".includes('accepted products reused')"
    )
    results_loaded(browser, second)

    app.plan(exit_code=3, write="unreliable")
    third = run_fast(browser)
    run_state(browser, "unreliable")
    assert UNRELIABLE_TEXT in text_of(browser, '[data-out="run-status"]')
    results_loaded(browser, third)

    app.plan(exit_code=1, write=None, lines=("first line", "baymorph: error: refused"))
    run_fast(browser)
    run_state(browser, "failed")
    browser.wait(
        f"document.querySelector('{INSPECTOR}').textContent"
        ".includes('baymorph: error: refused')"
    )

    app.plan(wait=True, lines_before=("Preparing the image",))
    run_fast(browser)
    run_state(browser, "running")
    press(browser, f'{INSPECTOR} [data-fn="cancel"]')
    run_state(browser, "cancelled", 30)
    assert browser.problems() == []


def test_a_subscriber_that_throws_does_not_stop_the_others(app, browser) -> None:
    start_page(browser, app, 1440, 900)
    browser.eval(
        "(() => { const store = window.__baymorph.store; window.__counted = 0;"
        " store.subscribe(() => { throw new Error('a broken subscriber'); });"
        " store.subscribe(() => { window.__counted += 1; });"
        " store.setUi({ zoom: 2 }); })()"
    )

    # The subscriber after the broken one still runs, and the error is reported.
    browser.wait("window.__counted > 0")
    assert browser.eval(f"{STATE}.ui.zoom") == 2
    assert any("a broken subscriber" in problem for problem in browser.problems())


def test_the_viewer_display_statistics_agree_with_the_engine(app, browser) -> None:
    start_page(browser, app, 1440, 900)
    noisy = np.random.default_rng(20261203).normal(10.0, 2.0, 500)
    noisy[:5] = 900.0
    source = [1] * 5 + [0] * 495
    cases = [
        ([], None),
        ([7.0] * 9, None),
        ([1.0, 1.0, 1.0, 2.0], None),
        ([5.0], None),
        ([-1.7e308, -1.0e308, -0.3e308], None),
        ([3.0, float("nan"), 4.0, 9.0, 3.5, 4.5], None),
        (noisy.tolist(), None),
        (noisy.tolist(), source),
        # Every pixel masked: the viewer falls back to every finite pixel.
        (noisy.tolist(), [1] * 500),
    ]

    for values, mask in cases:
        # NaN is not JSON: the page builds it from null.
        listed = json.dumps([None if value != value else value for value in values])
        computed = browser.eval(
            "import('/js/components/viewer.js').then((viewer) =>"
            f" viewer.displayStatistics({listed}.map((v) => v === null ? NaN : v),"
            f" {json.dumps(mask)}))"
        )
        array = np.asarray(values, dtype=float)

        if mask is not None and not all(mask):
            array = array[np.asarray(mask) == 0]

        expected = engine._display_statistics(array[np.isfinite(array)])

        if expected["median"] is None:
            assert computed == expected, values[:6]
        else:
            for name, value in expected.items():
                assert computed[name] == pytest.approx(value, rel=1e-12, abs=0.0)

    assert browser.problems() == []
