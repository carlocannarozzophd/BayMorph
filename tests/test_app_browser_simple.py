"""Browser tests of the Simple layout of the application page, in headless Chrome.

They run only when ``BAYMORPH_BROWSER_TESTS=1`` is set, ``websocket-client``
is installed and Chrome is found (see ``tests/app_browser.py``); otherwise the
module is skipped. Screenshots go to ``$BAYMORPH_BROWSER_SHOTS`` when it is
set, else to a temporary folder.

The server, the temporary project, the fake fit child and the synthetic
products are the fixtures of ``tests/test_app_browser.py``: no fit runs. The
flow goes from the image to the results through the Simple layout's own
regions (its panel, its footer, its rail and its stage), from a configuration
that declares no effective gain, so that the gain decision shows.
"""

from __future__ import annotations

import json
import os

import pytest

if os.environ.get("BAYMORPH_BROWSER_TESTS") != "1":
    pytest.skip(
        "The browser tests run with BAYMORPH_BROWSER_TESTS=1.",
        allow_module_level=True,
    )

pytest.importorskip("websocket")

from app_browser import find_chrome  # noqa: E402

if find_chrome() is None:
    pytest.skip("Chrome is not installed.", allow_module_level=True)

from test_app_browser import (  # noqa: E402, F401
    FAST_FLAGS,
    MODEL,
    NARROW_SHOWN,
    STATE,
    app,
    browser,
    galaxy_text,
    overflow,
    press,
    results_loaded,
    run_state,
    shots,
    start_page,
    text_of,
)

SIMPLE = '[data-fn="switch_layout"][data-arg="simple"]'
PANEL = '[data-region="panel-body"]'
FOOTER = '[data-region="footer"]'
RAIL = '[data-region="rail"]'
CENTRE = '[data-region="centre"]'
FIGURES = '[data-region="stage-figures"]'
CONTINUE = f'{FOOTER} [data-ctl="continue"]'
REASON = f'{FOOTER} [data-out="continue-reason"]'
EXPORT = f'{FOOTER} [data-fn="products"]'
BACK = f'{FOOTER} [data-ctl="back"]'
OPEN_BUTTON = f'{PANEL} [data-fn="open"]:not([data-arg])'

# The gain of the packaged example: «absent» is a declaration, so the copy
# without it reaches the gain gate.
DECLARED_GAIN = "    effective_gain:\n      source: absent\n"

NO_IMAGE = "Open a FITS file to continue."
NO_CONFIG = "Load a configuration to continue."
NO_GAIN = (
    "Declare the effective gain to continue: BayMorph never fits it and has no "
    "default."
)
UNSAVED = "Save the configuration to continue: the fit runs the saved file."
RUNNING = "A fit is running."
NO_EDITING = "Mask editing is not yet available in this preview."
NEEDS_DECISION = "Effective gain · needs your decision"

# Whether the element is shown and reads the text exactly.
SHOWN_TEXT = """
((selector, text) => {
  const node = document.querySelector(selector);
  if (node === null || node.hidden) return false;
  const box = node.getBoundingClientRect();
  return box.width > 0 && box.height > 0 && node.textContent === text;
})(%s, %s)
"""

# The label of the gain decision once the layout's mark is the given one
# ("needed" or "declared") and the label asks for the decision exactly when it
# is needed; false before.
GAIN_BOX = """
((selector, mark) => {
  const label = document.querySelector(selector);
  if (label === null) return false;
  const need = label.querySelector(".need");
  const asks = need !== null && !need.hidden &&
    need.getBoundingClientRect().width > 0;
  const root = document.getElementById("app");
  return root.dataset.gain === mark && asks === (mark === "needed") &&
    label.textContent;
})(%s, %s)
"""

# The gap between «Continue to» and the next step's label, and the width of one
# space: the hidden step number must leave a single word space.
CONTINUE_GAP = """
(() => {
  const label = document.querySelector('[data-region="footer"] .golabel');
  const text = label.firstChild;
  const range = document.createRange();
  range.setStart(text, 0);
  range.setEnd(text, text.length - 1);
  const words = range.getBoundingClientRect();
  range.setStart(text, text.length - 1);
  range.setEnd(text, text.length);
  const space = range.getBoundingClientRect();
  const next = label.querySelector(".steplabel").getBoundingClientRect();
  return {gap: next.left - words.right, space: space.width};
})()
"""

# The colour of the residual panel at whole-image pixel (18, 2), which is
# cutout pixel (13, 1): unmasked, with zero residual in the synthetic products.
# A zero residual takes entry round(0.5 x 255) = 128 of the residual map.
RESIDUAL = """
(async () => {
  const viewer = await import("/js/components/viewer.js");
  const maps = await (await fetch("/maps/bm_maps.json")).json();
  const panel = viewer.currentPanels().find((item) => item.name === "residual");
  if (!panel) return null;
  const canvas = panel.element;
  const box = canvas.getBoundingClientRect();
  const at = viewer.imageToScreen(panel.transform, 18, 2, panel);
  const [r, g, b] = canvas.getContext("2d").getImageData(
    Math.floor(at.x * canvas.width / box.width),
    Math.floor(at.y * canvas.height / box.height), 1, 1).data;
  const hex = (v) => v.toString(16).padStart(2, "0").toUpperCase();
  return {
    map: getComputedStyle(document.body).getPropertyValue("--residual-map").trim(),
    pixel: "#" + hex(r) + hex(g) + hex(b),
    d_light: maps.maps.d_light.hex256[128].toUpperCase(),
    d_dark: maps.maps.d_dark.hex256[128].toUpperCase(),
  };
})()
"""


# -- page steps ----------------------------------------------------------------


def shown_text(page, selector: str, text: str, seconds: float = 10.0) -> None:
    """Wait until the element is shown and reads ``text`` exactly."""
    page.wait(SHOWN_TEXT % (json.dumps(selector), json.dumps(text)), seconds)


def disabled(page, selector: str) -> bool:
    return page.eval(f"document.querySelector({json.dumps(selector)}).disabled")


def gate(page, text: str, seconds: float = 10.0) -> None:
    """Wait until Continue waits for ``text``, and check that it is disabled."""
    shown_text(page, REASON, text, seconds)
    assert disabled(page, CONTINUE) is True


def gate_open(page, seconds: float = 15.0) -> None:
    """Wait until the reason is hidden and Continue is enabled."""
    page.wait(
        f"document.querySelector({json.dumps(REASON)}).hidden &&"
        f" document.querySelector({json.dumps(CONTINUE)}).disabled === false",
        seconds,
    )


def gain_box(page, mark: str) -> str:
    """Wait until the gain decision shows ``mark``; return its label."""
    selector = f'{PANEL} [data-out="gain-decision"]'
    return page.wait(GAIN_BOX % (json.dumps(selector), json.dumps(mark)))


def go_on(page, name: str) -> None:
    """Press Continue and wait for the router to show the step ``name``."""
    press(page, CONTINUE)
    page.wait(f"{STATE}.ui.step === '{name}'")


def open_fold(page, key: str) -> None:
    """Open a folded row of the panel, if it is closed."""
    details = json.dumps(f'{PANEL} details[data-fold="{key}"]')

    if not page.eval(f"document.querySelector({details}).open"):
        press(page, f'{PANEL} [data-ctl="fold"][data-arg="{key}"]')

    page.wait(f"document.querySelector({details}).open === true")


def open_image(page) -> None:
    page.type(f'{PANEL} [data-field="open-path"]', "data/galaxy.fits", seconds=10.0)
    press(page, OPEN_BUTTON)
    page.wait(f"{STATE}.session.image && {STATE}.image.pixels", 15)


def load_config(page, path: str) -> None:
    open_fold(page, "configuration")
    page.type(f'{PANEL} [data-field="config-path"]', path, seconds=10.0)
    press(page, f'{PANEL} [data-fn="config_load"]')
    name = json.dumps(path.rsplit("/", 1)[-1])
    page.wait(
        f"{STATE}.session.config && {STATE}.session.config.path.endsWith({name})"
        f" && {STATE}.summary.data",
        15,
    )


def declare_gain(page, value: str) -> None:
    press(page, f'{PANEL} [data-field="gain-source"][data-arg="declared"]')
    page.type(f'{PANEL} [data-field="gain-value"]', value, seconds=10.0)
    press(page, f'{PANEL} [data-fn="gain"]')
    page.wait(
        f"document.querySelector('{PANEL} [data-field=\"yaml\"]').value"
        f".includes('gain: {value}')"
    )


def run_fast(page) -> str:
    """Start a fast run from the Run panel; return its id."""
    before = page.eval(f"{STATE}.session.runs.length")
    press(page, f'{PANEL} [data-field="mode"][data-arg="fast"]')
    page.wait(f"{STATE}.ui.mode === 'fast'")
    press(page, f'{PANEL} [data-fn="run_fast"]')
    page.wait(f"{STATE}.session.runs.length > {before}", 15)
    return page.eval(
        f"{STATE}.session.runs.slice().sort((a, b) => a.started < b.started ? -1 : 1)"
        ".slice(-1)[0].id"
    )


def press_tab(page) -> None:
    """One Tab key, pressed and released."""
    for kind in ("keyDown", "keyUp"):
        page.send(
            "Input.dispatchKeyEvent",
            type=kind,
            key="Tab",
            code="Tab",
            windowsVirtualKeyCode=9,
        )


def panel_to_top(page) -> None:
    page.eval(f"document.querySelector({json.dumps(PANEL)}).scrollTop = 0")


# -- tests -------------------------------------------------------------------------


@pytest.mark.parametrize(("width", "height"), [(1440, 900), (1280, 800)])
def test_the_simple_flow_from_the_image_to_the_results(
    app, browser, shots, width, height  # noqa: F811
) -> None:
    text = galaxy_text()
    assert text.count(DECLARED_GAIN) == 1
    (app.project / "configs" / "nogain.yaml").write_text(
        text.replace(DECLARED_GAIN, ""), encoding="utf-8"
    )

    start_page(browser, app, width, height)
    press(browser, SIMPLE)
    browser.wait("document.body.dataset.layout === 'simple'")
    assert browser.eval("window.__baymorph.completeness") == {
        "simple": True,
        "steps": True,
        "pro": True,
    }

    # Open: the image, the configuration without a gain, then the gain.
    gate(browser, NO_IMAGE)
    spacing = browser.eval(CONTINUE_GAP)
    assert 0 < spacing["gap"] <= spacing["space"] + 0.5
    open_image(browser)
    gate(browser, NO_CONFIG)

    if width == 1440:
        # The control after Open (the Load-image button is disabled without a
        # configuration) takes the focus from the keyboard: its ring shows.
        browser.eval(f"document.querySelector({json.dumps(OPEN_BUTTON)}).focus()")
        press_tab(browser)
        browser.wait(
            "document.activeElement !== null &&"
            " document.activeElement !== document.body &&"
            " document.activeElement.matches(':focus-visible')"
        )
        browser.screenshot(shots / "simple_1440_focus.png")

    load_config(browser, "configs/nogain.yaml")
    gate(browser, NO_GAIN)
    assert gain_box(browser, "needed") == NEEDS_DECISION
    panel_to_top(browser)
    browser.screenshot(shots / f"simple_{width}_open.png")
    assert overflow(browser) == []

    declare_gain(browser, "2.5")
    gate(browser, UNSAVED)
    open_fold(browser, "configuration")
    press(browser, f'{PANEL} [data-fn="config_save"]')
    gate_open(browser)
    gain_box(browser, "declared")
    saved = (app.project / "configs" / "nogain.yaml").read_text(encoding="utf-8")
    assert "      source: declared\n      gain: 2.5\n" in saved

    # Masks: the fit's mask, read only.
    go_on(browser, "masks")
    browser.wait(
        f"document.querySelector({json.dumps(PANEL)}).textContent"
        f".includes({json.dumps(NO_EDITING)})"
    )
    assert browser.eval(f"document.querySelector({json.dumps(BACK)}).hidden") is False
    browser.screenshot(shots / f"simple_{width}_masks.png")
    assert overflow(browser) == []

    # Run: the declared gain in the panel head; Continue and Run wait for the fit.
    go_on(browser, "run")
    shown_text(browser, '[data-out="gain-chip"]', "effective gain: declared 2.5")
    app.plan(wait=True)
    run_id = run_fast(browser)
    run_state(browser, "running")
    gate(browser, RUNNING)
    assert disabled(browser, f'{PANEL} [data-fn="run_fast"]') is True
    shown_text(browser, f'{PANEL} [data-out="run-reason"]', RUNNING)
    browser.screenshot(shots / f"simple_{width}_run.png")
    assert overflow(browser) == []

    # Results: the title, the panel, the triptych and the corner on the stage.
    app.release()
    run_state(browser, "finished")
    go_on(browser, "results")
    results_loaded(browser, run_id)
    title = f"Results · {MODEL} · fast"
    browser.wait(
        "document.querySelector('[data-out=\"step-title\"]').textContent"
        f" === {json.dumps(title)}"
    )
    assert text_of(browser, '[data-out="step-title"]') == title
    browser.wait(
        "document.querySelectorAll('[data-out=\"param-table\"] tr[data-arg]').length"
        " === 8"
    )
    triptych = json.dumps(f'{CENTRE} [data-out="triptych"]')
    browser.wait(
        f"(() => {{ const t = document.querySelector({triptych});"
        " return t !== null && t.getBoundingClientRect().width > 0 &&"
        " t.querySelectorAll('canvas').length >= 3; })()"
    )
    colours = browser.wait(
        f"(async () => {{ const c = await {RESIDUAL.strip()};"
        " return c !== null && c.map === 'd_dark' && c.pixel === c.d_dark && c; })()",
        15,
    )
    assert colours["d_dark"] != colours["d_light"]

    flags = browser.eval(
        "Array.from(document.querySelectorAll('[data-out=\"flags\"] li[data-arg]'))"
        ".map((item) => item.dataset.arg)"
    )
    assert flags == FAST_FLAGS
    browser.wait(
        f"(() => {{ const b = document.querySelector({json.dumps(EXPORT)});"
        " return b !== null && b.disabled === false; })()"
    )
    thumbnail = json.dumps(f'{FIGURES} [data-out="corner-thumb"]')
    browser.wait(
        f"(() => {{ const img = document.querySelector({thumbnail});"
        " return img !== null && img.complete && img.naturalWidth > 0; })()",
        20,
    )
    rail = browser.eval(
        f"Object.fromEntries(Array.from(document.querySelectorAll("
        f"{json.dumps(RAIL + ' li[data-step]')}))"
        ".map((item) => [item.dataset.step, item.dataset.state]))"
    )
    assert rail == {
        "open": "done",
        "masks": "done",
        "run": "done",
        "results": "current",
    }
    browser.screenshot(shots / f"simple_{width}_results.png")
    assert overflow(browser) == []

    # The large corner plot covers the stage; Close gives the stage back.
    press(browser, f'{FIGURES} [data-fn="corner_large"]')
    browser.wait(f"{STATE}.ui.overlay === 'corner_large'")
    browser.wait(
        "(() => { const f = document.querySelector('[data-out=\"corner-large\"]');"
        " const img = f && f.querySelector('img');"
        " return f !== null && f.getBoundingClientRect().width > 0 &&"
        " img !== null && img.complete && img.naturalWidth > 0; })()",
        20,
    )
    browser.screenshot(shots / f"simple_{width}_corner_large.png")
    assert overflow(browser) == []
    press(browser, '[data-ctl="close-corner"]')
    browser.wait(f"{STATE}.ui.overlay === null")

    assert browser.problems() == []


def test_the_simple_layout_in_a_390_px_window(
    app, browser, shots  # noqa: F811
) -> None:
    start_page(browser, app, 1440, 900)
    press(browser, SIMPLE)
    browser.wait("document.body.dataset.layout === 'simple'")
    browser.viewport(390, 844)
    browser.wait(NARROW_SHOWN % "window")

    assert browser.eval("document.body.dataset.layout") == "simple"
    browser.screenshot(shots / "simple_390_narrow.png")
    assert overflow(browser) == []
    assert browser.problems() == []
