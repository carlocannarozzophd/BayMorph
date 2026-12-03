"""Browser tests of the Step by step layout of the application page.

They run only when ``BAYMORPH_BROWSER_TESTS=1`` is set, ``websocket-client``
is installed and Chrome is found (see ``tests/app_browser.py``); otherwise the
module is skipped. Screenshots go to ``$BAYMORPH_BROWSER_SHOTS`` when it is
set, else to a temporary folder.

The server, its temporary project, the fake child and the synthetic products
come from the fixtures of ``tests/test_app_browser.py``. The helpers here
pick every control inside the regions of the Step by step layout: the
stepper, the sections of the sheet, its figure column and its footer.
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

STEPPER = '[data-region="stepper"]'
SECTIONS = '[data-region="sections"]'
FIGURE = '[data-region="figure"]'
FIGURE_TOOLS = '[data-region="figure-tools"]'
FOOTER = '[data-region="footer"]'
CONTINUE = f'{FOOTER} [data-ctl="continue"]'
REASON = f'{FOOTER} [data-out="continue-reason"]'
DECISION = f'{SECTIONS} [data-out="gain-decision"]'

NO_IMAGE = "Open a FITS file to continue."
NO_CONFIG = "Load a configuration to continue."
NO_GAIN = (
    "Declare the effective gain to continue: BayMorph never fits it and has no "
    "default."
)
UNSAVED = "Save the configuration to continue: the fit runs the saved file."
RUNNING = "A fit is running."
NO_EDITING = "Mask editing is not yet available in this preview."
GAIN_BLOCK = "    effective_gain:\n      source: absent\n"
NO_GAIN_CONFIG = "configs/nogain.yaml"

# The residual panel's colour at whole-image pixel (18, 2), which is cutout
# pixel (13, 1): unmasked, with a zero residual in the synthetic products. The
# viewer colours a zero residual with entry round(0.5 x 255) = 128 of the map.
RESIDUAL_PIXEL = """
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

# Whether the element is rendered with a box of its own.
SHOWN = """
(() => {
  const element = document.querySelector(%s);
  if (element === null) return false;
  const style = getComputedStyle(element);
  const box = element.getBoundingClientRect();
  return style.display !== "none" && style.visibility !== "hidden" &&
    box.width > 0 && box.height > 0;
})()
"""


# -- page steps of this layout ---------------------------------------------------


def quoted(selector: str) -> str:
    return json.dumps(selector)


def shown(page, selector: str) -> bool:
    return bool(page.eval(SHOWN % quoted(selector)))


def disabled(page, selector: str) -> bool:
    """Whether a control is disabled (``press`` refuses disabled controls)."""
    return page.eval(f"document.querySelector({quoted(selector)}).disabled")


def switch_to_steps(page) -> None:
    press(page, '[data-fn="switch_layout"][data-arg="steps"]')
    page.wait("document.body.dataset.layout === 'steps'")
    page.wait(f"document.querySelector({quoted(CONTINUE)}) !== null")


def wait_reason(page, text: str) -> None:
    """Wait until the footer shows ``text`` as the reason Continue waits."""
    page.wait(
        f"(() => {{ const r = document.querySelector({quoted(REASON)});"
        f" return r !== null && !r.hidden && r.textContent === {json.dumps(text)};"
        " })()"
    )


def go_on(page, name: str) -> None:
    """Press Continue and wait for the router to show the next step."""
    press(page, CONTINUE)
    page.wait(f"{STATE}.ui.step === '{name}'")


def snap(page, folder, width: int, name: str) -> None:
    """Save the window and check that nothing reaches past its right edge."""
    page.screenshot(folder / f"steps_{width}_{name}.png")
    assert overflow(page) == []


def open_image(page) -> None:
    # The project's folder list arrives after the mount and pushes the Open
    # button down: wait for it, so the click lands where the button stays.
    entry = f'{SECTIONS} [data-ctl="file-entry"]'
    page.wait(f"document.querySelector({quoted(entry)}) !== null")
    page.type(
        f'{SECTIONS} [data-field="open-path"]', "data/galaxy.fits", seconds=10.0
    )
    press(page, f'{SECTIONS} [data-fn="open"]:not([data-arg])')
    page.wait(f"{STATE}.session.image && {STATE}.image.pixels", 15)


def load_config(page, path: str) -> None:
    """Load a configuration and wait for its summary."""
    page.type(f'{SECTIONS} [data-field="config-path"]', path, seconds=10.0)
    press(page, f'{SECTIONS} [data-fn="config_load"]')
    page.wait(
        f"(() => {{ const s = {STATE}; const c = s.session.config;"
        f" return c !== null && c.path.endsWith({json.dumps(path)}) &&"
        " s.summary.data !== null && s.summary.key === c.path + '|' + c.sha256;"
        " })()",
        15,
    )


def run_fast(page) -> str:
    """Start a fast run from the sections of the Run step; return its id."""
    before = page.eval(f"{STATE}.session.runs.length")
    press(page, f'{SECTIONS} [data-field="mode"][data-arg="fast"]')
    page.wait(f"{STATE}.ui.mode === 'fast'")
    press(page, f'{SECTIONS} [data-fn="run_fast"]')
    page.wait(f"{STATE}.session.runs.length > {before}", 15)
    return page.eval(
        f"{STATE}.session.runs.slice().sort((a, b) => a.started < b.started ? -1 : 1)"
        ".slice(-1)[0].id"
    )


def tab_key(page) -> None:
    """Press and release Tab, as the keyboard does."""
    for kind in ("keyDown", "keyUp"):
        page.send(
            "Input.dispatchKeyEvent",
            type=kind,
            key="Tab",
            code="Tab",
            windowsVirtualKeyCode=9,
        )


# -- tests -------------------------------------------------------------------------


@pytest.mark.parametrize(("width", "height"), [(1440, 900), (1280, 800)])
def test_the_step_by_step_flow(
    app, browser, shots, width, height  # noqa: F811
) -> None:
    text = galaxy_text()
    assert text.count(GAIN_BLOCK) == 1
    (app.project / NO_GAIN_CONFIG).write_text(
        text.replace(GAIN_BLOCK, ""), encoding="utf-8"
    )

    start_page(browser, app, width, height)
    switch_to_steps(browser)
    assert browser.eval("window.__baymorph.completeness") == {
        "simple": True,
        "steps": True,
        "pro": True,
    }

    # Open: the image, then the configuration, then the effective gain.
    wait_reason(browser, NO_IMAGE)
    assert disabled(browser, CONTINUE)
    open_image(browser)
    wait_reason(browser, NO_CONFIG)
    assert disabled(browser, CONTINUE)

    load_config(browser, NO_GAIN_CONFIG)
    wait_reason(browser, NO_GAIN)
    assert disabled(browser, CONTINUE)
    browser.wait(SHOWN % quoted(DECISION))
    assert text_of(browser, DECISION) == "Decision needed"
    assert browser.eval("document.getElementById('app').dataset.gain") == "needed"
    snap(browser, shots, width, "open")

    press(browser, f'{SECTIONS} [data-field="gain-source"][data-arg="declared"]')
    browser.type(f'{SECTIONS} [data-field="gain-value"]', "2.5", seconds=10.0)
    press(browser, f'{SECTIONS} [data-fn="gain"]')
    browser.wait(
        "document.querySelector('[data-field=\"yaml\"]').value.includes('gain: 2.5')"
    )
    wait_reason(browser, UNSAVED)
    press(browser, f'{SECTIONS} [data-fn="config_save"]')
    browser.wait(
        "(document.querySelector('[data-out=\"gain-chip\"]') || {}).textContent"
        " === 'effective gain: declared 2.5'"
    )
    browser.wait(f"document.querySelector({quoted(REASON)}).hidden === true")
    browser.wait(f"document.querySelector({quoted(CONTINUE)}).disabled === false")
    browser.wait("document.getElementById('app').dataset.gain === 'declared'")
    assert not shown(browser, DECISION)

    # Masks: the fit's mask, read only.
    go_on(browser, "masks")
    browser.wait(
        f"document.querySelector({quoted(SECTIONS)}).textContent"
        f".includes({json.dumps(NO_EDITING)})"
    )
    snap(browser, shots, width, "masks")

    # Run: Continue and Run wait while the fit runs.
    go_on(browser, "run")
    app.plan(wait=True)
    run_id = run_fast(browser)
    run_state(browser, "running")
    wait_reason(browser, RUNNING)
    assert disabled(browser, CONTINUE)
    run_button = f'{SECTIONS} [data-fn="run_fast"]'
    browser.wait(f"document.querySelector({quoted(run_button)}).disabled === true")
    assert text_of(browser, f'{SECTIONS} [data-out="run-reason"]') == RUNNING
    snap(browser, shots, width, "run")

    # Results: the table, the triptych, the flags, the corner and its overlay.
    app.release()
    run_state(browser, "finished")
    go_on(browser, "results")
    results_loaded(browser, run_id)
    browser.wait(
        "document.querySelectorAll('[data-out=\"param-table\"] tr[data-arg]').length"
        " === 8"
    )
    triptych = f'{FIGURE} [data-out="triptych"]'
    browser.wait(
        f"(() => {{ const t = document.querySelector({quoted(triptych)});"
        " return t !== null && t.getBoundingClientRect().width > 0 &&"
        " t.querySelectorAll('canvas').length >= 3; })()"
    )
    residual = browser.wait(
        f"(async () => {{ const r = await {RESIDUAL_PIXEL};"
        " return r !== null && r.map === 'd_light' && r.pixel === r.d_light && r; })()",
        15,
    )
    assert residual["d_light"] != residual["d_dark"]

    flags = browser.eval(
        "Array.from(document.querySelectorAll('[data-out=\"flags\"] li[data-arg]'))"
        ".map((item) => item.dataset.arg)"
    )
    assert flags == FAST_FLAGS

    thumb = f'{FIGURE_TOOLS} [data-out="corner-thumb"]'
    browser.wait(
        f"(() => {{ const img = document.querySelector({quoted(thumb)});"
        " return img !== null && img.complete && img.naturalWidth > 0; })()",
        15,
    )
    snap(browser, shots, width, "results")

    press(browser, f'{FIGURE_TOOLS} [data-fn="corner_large"]')
    browser.wait(f"{STATE}.ui.overlay === 'corner_large'")
    large = '[data-out="corner-large"]'
    browser.wait(SHOWN % quoted(large))
    browser.wait(
        f"(() => {{ const img = document.querySelector({quoted(large + ' img')});"
        " return img !== null && !img.hidden && img.complete && img.naturalWidth > 0;"
        " })()",
        20,
    )
    snap(browser, shots, width, "corner_large")
    press(browser, '[data-ctl="close-corner"]')
    browser.wait(f"{STATE}.ui.overlay === null")

    if width == 1440:
        # Keyboard focus: from Back, Tab reaches the Export menu of the footer.
        back = f'{FOOTER} [data-ctl="back"]'
        browser.eval(f"document.querySelector({quoted(back)}).focus()")
        tab_key(browser)
        browser.wait("document.activeElement.dataset.fn === 'products'")
        ring = browser.eval("getComputedStyle(document.activeElement).boxShadow")
        assert ring != "none"
        browser.screenshot(shots / "steps_1440_focus.png")

    assert browser.eval("window.__baymorph.completeness.steps") is True
    assert browser.problems() == []


def test_the_narrow_notice_in_the_step_by_step_layout(
    app, browser, shots  # noqa: F811
) -> None:
    start_page(browser, app, 1440, 900)
    switch_to_steps(browser)
    browser.viewport(390, 844)
    browser.wait(NARROW_SHOWN % "window")
    assert browser.eval("document.body.dataset.layout") == "steps"
    browser.screenshot(shots / "steps_390_narrow.png")

    assert overflow(browser) == []
    assert browser.problems() == []
