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
GAIN = f"{SECTIONS} .gain"
DECISION = f'{GAIN} [data-out="gain-decision"]'
NEEDS_DECISION = "needs your decision"

NO_IMAGE = "Open a FITS file to continue."
NO_CONFIG = "Load a configuration to continue."
NO_GAIN = (
    "Declare the effective gain to continue: BayMorph never fits it and has no "
    "default."
)
UNSAVED = "Save the configuration to continue: the fit runs the saved file."
RUNNING = "A fit is running."
RUNNING_LABEL = "Running…"
NO_EDITING = "Mask editing is not yet available in this preview."
GAIN_BLOCK = "    effective_gain:\n      source: absent\n"
NO_GAIN_CONFIG = "configs/nogain.yaml"
PATH_HINT = "data/<name>.fits"
STEPS_INK = "rgb(11, 42, 74)"
RELIABILITY = '.sec:has(> [data-out="reliability"])'
GLOW = "rgb(252, 151, 112)"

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

# A colour token of the current layout as the browser computes it, rgb().
TOKEN = """
((name) => {
  const probe = document.createElement("span");
  probe.style.setProperty("color", "var(" + name + ")");
  document.body.append(probe);
  const value = getComputedStyle(probe).color;
  probe.remove();
  return value;
})(%s)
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


# The wordmark of the header, the logo's alternative text and the header's height.
WORDMARK = """
(() => {
  const mark = document.querySelector(".brand .wm");
  const style = getComputedStyle(mark);
  return {
    text: mark.textContent,
    weight: style.fontWeight,
    bold: getComputedStyle(mark.querySelector("b")).fontWeight,
    size: style.fontSize,
    spacing: style.letterSpacing,
    alt: document.querySelector(".brand img").getAttribute("alt"),
    header: document.querySelector('[data-region="topbar"]')
      .getBoundingClientRect().height,
  };
})()
"""

# The colour scheme of the page and the accent of its first radio and checkbox.
CONTROLS = """
(() => {
  const radio = document.querySelector('input[type="radio"]');
  const box = document.querySelector('input[type="checkbox"]');
  return {
    scheme: getComputedStyle(document.body).colorScheme,
    radio: radio && getComputedStyle(radio).accentColor,
    checkbox: box && getComputedStyle(box).accentColor,
  };
})()
"""

# The first button of the stretch, map and zoom switches: left and top, in pixels.
SWITCHES = """
["switch_stretch", "switch_map", "zoom"].map((fn) => {
  const box = document.querySelector(`[data-fn="${fn}"]`).getBoundingClientRect();
  return [Math.round(box.left), Math.round(box.top)];
})
"""

# In the prior tables of a region: the width of «log_uniform», the widest prior type,
# in the type column's font; that column's room; and the cells cut short.
TYPE_ROOM = """
((scope) => {
  const cell = document.querySelector(scope + " table.priors2 td.ty");
  const style = getComputedStyle(cell);
  const context = document.createElement("canvas").getContext("2d");
  context.font = [style.fontStyle, style.fontWeight, style.fontSize, style.fontFamily]
    .join(" ");
  return {
    size: style.fontSize,
    needed: context.measureText("log_uniform").width,
    room: cell.clientWidth - parseFloat(style.paddingLeft) -
      parseFloat(style.paddingRight),
    cut: Array.from(document.querySelectorAll(scope + " table.priors2 td"))
      .filter((td) => td.scrollWidth > td.clientWidth).map((td) => td.textContent),
  };
})(%s)
"""

# The Settings line and the titles of the prior tables of a region.
RUN_TEXTS = """
((scope) => {
  const sections = Array.from(document.querySelectorAll(scope + " .sec"));
  const title = (section) => section.querySelector("h3").firstChild.textContent;
  const settings = sections.find((section) => title(section) === "Settings");
  return {
    settings: settings.querySelector("p.mono").textContent,
    priors: sections.filter((section) => section.querySelector("table.priors2"))
      .map(title),
  };
})(%s)
"""

# The corner thumbnail's figure and its caption: top and bottom, in pixels.
CAPTION = """
(() => {
  const figure = document.querySelector(%s).closest(".fig");
  const f = figure.getBoundingClientRect();
  const c = figure.querySelector(".cap").getBoundingClientRect();
  return { figure: [f.top, f.bottom], caption: [c.top, c.bottom] };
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


def style_of(page, selector: str, name: str) -> str:
    """A computed style property (camel case) of the first match of ``selector``."""
    return page.eval(
        f"getComputedStyle(document.querySelector({quoted(selector)}))[{quoted(name)}]"
    )


def token(page, name: str) -> str:
    """The colour of the custom property ``name`` in the current layout, rgb()."""
    return page.eval(TOKEN % quoted(name))


def running_state(page, button: str, reasons: tuple[str, ...]) -> None:
    """Check that a Run button and its reasons read as a running fit."""
    assert text_of(page, button) == RUNNING_LABEL
    assert page.eval(f"document.querySelector({quoted(button)}).dataset.state") == (
        "running"
    )
    assert style_of(page, button, "cursor") == "progress"
    secondary = token(page, "--text-2")

    for reason in reasons:
        assert page.eval(f"document.querySelector({quoted(reason)}).dataset.kind") == (
            "status"
        )
        assert style_of(page, reason, "color") == secondary


def accessible_name(page, selector: str) -> str:
    """The accessible name Chrome computes for the first match of ``selector``."""
    root = page.send("DOM.getDocument", depth=0)["root"]["nodeId"]
    node = page.send("DOM.querySelector", nodeId=root, selector=selector)["nodeId"]
    nodes = page.send(
        "Accessibility.getPartialAXTree", nodeId=node, fetchRelatives=False
    )["nodes"]
    return nodes[0].get("name", {}).get("value", "")


def wordmark(page, header: float) -> None:
    """Check the wordmark of the lockup and the header's height."""
    mark = page.eval(WORDMARK)
    assert mark["text"] == "BayMorph"
    assert (mark["weight"], mark["bold"]) == ("300", "700")
    assert (mark["size"], mark["spacing"]) == ("18px", "-0.18px")
    assert mark["alt"] == ""
    assert mark["header"] == header


def controls(page, scheme: str, kinds: tuple[str, ...] = ("radio",)) -> None:
    """Check the colour scheme and the accent of the native controls ``kinds``."""
    found = page.eval(CONTROLS)
    accent = token(page, "--accent")
    assert found["scheme"] == scheme

    for kind in kinds:
        assert found[kind] == accent


def in_reading_order(boxes: list[list[int]]) -> bool:
    """Whether boxes (left, top) follow one another on a line, or line after line."""
    for (left, top), (next_left, next_top) in zip(boxes, boxes[1:]):
        same_line = abs(next_top - top) < 8

        if not (next_top > top if not same_line else next_left > left):
            return False

    return True


def type_fits(page, scope: str, size: str) -> None:
    """Check that «log_uniform» fits the type column and that no cell is cut."""
    room = page.eval(TYPE_ROOM % quoted(scope))
    assert room["size"] == size
    assert room["needed"] <= room["room"]
    assert room["cut"] == []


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

    # The wordmark of the lockup.
    wordmark(browser, 60)

    # Open: the image, then the configuration, then the effective gain.
    wait_reason(browser, NO_IMAGE)
    assert disabled(browser, CONTINUE)
    path_field = f'{SECTIONS} [data-field="open-path"]'
    hint = f"document.querySelector({quoted(path_field)}).placeholder"
    assert browser.eval(hint) == PATH_HINT
    assert browser.eval(
        f"getComputedStyle(document.querySelector({quoted(path_field)}),"
        " '::placeholder').opacity"
    ) == "1"
    open_image(browser)
    # The open image's path is the field's hint.
    browser.wait(f"{hint} === 'data/galaxy.fits'")
    wait_reason(browser, NO_CONFIG)
    assert disabled(browser, CONTINUE)

    load_config(browser, NO_GAIN_CONFIG)
    wait_reason(browser, NO_GAIN)
    assert disabled(browser, CONTINUE)
    # The gain's heading asks for the decision, inside the warm box.
    browser.wait(SHOWN % quoted(DECISION))
    assert text_of(browser, DECISION) == NEEDS_DECISION
    assert browser.eval(f"document.querySelector({quoted(GAIN)}).dataset.state") == (
        "needed"
    )
    assert style_of(browser, GAIN, "backgroundColor") == token(browser, "--decide-bg")
    heading = accessible_name(browser, f"{GAIN} > h3")
    assert "effective gain needs your decision" in heading.lower()
    # Native controls on a light ground, in the layout's accent.
    controls(browser, "light")
    snap(browser, shots, width, "open")

    if width == 1440:
        # Pro draws the same heading with its warm title, and no box.
        press(browser, '[data-fn="switch_layout"][data-arg="pro"]')
        browser.wait("document.body.dataset.layout === 'pro'")
        pro_gain = '[data-region="inspector"] .gain'
        browser.wait(SHOWN % quoted(f'{pro_gain} [data-out="gain-decision"]'))
        assert browser.eval(
            f"document.querySelector({quoted(pro_gain)}).dataset.state"
        ) == "needed"
        warn = token(browser, "--warn")
        assert style_of(browser, f"{pro_gain} > h3", "color") == warn
        deep = token(browser, "--deep")
        assert style_of(browser, pro_gain, "backgroundColor") == deep
        assert style_of(browser, pro_gain, "boxShadow") == "none"
        pro_heading = accessible_name(browser, f"{pro_gain} > h3")
        assert "effective gain needs your decision" in pro_heading.lower()
        browser.screenshot(shots / "pro_1440_gain_needed.png")
        wordmark(browser, 44)
        controls(browser, "dark")
        assert in_reading_order(browser.eval(SWITCHES))
        switch_to_steps(browser)
        browser.wait(SHOWN % quoted(DECISION))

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
    browser.wait(f"document.querySelector({quoted(GAIN)}).dataset.state === 'declared'")
    assert not shown(browser, DECISION)
    assert style_of(browser, GAIN, "backgroundColor") != token(browser, "--decide-bg")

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
    # The running fit reads as a state: the button says so, the reasons are
    # secondary text.
    running_state(browser, run_button, (f'{SECTIONS} [data-out="run-reason"]', REASON))
    command_buttons = f'{SECTIONS} [data-part="command"] .btnrow .btn'
    heights = browser.eval(
        f"Array.from(document.querySelectorAll({quoted(command_buttons)}))"
        ".map((button) => button.getBoundingClientRect().height)"
    )
    assert heights == [38, 38]
    texts = browser.eval(RUN_TEXTS % quoted(SECTIONS))
    pairs = texts["settings"].split(" · ")
    assert pairs and all("\u00a0" in pair for pair in pairs)
    assert all(" " not in pair.split("\u00a0")[0] for pair in pairs)
    assert texts["priors"][0] == "Priors"
    assert texts["priors"][-1] == "Background priors"
    type_fits(browser, SECTIONS, "13px")
    snap(browser, shots, width, "run")

    if width == 1440:
        # Pro's top bar reads the same state.
        press(browser, '[data-fn="switch_layout"][data-arg="pro"]')
        browser.wait("document.body.dataset.layout === 'pro'")
        bar = '[data-region="topbar"] [data-component="run.runButton"]'
        running_state(browser, f"{bar} button", (f"{bar} .reason",))
        type_fits(browser, '[data-region="inspector"]', "12px")
        browser.screenshot(shots / "pro_1440_running.png")
        switch_to_steps(browser)
        browser.wait(SHOWN % quoted(run_button))

    # Results: the table, the triptych, the flags, the corner and its overlay.
    app.release()
    run_state(browser, "finished")
    browser.wait(f"document.querySelector({quoted(run_button)}).textContent === 'Run'")
    marked = f"document.querySelector({quoted(run_button)}).dataset.state"
    assert browser.eval(marked) is None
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
    # The corner's caption in the empty upper triangle; the switches in order; the
    # Export menu, which opens upward, casts its shadow upward.
    caption = browser.eval(CAPTION % quoted(thumb))
    top, bottom = caption["figure"]
    assert top <= caption["caption"][0]
    assert caption["caption"][1] <= (top + bottom) / 2
    assert in_reading_order(browser.eval(SWITCHES))
    assert "0px -12px 32px" in style_of(browser, f"{FOOTER} .menu", "boxShadow")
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


def test_an_unreliable_verdict_in_each_layout(
    app, browser, shots  # noqa: F811
) -> None:
    start_page(browser, app, 1440, 900)
    switch_to_steps(browser)
    open_image(browser)
    # The configuration's «effective_gain: source: absent» counts as declared.
    load_config(browser, "configs/galaxy.yaml")
    browser.wait(f"document.querySelector({quoted(CONTINUE)}).disabled === false")

    # Run, through the stepper: the fit ends unreliable.
    press(browser, f'{STEPPER} [data-fn="steps"][data-arg="run"]')
    browser.wait(f"{STATE}.ui.step === 'run'")
    app.plan(exit_code=3, write="unreliable")
    run_id = run_fast(browser)
    run_state(browser, "unreliable")
    go_on(browser, "results")
    results_loaded(browser, run_id)

    # Step by step: the Reliability section in the decision box.
    section = f"{SECTIONS} {RELIABILITY}"
    state = f"document.querySelector({quoted(section)}).dataset.state"
    browser.wait(SHOWN % quoted(section))
    assert browser.eval(state) == "unreliable"
    ground = token(browser, "--decide-bg")
    assert style_of(browser, section, "backgroundColor") == ground
    line = token(browser, "--decide-line")
    assert style_of(browser, section, "borderTopColor") == line
    browser.eval(f"document.querySelector({quoted(section)}).scrollIntoView()")
    snap(browser, shots, 1440, "unreliable")

    # Simple: the decision box's warm glow.
    press(browser, '[data-fn="switch_layout"][data-arg="simple"]')
    browser.wait("document.body.dataset.layout === 'simple'")
    section = f'[data-region="panel-body"] {RELIABILITY}'
    state = f"document.querySelector({quoted(section)}).dataset.state"
    browser.wait(SHOWN % quoted(section))
    assert browser.eval(state) == "unreliable"
    assert GLOW in style_of(browser, section, "boxShadow")
    assert style_of(browser, f"{section} > h3", "color") == token(browser, "--warn")
    browser.eval(f"document.querySelector({quoted(section)}).scrollIntoView()")
    browser.screenshot(shots / "simple_1440_unreliable.png")

    # Pro: a warm title.
    press(browser, '[data-fn="switch_layout"][data-arg="pro"]')
    browser.wait("document.body.dataset.layout === 'pro'")
    section = f'[data-region="inspector"] {RELIABILITY}'
    state = f"document.querySelector({quoted(section)}).dataset.state"
    browser.wait(SHOWN % quoted(section))
    assert browser.eval(state) == "unreliable"
    assert style_of(browser, f"{section} > h3", "color") == token(browser, "--warn")
    # The layers of the left dock: checkboxes on a dark ground, in the accent.
    controls(browser, "dark", ("checkbox",))
    browser.eval(f"document.querySelector({quoted(section)}).scrollIntoView()")
    browser.screenshot(shots / "pro_1440_unreliable.png")

    # Back on Run, the stepper reads Results as done: its results are loaded.
    switch_to_steps(browser)
    press(browser, f'{STEPPER} [data-fn="steps"][data-arg="run"]')
    browser.wait(f"{STATE}.ui.step === 'run'")
    item = f'{STEPPER} [data-step="results"]'
    browser.wait(f"document.querySelector({quoted(item)}).dataset.state === 'done'")
    assert text_of(browser, f'{item} [data-out="step-state"]') == "done"

    # Masks after the fit: the cutout box's swatch on the ink, in the strip key and
    # the layers list; the layers' checkboxes in the layout's accent.
    press(browser, f'{STEPPER} [data-fn="steps"][data-arg="masks"]')
    browser.wait(f"{STATE}.ui.step === 'masks'")
    browser.wait("document.querySelectorAll('.sw.box').length >= 2")
    swatches = browser.eval(
        "Array.from(document.querySelectorAll('.sw.box'))"
        ".map((swatch) => getComputedStyle(swatch).backgroundColor)"
    )
    assert swatches and set(swatches) == {token(browser, "--text")}
    assert token(browser, "--text") == STEPS_INK
    controls(browser, "light", ("checkbox",))
    snap(browser, shots, 1440, "masks_after_fit")
    assert browser.problems() == []


def test_the_narrow_notice_in_the_step_by_step_layout(
    app, browser, shots  # noqa: F811
) -> None:
    start_page(browser, app, 1440, 900)
    switch_to_steps(browser)
    browser.viewport(390, 844)
    browser.wait(NARROW_SHOWN % "window")
    assert browser.eval("document.body.dataset.layout") == "steps"
    # The notice's lines are balanced: no word stands alone on the last one.
    wrap = browser.eval(
        "(() => { const s = getComputedStyle("
        "document.querySelector('[data-out=\"narrow-notice\"]'));"
        " return s.textWrapStyle || s.textWrap; })()"
    )
    assert "balance" in wrap
    browser.screenshot(shots / "steps_390_narrow.png")

    assert overflow(browser) == []
    assert browser.problems() == []
