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
RUN_BUTTON = f'{PANEL} [data-fn="run_fast"]'
RUN_REASON = f'{PANEL} [data-out="run-reason"]'
# Run and Cancel, whatever the mode: Run's function name follows the mode.
RUN_ANY = '[data-part="command"] .btnrow .btn.primary'
CANCEL = '[data-part="command"] [data-fn="cancel"]'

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
RUNNING_LABEL = "Running…"
NO_EDITING = "Mask editing is not yet available in this preview."
NEEDS_DECISION = "needs your decision"
GAIN = f"{PANEL} .gain"
# The colour of the warm glow of the gain box, #FC9770.
GLOW = "rgb(252, 151, 112)"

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

# Whether each element lies inside the visible box of the panel body.
IN_PANEL = """
((selectors) => {
  const panel = document.querySelector('[data-region="panel-body"]');
  const box = panel.getBoundingClientRect();
  return selectors.map((selector) => {
    const item = panel.querySelector(selector).getBoundingClientRect();
    return item.height > 0 && item.top >= box.top && item.bottom <= box.bottom;
  });
})(%s)
"""

# The output row of the Results panel: its text, title, height and line height.
OUTPUT_ROW = """
(() => {
  const row = document.querySelector('[data-region="panel-body"] .runsum dd.path');
  return {
    text: row.textContent,
    title: row.title,
    height: row.getBoundingClientRect().height,
    line: parseFloat(getComputedStyle(row).lineHeight),
  };
})()
"""

# Whether the stage's switches and the key line under the residual map keep apart.
APART = """
(() => {
  const tools = document.querySelector(".stagetools").getBoundingClientRect();
  const key = document.querySelector(".stageview .strip.two").getBoundingClientRect();
  return tools.bottom <= key.top || key.bottom <= tools.top ||
    tools.right <= key.left || key.right <= tools.left;
})()
"""

# Whether the element is shown and reads the text exactly.
SHOWN_TEXT = """
((selector, text) => {
  const node = document.querySelector(selector);
  if (node === null || node.hidden) return false;
  const box = node.getBoundingClientRect();
  return box.width > 0 && box.height > 0 && node.textContent === text;
})(%s, %s)
"""

# The text of the gain's «needs your decision» once its section is marked with
# the given state ("needed" or "declared") and the text shows exactly when the
# gain is needed; false before.
GAIN_BOX = """
((selector, mark) => {
  const need = document.querySelector(selector);
  if (need === null) return false;
  const box = need.closest(".gain");
  const asks = !need.hidden && need.getBoundingClientRect().width > 0;
  return box !== null && box.dataset.state === mark &&
    asks === (mark === "needed") && need.textContent;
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


def style_of(page, selector: str, name: str) -> str:
    """A computed style property (camel case) of the first match of ``selector``."""
    return page.eval(
        f"getComputedStyle(document.querySelector({json.dumps(selector)}))"
        f"[{json.dumps(name)}]"
    )


def data_of(page, selector: str, key: str) -> str | None:
    """The ``data-*`` value ``key`` of the first match of ``selector``, or None."""
    return page.eval(
        f"document.querySelector({json.dumps(selector)}).dataset[{json.dumps(key)}]"
    )


def token(page, name: str) -> str:
    """The colour of the custom property ``name`` in the current layout, rgb()."""
    return page.eval(TOKEN % json.dumps(name))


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
    room = page.eval(TYPE_ROOM % json.dumps(scope))
    assert room["size"] == size
    assert room["needed"] <= room["room"]
    assert room["cut"] == []


def in_panel(page, *selectors: str) -> list[bool]:
    """Whether each element lies inside the panel body's visible box, at its top."""
    panel_to_top(page)
    return page.eval(IN_PANEL % json.dumps(list(selectors)))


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


def fold_shown(page, key: str, is_open: bool) -> None:
    """Wait until the folded row ``key`` of the panel is open, or closed."""
    details = json.dumps(f'{PANEL} details[data-fold="{key}"]')
    page.wait(f"document.querySelector({details}).open === {json.dumps(is_open)}")


def fold_choice(page, key: str) -> bool | None:
    """The user's recorded choice for the row ``key``, or None when there is none.

    Read after the toggle events already queued have run; a choice that must
    appear is awaited with :func:`fold_chosen` instead.
    """
    name = json.dumps(key)
    return page.eval(
        "new Promise((resolve) => setTimeout(() => resolve("
        f"Object.hasOwn({STATE}.ui.folds, {name}) ? {STATE}.ui.folds[{name}] : null"
        "), 100))"
    )


def fold_chosen(page, key: str, choice: bool) -> None:
    """Wait until the user's recorded choice for the row ``key`` is ``choice``."""
    name = json.dumps(key)
    page.wait(
        f"Object.hasOwn({STATE}.ui.folds, {name}) && "
        f"{STATE}.ui.folds[{name}] === {json.dumps(choice)}"
    )


def open_image(page) -> None:
    # The project's folder list and the gain's sources arrive after the mount and
    # push the Open button down: wait for both, so the click lands where the button
    # stays.
    for entry in ('[data-ctl="file-entry"]', '[data-field="gain-source"]'):
        page.wait(f"document.querySelector({json.dumps(f'{PANEL} {entry}')}) !== null")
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
    wordmark(browser, 64)
    assert browser.eval("window.__baymorph.completeness") == {
        "simple": True,
        "steps": True,
        "pro": True,
    }

    # Open: the image, the configuration without a gain, then the gain.
    gate(browser, NO_IMAGE)
    # The Configuration row is open while the step waits for a configuration; the
    # rows the code opens record no choice of the user.
    fold_shown(browser, "configuration", True)
    browser.screenshot(shots / f"simple_{width}_first_launch.png")
    assert fold_choice(browser, "configuration") is None
    assert fold_choice(browser, "open-file") is None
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
    # The loaded configuration is saved and valid: the row closes by itself (the
    # shot below records it).
    fold_shown(browser, "configuration", False)
    assert fold_choice(browser, "configuration") is None
    # The gain's heading asks for the decision, in the box with the warm glow.
    assert gain_box(browser, "needed") == NEEDS_DECISION
    assert GLOW in style_of(browser, GAIN, "boxShadow")
    heading = accessible_name(browser, f"{GAIN} > h3")
    assert "effective gain needs your decision" in heading.lower()
    # Native controls on a dark ground, in the layout's accent; the four sources on
    # one line, so that «absent» never wraps alone.
    controls(browser, "dark")
    tops = browser.eval(
        f"Array.from(document.querySelectorAll({json.dumps(GAIN + ' .sources label')}))"
        ".map((label) => Math.round(label.getBoundingClientRect().top))"
    )
    assert len(tops) == 4 and len(set(tops)) == 1
    panel_to_top(browser)
    browser.screenshot(shots / f"simple_{width}_open.png")
    assert overflow(browser) == []

    declare_gain(browser, "2.5")
    gate(browser, UNSAVED)
    # The edited configuration waits for Save: the row opens by itself.
    fold_shown(browser, "configuration", True)
    browser.screenshot(shots / f"simple_{width}_unsaved.png")
    assert fold_choice(browser, "configuration") is None
    # A press on the row's title is the user's choice, kept from then on.
    press(browser, f'{PANEL} [data-ctl="fold"][data-arg="configuration"]')
    fold_shown(browser, "configuration", False)
    fold_chosen(browser, "configuration", False)
    open_fold(browser, "configuration")
    fold_chosen(browser, "configuration", True)
    press(browser, f'{PANEL} [data-fn="config_save"]')
    gate_open(browser)
    # Saved and valid, the row stays as the user left it.
    fold_chosen(browser, "configuration", True)
    fold_shown(browser, "configuration", True)
    gain_box(browser, "declared")
    assert style_of(browser, GAIN, "boxShadow") == "none"
    saved = (app.project / "configs" / "nogain.yaml").read_text(encoding="utf-8")
    assert "      source: declared\n      gain: 2.5\n" in saved

    # Masks: the fit's mask, read only.
    go_on(browser, "masks")
    browser.wait(
        f"document.querySelector({json.dumps(PANEL)}).textContent"
        f".includes({json.dumps(NO_EDITING)})"
    )
    assert browser.eval(f"document.querySelector({json.dumps(BACK)}).hidden") is False
    controls(browser, "dark", ("checkbox",))
    browser.screenshot(shots / f"simple_{width}_masks.png")
    assert overflow(browser) == []

    # Run: the declared gain in the panel head; Continue and Run wait for the fit.
    go_on(browser, "run")
    shown_text(browser, '[data-out="gain-chip"]', "effective gain: declared 2.5")
    # Run and Cancel above the fold, before the configuration's sections.
    tables = json.dumps(f"{PANEL} table.priors2")
    browser.wait(f"document.querySelector({tables}) !== null")
    assert in_panel(browser, RUN_ANY, CANCEL) == [True, True]
    type_fits(browser, PANEL, "12px")
    app.plan(wait=True)
    run_id = run_fast(browser)
    run_state(browser, "running")
    assert disabled(browser, f"{PANEL} {CANCEL}") is False
    assert in_panel(browser, RUN_ANY, CANCEL, '[data-out="run-status"]') == [
        True,
        True,
        True,
    ]
    gate(browser, RUNNING)
    assert disabled(browser, RUN_BUTTON) is True
    shown_text(browser, RUN_REASON, RUNNING)
    # The running fit reads as a state: the button says so, the reasons are
    # secondary text.
    assert text_of(browser, RUN_BUTTON) == RUNNING_LABEL
    assert data_of(browser, RUN_BUTTON, "state") == "running"
    assert style_of(browser, RUN_BUTTON, "cursor") == "progress"
    secondary = token(browser, "--text-2")

    for reason in (RUN_REASON, REASON):
        assert data_of(browser, reason, "kind") == "status"
        assert style_of(browser, reason, "color") == secondary

    browser.screenshot(shots / f"simple_{width}_run.png")
    assert overflow(browser) == []

    # Results: the title, the panel, the triptych and the corner on the stage.
    app.release()
    run_state(browser, "finished")
    shown_text(browser, RUN_BUTTON, "Run")
    assert data_of(browser, RUN_BUTTON, "state") is None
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
    notes = browser.eval(
        "Array.from(document.querySelectorAll('[data-out=\"flags\"] li .muted'))"
        ".map((note) => note.textContent)"
    )
    assert notes and set(notes) == {"makes the fit unreliable when raised"}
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
    # The output folder relative to the project, on one line; the absolute path in
    # its title.
    output = browser.eval(OUTPUT_ROW)
    assert output["text"].startswith("runs/")
    assert output["title"].endswith("/" + output["text"])
    assert output["height"] <= output["line"] + 1
    # The switches in the order stretch, map, zoom, clear of the key line; the Export
    # menu, which opens upward, casts its shadow upward.
    assert in_reading_order(browser.eval(SWITCHES))
    assert browser.eval(APART) is True
    assert "0px -12px 32px" in style_of(browser, f"{FOOTER} .menu", "boxShadow")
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
    # The notice's lines are balanced: no word stands alone on the last one.
    wrap = browser.eval(
        "(() => { const s = getComputedStyle("
        "document.querySelector('[data-out=\"narrow-notice\"]'));"
        " return s.textWrapStyle || s.textWrap; })()"
    )
    assert "balance" in wrap
    browser.screenshot(shots / "simple_390_narrow.png")
    assert overflow(browser) == []
    assert browser.problems() == []
