"""Browser tests of the preferences the application page keeps between starts.

They run only when ``BAYMORPH_BROWSER_TESTS=1`` is set, ``websocket-client``
is installed and Chrome is found (see ``tests/app_browser.py``); otherwise the
module is skipped. Screenshots go to ``$BAYMORPH_BROWSER_SHOTS`` when it is
set, else to a temporary folder.

The server, its temporary project, the fake child and the synthetic products
come from the fixtures of ``tests/test_app_browser.py``. ``baymorph app``
takes a free port at every start, so the chosen layout must outlive a change
of port: the page keeps it in a cookie, which belongs to the host and not to
the port.
"""

from __future__ import annotations

import json
import os
import threading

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

from baymorph.app import server as server_module  # noqa: E402
from test_app_browser import (  # noqa: E402, F401
    STATE,
    app,
    browser,
    press,
    shots,
    start_page,
)

LAYOUT_KEY = "baymorph-layout"

# The value of the layout cookie, or null when the page holds none.
COOKIE = """
(() => {
  const prefix = %s + "=";
  const entry = document.cookie.split(";").map((item) => item.trim())
    .find((item) => item.startsWith(prefix));
  return entry === undefined ? null : entry.slice(prefix.length);
})()
"""


def wait_page(page) -> None:
    """Wait until the page has mounted a layout and holds the session."""
    page.wait(
        f"window.__baymorph && {STATE}.connection === 'open' && {STATE}.session"
    )


def cookie(page) -> str | None:
    return page.eval(COOKIE % json.dumps(LAYOUT_KEY))


def test_the_chosen_layout_survives_a_new_port(
    app, browser, shots  # noqa: F811
) -> None:
    start_page(browser, app, 1440, 900)
    press(browser, '[data-fn="switch_layout"][data-arg="steps"]')
    browser.wait("document.body.dataset.layout === 'steps'")
    assert cookie(browser) == "steps"

    # A second server of the same project, as a new start of the application.
    second = server_module.make_server(
        app.project, port=0, environment=dict(os.environ)
    )
    thread = threading.Thread(
        target=second.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()

    try:
        assert second.port != app.server.port
        browser.go(second.url)
        wait_page(browser)
        assert browser.eval("location.port") == str(second.port)
        assert browser.eval("document.body.dataset.layout") == "steps"
        assert browser.eval(f"{STATE}.ui.layout") == "steps"
        browser.wait("document.querySelector('[data-region=\"stepper\"]') !== null")
        browser.screenshot(shots / "prefs_second_port.png")
        assert browser.problems() == []
    finally:
        second.stop_job()
        second.shutdown()
        second.close()
        thread.join(10)


def test_a_cookie_that_names_no_layout_mounts_the_default(
    app, browser  # noqa: F811
) -> None:
    start_page(browser, app, 1440, 900)
    # «constructor» is a property of every object, not a layout of the registry.
    browser.eval(
        f"document.cookie = '{LAYOUT_KEY}=constructor; Path=/; SameSite=Strict';"
        f" localStorage.removeItem({json.dumps(LAYOUT_KEY)});"
    )
    assert cookie(browser) == "constructor"

    browser.go(app.url)
    wait_page(browser)
    assert browser.eval("document.body.dataset.layout") == "pro"
    assert browser.eval(f"{STATE}.ui.layout") == "pro"
    assert cookie(browser) == "pro"
    assert browser.problems() == []
