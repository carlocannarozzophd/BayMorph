"""A small DevTools-protocol client for the browser tests of the application.

:class:`Browser` starts headless Chrome with a temporary profile and
``--remote-debugging-port=0``, reads the port from the profile's
``DevToolsActivePort`` file, and attaches to the page target over a WebSocket
(``websocket-client``). It drives the page with real input events and collects
the problems the page reports: console errors and failed assertions, uncaught
exceptions, and the browser log's errors, which include failed requests and
content-security-policy violations.

Every Chrome started here leads its own process group, and :meth:`Browser.close`
stops that group by the PID of the Chrome it started, never another Chrome.
"""

from __future__ import annotations

import base64
import http.client
import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import websocket

MACOS_CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
"""Where the macOS application keeps the Chrome executable."""

START_SECONDS = 30.0
"""Longest wait for Chrome to start and announce its DevTools port."""

COMMAND_SECONDS = 30.0
"""Longest wait for the answer to one DevTools command."""

STOP_SECONDS = 10.0
"""Longest wait for Chrome to exit at each step of :meth:`Browser.close`."""

SETTLE_SECONDS = 1.0
"""Shortest time :meth:`Browser.click` gives a moving element to settle."""

_STILL_UNDER = """
(() => {
  const element = document.querySelector(%s);
  const hit = document.elementFromPoint(%s, %s);
  return element !== null && hit !== null && (hit === element || element.contains(hit));
})()
"""

_FIND_ELEMENT = """
(() => {
  const element = document.querySelector(%s);
  if (element === null) {
    return {error: "absent"};
  }
  element.scrollIntoView({block: "center", inline: "center"});
  const style = getComputedStyle(element);
  const box = element.getBoundingClientRect();
  if (style.display === "none" || style.visibility === "hidden" ||
      box.width === 0 || box.height === 0) {
    return {error: "hidden"};
  }
  if (element.disabled === true || element.getAttribute("aria-disabled") === "true") {
    return {error: "disabled"};
  }
  const x = box.left + box.width / 2;
  const y = box.top + box.height / 2;
  const hit = document.elementFromPoint(x, y);
  if (hit === null || (hit !== element && !element.contains(hit))) {
    const name = hit === null ? "nothing" : hit.tagName.toLowerCase();
    return {error: "covered by " + name};
  }
  return {x: x, y: y};
})()
"""

_FOCUS_ELEMENT = """
(() => {
  const element = document.querySelector(%s);
  if (element === null) {
    return "absent";
  }
  element.scrollIntoView({block: "center", inline: "center"});
  element.focus();
  if (typeof element.select === "function") {
    element.select();
  } else {
    document.execCommand("selectAll");
  }
  return document.activeElement === element ? "" : "not focused";
})()
"""


def find_chrome() -> str | None:
    """Return the Chrome executable to drive, or None when there is none.

    Returns
    -------
    str or None
        The macOS application's executable when it exists, else
        ``google-chrome`` or ``chromium`` found on ``PATH``, else None.
    """
    if os.access(MACOS_CHROME, os.X_OK):
        return MACOS_CHROME

    for name in ("google-chrome", "chromium"):
        found = shutil.which(name)

        if found is not None:
            return found

    return None


class BrowserError(RuntimeError):
    """The browser refused a command, or a page check failed."""


class Browser:
    """Headless Chrome driven over the DevTools protocol.

    Use it as a context manager: :meth:`close` runs on exit, also after an
    error, and when the constructor itself fails.

    Parameters
    ----------
    chrome : str, optional
        The Chrome executable; by default :func:`find_chrome`.
    """

    def __init__(self, chrome: str | None = None) -> None:
        executable = chrome or find_chrome()

        if executable is None:
            raise BrowserError("No Chrome executable was found.")

        self.profile = Path(tempfile.mkdtemp(prefix="baymorph-browser-"))
        self.process: subprocess.Popen | None = None
        self.socket: Any = None
        self.loads = 0
        self._next_id = 0
        self._problems: list[str] = []
        self._closed = False

        try:
            self.process = subprocess.Popen(
                [
                    executable,
                    "--headless=new",
                    "--disable-gpu",
                    "--hide-scrollbars",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--remote-debugging-port=0",
                    f"--user-data-dir={self.profile}",
                    "about:blank",
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            port = self._devtools_port()
            self.socket = websocket.create_connection(
                self._page_socket_url(port),
                suppress_origin=True,
                timeout=COMMAND_SECONDS,
            )

            for domain in ("Runtime", "Page", "Log"):
                self.send(f"{domain}.enable")
        except BaseException:
            self.close()
            raise

    # -- context manager -------------------------------------------------------

    def __enter__(self) -> Browser:
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    # -- start -----------------------------------------------------------------

    def _devtools_port(self) -> int:
        """Wait for Chrome to write its DevTools port into the profile."""
        announced = self.profile / "DevToolsActivePort"
        deadline = time.monotonic() + START_SECONDS

        while time.monotonic() < deadline:
            if self.process is not None and self.process.poll() is not None:
                raise BrowserError(
                    f"Chrome exited with status {self.process.returncode} at start."
                )

            if announced.is_file():
                lines = announced.read_text(encoding="utf-8").splitlines()

                if lines and lines[0].strip().isdigit():
                    return int(lines[0].strip())

            time.sleep(0.05)

        raise BrowserError(f"Chrome announced no DevTools port in {START_SECONDS} s.")

    def _page_socket_url(self, port: int) -> str:
        """Return the WebSocket address of Chrome's first page target."""
        deadline = time.monotonic() + START_SECONDS

        while time.monotonic() < deadline:
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)

            try:
                connection.request("GET", "/json/list")
                response = connection.getresponse()
                targets = json.loads(response.read().decode("utf-8"))
            finally:
                connection.close()

            for target in targets:
                if target.get("type") == "page" and target.get("webSocketDebuggerUrl"):
                    return str(target["webSocketDebuggerUrl"])

            time.sleep(0.05)

        raise BrowserError("Chrome listed no page target.")

    # -- protocol --------------------------------------------------------------

    def _receive(self, timeout: float) -> dict[str, Any] | None:
        """Read one message, or return None when none arrives in time."""
        self.socket.settimeout(max(timeout, 0.001))

        try:
            text = self.socket.recv()
        except websocket.WebSocketTimeoutException:
            return None

        message = json.loads(text)

        if "method" in message:
            self._event(message["method"], message.get("params", {}))

        return message

    def _event(self, method: str, params: dict[str, Any]) -> None:
        """Keep what the tests need from one event."""
        if method == "Page.loadEventFired":
            self.loads += 1
        elif method == "Runtime.consoleAPICalled":
            if params.get("type") in ("error", "assert"):
                parts = [
                    str(argument.get("value", argument.get("description", "")))
                    for argument in params.get("args", [])
                ]
                self._problems.append(f"console.{params['type']}: {' '.join(parts)}")
        elif method == "Runtime.exceptionThrown":
            details = params.get("exceptionDetails", {})
            exception = details.get("exception", {})
            description = exception.get("description") or details.get("text", "")
            self._problems.append(f"exception: {description}")
        elif method == "Log.entryAdded":
            entry = params.get("entry", {})

            if entry.get("level") == "error":
                where = f" ({entry['url']})" if entry.get("url") else ""
                self._problems.append(
                    f"log {entry.get('source', '')}: {entry.get('text', '')}{where}"
                )

    def send(self, method: str, **params: Any) -> dict[str, Any]:
        """Send one DevTools command and return its result.

        Raises
        ------
        BrowserError
            If the browser answers with an error or not within
            :data:`COMMAND_SECONDS`.
        """
        self._next_id += 1
        number = self._next_id
        self.socket.send(json.dumps({"id": number, "method": method, "params": params}))
        deadline = time.monotonic() + COMMAND_SECONDS

        while True:
            remaining = deadline - time.monotonic()

            if remaining <= 0:
                raise BrowserError(f"{method}: no answer in {COMMAND_SECONDS} s.")

            message = self._receive(remaining)

            if message is not None and message.get("id") == number:
                if "error" in message:
                    raise BrowserError(f"{method}: {message['error']}")

                return message.get("result", {})

    # -- page ------------------------------------------------------------------

    def viewport(self, width: int, height: int) -> None:
        """Emulate a window of ``width`` x ``height`` CSS px, scale 1."""
        self.send(
            "Emulation.setDeviceMetricsOverride",
            width=int(width),
            height=int(height),
            deviceScaleFactor=1,
            mobile=False,
        )

    def go(self, url: str, seconds: float = 30.0) -> None:
        """Navigate to ``url`` and wait for its load event."""
        loads = self.loads
        result = self.send("Page.navigate", url=url)

        if result.get("errorText"):
            raise BrowserError(f"Navigation to {url} failed: {result['errorText']}")

        deadline = time.monotonic() + seconds

        while self.loads == loads:
            remaining = deadline - time.monotonic()

            if remaining <= 0:
                raise BrowserError(f"{url} did not load in {seconds} s.")

            self._receive(remaining)

    def eval(self, expression: str) -> Any:
        """Evaluate ``expression`` in the page, awaiting a promise.

        Returns
        -------
        object
            The value, returned by value (JSON-like).

        Raises
        ------
        BrowserError
            If the expression throws.
        """
        result = self.send(
            "Runtime.evaluate",
            expression=expression,
            awaitPromise=True,
            returnByValue=True,
        )

        if "exceptionDetails" in result:
            details = result["exceptionDetails"]
            exception = details.get("exception", {})
            text = exception.get("description") or details.get("text", "")
            raise BrowserError(f"{expression!r} threw: {text}")

        return result.get("result", {}).get("value")

    def wait(self, expression: str, seconds: float = 10.0) -> Any:
        """Evaluate ``expression`` until it is truthy and return its value.

        An expression that throws counts as not yet true.

        Raises
        ------
        BrowserError
            If the expression is not truthy within ``seconds``; the message
            names the expression and its last error.
        """
        deadline = time.monotonic() + seconds
        last_error = ""

        while True:
            try:
                value = self.eval(expression)
            except BrowserError as error:
                value = None
                last_error = f" (last error: {error})"

            if value:
                return value

            if time.monotonic() > deadline:
                raise BrowserError(
                    f"Waited {seconds} s for {expression!r}{last_error}."
                )

            time.sleep(0.05)

    def _target(self, selector: str, seconds: float) -> tuple[float, float]:
        deadline = time.monotonic() + seconds

        while True:
            found = self.eval(_FIND_ELEMENT % json.dumps(selector))

            if isinstance(found, dict) and "error" not in found:
                return float(found["x"]), float(found["y"])

            if time.monotonic() >= deadline:
                reason = found.get("error") if isinstance(found, dict) else found
                raise BrowserError(f"Cannot click {selector!r}: {reason}.")

            time.sleep(0.05)

    def click(self, selector: str, seconds: float = 0.0) -> None:
        """Click the centre of the element with a real mouse press and release.

        Parameters
        ----------
        selector : str
            CSS selector of the element; the first match is clicked.
        seconds : float, default=0.0
            How long to wait for the element to be present, shown and
            enabled; 0 checks once.

        Raises
        ------
        BrowserError
            If the element is absent, hidden, disabled or covered, or keeps
            moving away from the pointer for a second.
        """
        # The element is measured again under the pointer just before the press:
        # content that arrives late (a folder list, a result) can shift it between
        # the measurement and the press, and the press would land elsewhere.
        deadline = time.monotonic() + max(seconds, SETTLE_SECONDS)

        while True:
            x, y = self._target(selector, seconds)
            self.mouse_move(x, y)

            if self.eval(_STILL_UNDER % (json.dumps(selector), x, y)) is True:
                break

            if time.monotonic() >= deadline:
                raise BrowserError(f"Cannot click {selector!r}: it keeps moving.")

            time.sleep(0.05)

        for kind in ("mousePressed", "mouseReleased"):
            self.send(
                "Input.dispatchMouseEvent",
                type=kind,
                x=x,
                y=y,
                button="left",
                buttons=1 if kind == "mousePressed" else 0,
                clickCount=1,
            )

    def drag(self, start: tuple[float, float], end: tuple[float, float]) -> None:
        """Press the left button at ``start``, move to ``end`` and release."""
        self.mouse_move(*start)
        self.send(
            "Input.dispatchMouseEvent",
            type="mousePressed",
            x=start[0],
            y=start[1],
            button="left",
            buttons=1,
            clickCount=1,
        )

        for step in range(1, 6):
            x = start[0] + (end[0] - start[0]) * step / 5
            y = start[1] + (end[1] - start[1]) * step / 5
            self.send(
                "Input.dispatchMouseEvent",
                type="mouseMoved",
                x=x,
                y=y,
                button="left",
                buttons=1,
            )

        self.send(
            "Input.dispatchMouseEvent",
            type="mouseReleased",
            x=end[0],
            y=end[1],
            button="left",
            buttons=0,
            clickCount=1,
        )

    def type(self, selector: str, text: str, seconds: float = 0.0) -> None:
        """Focus the element, select its content and insert ``text``.

        ``seconds`` is how long to wait for the element to be present.
        """
        deadline = time.monotonic() + seconds

        while True:
            state = self.eval(_FOCUS_ELEMENT % json.dumps(selector))

            if not state:
                break

            if time.monotonic() >= deadline:
                raise BrowserError(f"Cannot type into {selector!r}: {state}.")

            time.sleep(0.05)

        self.send("Input.insertText", text=text)

    def mouse_move(self, x: float, y: float) -> None:
        """Move the mouse to ``(x, y)`` CSS px of the viewport."""
        self.send("Input.dispatchMouseEvent", type="mouseMoved", x=x, y=y)

    def screenshot(self, path: Path) -> Path:
        """Save a PNG of the viewport to ``path``."""
        data = self.send("Page.captureScreenshot", format="png")["data"]
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(data))
        return path

    def problems(self) -> list[str]:
        """Return the problems the page reported so far, as strings.

        Console errors and failed assertions, uncaught exceptions, and the
        errors of the browser log (failed requests and content-security-policy
        violations among them). The events already sent are read first.
        """
        if self.socket is not None and not self._closed:
            self.send("Runtime.evaluate", expression="0")

        return list(self._problems)

    # -- stop ------------------------------------------------------------------

    def close(self) -> None:
        """Stop Chrome by its PID, wait for it, and remove the profile."""
        if self._closed:
            return

        self._closed = True

        try:
            if self.socket is not None:
                try:
                    self.socket.close()
                except (OSError, websocket.WebSocketException):
                    pass

            process = self.process

            if process is not None and process.poll() is None:
                # SIGTERM to the Chrome started here, by its PID; SIGKILL if
                # it does not exit in time.
                process.terminate()

                try:
                    process.wait(timeout=STOP_SECONDS)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=STOP_SECONDS)

            if process is not None:
                self._stop_group(process.pid)
        finally:
            shutil.rmtree(self.profile, ignore_errors=True)

    @staticmethod
    def _stop_group(pgid: int) -> None:
        """Kill what remains of the process group Chrome led, and wait.

        Chrome leads its own group (``start_new_session``), so the group
        holds only the processes it started. macOS refuses to signal a group
        whose remaining members are exiting (EPERM): they are waited for.
        """
        deadline = time.monotonic() + STOP_SECONDS

        while time.monotonic() < deadline:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                return
            except PermissionError:
                pass

            time.sleep(0.05)
