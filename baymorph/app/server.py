"""HTTP server of the BayMorph browser application.

The server is built on the standard library (``http.server``). It binds
``127.0.0.1`` only and serves two things: the static page from the package
folder ``baymorph/app/static/``, and a JSON API under ``/api/v1/`` that reads
and changes the session of one project. Every package call goes through
:mod:`baymorph.app.engine`; every fit runs as the terminal command through
:mod:`baymorph.app.jobs`.

Security
--------
A page of any web site can send requests to ``127.0.0.1``, so every request
is checked, in this order:

1. ``Host`` must be exactly ``127.0.0.1:PORT`` or ``localhost:PORT`` (a
   missing Host is refused), against DNS rebinding; ``Origin``, when present,
   must be ``http://127.0.0.1:PORT`` or ``http://localhost:PORT`` (``null`` is
   refused); ``Sec-Fetch-Site``, when present, must be ``same-origin`` or
   ``none``. A refusal is 403, for static files too.
2. Every ``/api/`` request carries the random token of the server in the
   ``X-BayMorph-Token`` header, compared as bytes in constant time; a token in
   the query string is ignored. A refusal is 401.
3. A POST body has one ``Content-Length`` of at most 8 MB (413 above, and the
   connection is closed; 400 when it is missing, negative or not an integer),
   is never chunked (411), and holds a JSON object (400 otherwise). Nothing
   is read from a client that failed the first two checks.

Every response carries a content security policy that forbids inline
scripts and styles, ``X-Content-Type-Options: nosniff`` and
``Referrer-Policy: no-referrer``; every ``/api/`` response also carries
``Cache-Control: no-store``, and every other response ``Cache-Control:
no-cache``, so that the browser revalidates the page's files and an upgraded
package never runs with old scripts. No response carries a CORS header. The
token is redacted from the server log and is never written to a file.

Paths
-----
Configurations are read and written only directly in ``<project>/configs/``,
after ``resolve()``, with the suffix ``.yaml`` or ``.yml``. Folders are listed
only inside the project. A FITS image may be read from anywhere the user
types, read-only, as the terminal could; a relative path is relative to the
project.

Answers
-------
Every JSON body is an object with ``"schema": "baymorph.app/1"`` and its
payload under one key; an error is ``{"error": message, "schema": ...}``.
Mutating answers also carry the session ``revision`` after the change. A
mutating request may carry the ``revision`` it saw; a stale one is refused
with 409 before any side effect.

Routes under ``/api/v1/`` and the key of their answer:

- ``GET state``: ``session``.
- ``GET events``: Server-Sent Events (below).
- ``GET files?dir=``: ``entries`` of one project folder, not recursive, each
  ``{"name", "path", "kind"}`` with ``kind`` ``dir``, ``fits`` or ``yaml``,
  and ``dir``.
- ``POST open {path, hdu, revision?}``: ``image``, the image record without
  its pixels, which the server keeps in memory.
- ``GET image/meta``: ``image`` and ``pixels``, the description of the
  array (``frame``, ``origin``, ``shape``, ``block``, ``dtype``), with the
  array headers below and ``X-BayMorph-Image-Sha256``.
- ``GET image/data``: the pixels as raw bytes, with the same headers.
- ``POST config/load {path, revision?}``: ``config``.
- ``POST config/validate {text}``: ``validation``; not a mutation.
- ``POST config/save {path, text, base_sha256, revision?}``: ``config``.
- ``GET config/summary?config=``: ``summary``, the configuration as the
  runner resolves it (models, priors as declared, settings, labels).
- ``POST config/gain {path, source, value, base_sha256}``: ``draft``,
  ``{"text", "comments_dropped"}``: the configuration's text with a new
  effective gain. Not a mutation: nothing is written, and the page saves the
  draft through ``config/save``.
- ``GET namespace/suggest?config=``: ``namespace``.
- ``GET gain-sources``: ``gain_sources``.
- ``POST runs {config, mode, revision?}``: ``run``; ``mode`` is ``fast`` or
  ``evidence``.
- ``POST runs/<id>/cancel {revision?}``: ``cancelled``.
- ``GET runs/<id>/log``: the log of a run of the session, as
  ``text/plain; charset=utf-8``, so that a new tab can replay it.
- ``GET results?config=&model=&mode=``: ``results``.
- ``GET results/array?config=&model=&mode=&which=``: raw bytes.
- ``GET figures/corner.svg?config=&model=&mode=``: ``image/svg+xml``.
- ``GET figures/corner.png?config=&model=&mode=&size=``: ``image/png``;
  ``size`` is ``small`` (the thumbnail) or ``large``.
- ``GET products/<name>?config=&model=&mode=``: the file, as an attachment.

Results, arrays, figures and products are refused with 409 while a fit of
this server runs, and with 404 while the products of the requested mode are
not complete.

Errors map to statuses, most specific first: ``ProductsUnavailable`` 404,
``FileChangedOnDisk`` 409, ``PackageError`` 422 (the package's message
verbatim), ``PermissionError`` 403, ``FileNotFoundError`` 404, ``ValueError``
400 (also the server's own checks of a request), ``JobBusy`` 409,
``StaleRevision`` 409, anything else 500 with ``"<ExceptionType>: <message>"``
and its traceback in the server log.

Arrays on the wire
------------------
An array is sent as ``application/octet-stream``: the bytes of a C-contiguous
array, row 0 first (NumPy ``[y, x]`` order), little-endian ``<f4`` for images
or ``|u1`` for masks (1 = excluded). Its headers are ``X-BayMorph-Frame``
(``whole_image``, ``working_region`` or ``cutout``), ``X-BayMorph-Origin:
<x>,<y>`` (the zero-based whole-image pixel of ``array[0, 0]``, in
scientific order), ``X-BayMorph-Shape: <rows>,<columns>`` (NumPy order),
``X-BayMorph-Block`` (1, or the block side of a display-only preview) and
``X-BayMorph-Dtype``. In JSON a pair is never bare: ``"origin": {"x", "y"}``
and ``"shape": {"rows", "columns"}``.

Events
------
``GET events`` answers ``text/event-stream``. Its first message is
``{"type": "session", "session": snapshot}``; then come the session changes,
the log lines ``{"type": "log", "run", "line"}`` and the run records
``{"type": "run", "run"}``, each as ``data: <one-line JSON>`` and a blank
line, with a ``: heartbeat`` comment every ``HEARTBEAT_SECONDS``. A
subscriber whose queue overflows is dropped and its stream ended; the page
reconnects and gets a new snapshot.
"""

from __future__ import annotations

import json
import os
import queue
import re
import secrets
import signal
import sys
import threading
import traceback
import webbrowser
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, unquote, urlsplit

from baymorph.app import engine, jobs
from baymorph.app.engine import FileChangedOnDisk, PackageError, ProductsUnavailable
from baymorph.app.jobs import JobBusy
from baymorph.app.session import STATE_FOLDER, SessionStore, StaleRevision

__all__ = ["API", "SCHEMA", "AppServer", "make_server", "serve"]

API = "/api/v1"
SCHEMA = "baymorph.app/1"

CONTENT_SECURITY_POLICY = (
    "default-src 'self'; img-src 'self' blob: data:; object-src 'none'; "
    "frame-ancestors 'self'; base-uri 'none'; form-action 'none'"
)

MAX_BODY_BYTES = 8 * 1024 * 1024
"""Largest request body read, in bytes."""

HEARTBEAT_SECONDS = 15.0
"""Interval of the heartbeat comments of an idle event stream."""

SUBSCRIBER_QUEUE_SIZE = 10_000
"""Messages waiting for one event stream before it is dropped."""

HANDLER_TIMEOUT_SECONDS = 60
"""Socket timeout of a connection, reading or writing."""

CLOSE_WAIT_SECONDS = 5.0
"""Longest wait of ``AppServer.close`` for each event stream to end."""

MAX_QUERY_FIELDS = 32

MODES = ("fast", "evidence")

STATIC_ROOT = Path(__file__).resolve().parent / "static"
"""Folder of the page; a URL path outside ``/api/`` names a file in it."""

STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ttf": "font/ttf",
    ".woff2": "font/woff2",
    ".webmanifest": "application/manifest+json",
}
"""Media types of the static files; a file of another suffix is not served."""

PRODUCT_TYPES = {
    ".pdf": "application/pdf",
    ".txt": "text/plain; charset=utf-8",
    ".json": "application/json",
    ".yaml": "text/plain; charset=utf-8",
    ".npz": "application/octet-stream",
    ".png": "image/png",
    ".svg": "image/svg+xml",
}
"""Media types of the product files a fit writes."""

FITS_SUFFIXES = (".fits", ".fit", ".fts", ".fits.gz", ".fits.fz")
YAML_SUFFIXES = (".yaml", ".yml")

ARRAY_FRAMES = ("whole_image", "working_region", "cutout")
ARRAY_DTYPES = ("<f4", "|u1")

_RUN_ID = r"[0-9A-Za-z_-]+"
_CANCEL_ROUTE = re.compile(rf"runs/({_RUN_ID})/cancel")
_LOG_ROUTE = re.compile(rf"runs/({_RUN_ID})/log")
_PRODUCT_ROUTE = re.compile(r"products/([0-9A-Za-z_.-]+)")
_DECIMAL = re.compile(r"[0-9]{1,16}")
_TOKEN_IN_QUERY = re.compile(r"(token=)[^&\s\"']*", re.IGNORECASE)
_CONTROL_CHARACTERS = {
    code: f"\\x{code:02x}" for code in (*range(0x20), *range(0x7F, 0xA0))
}
_TEXT_CONTROL_CHARACTERS = {
    code: escape for code, escape in _CONTROL_CHARACTERS.items() if code not in (9, 10)
}
_REDACTED = "<redacted>"
_END = object()


class _Refusal(Exception):
    """A request refused with a given status, before or beside the routes."""

    def __init__(
        self, status: int, message: str, headers: Mapping[str, str] | None = None
    ) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.headers = dict(headers or {})


def _status_for(error: BaseException) -> int:
    """Return the HTTP status of an exception raised by a route."""
    for kind, status in (
        (ProductsUnavailable, 404),
        (FileChangedOnDisk, 409),
        (PackageError, 422),
        (PermissionError, 403),
        (FileNotFoundError, 404),
        (ValueError, 400),
        (JobBusy, 409),
        (StaleRevision, 409),
    ):
        if isinstance(error, kind):
            return status

    return 500


def _json_bytes(payload: Any) -> bytes:
    """Serialise an answer; NaN, infinities and non-JSON values are refused."""
    try:
        return json.dumps(payload, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise RuntimeError(f"The answer cannot be written as JSON: {error}") from error


def _refuse_constant(name: str) -> Any:
    """Refuse the NaN and infinity literals that Python's JSON reader accepts."""
    raise ValueError(f"{name} is not valid JSON")


def _array_description(payload: Any) -> dict[str, Any]:
    """Describe an array payload of the engine, checking the wire convention."""
    array = payload.array
    dtype = array.dtype.str

    if (
        array.ndim != 2
        or dtype not in ARRAY_DTYPES
        or not array.flags.c_contiguous
        or payload.frame not in ARRAY_FRAMES
    ):
        raise RuntimeError(
            "The engine returned an array outside the wire convention: "
            f"{array.ndim} dimensions, dtype {dtype}, frame {payload.frame!r}."
        )

    x, y = (int(value) for value in payload.origin)
    rows, columns = (int(side) for side in array.shape)

    return {
        "frame": payload.frame,
        "origin": {"x": x, "y": y},
        "shape": {"rows": rows, "columns": columns},
        "block": int(payload.block),
        "dtype": dtype,
    }


def _array_headers(description: Mapping[str, Any]) -> dict[str, str]:
    """Return the headers that carry the description of an array."""
    origin = description["origin"]
    shape = description["shape"]

    return {
        "X-BayMorph-Frame": description["frame"],
        "X-BayMorph-Origin": f"{origin['x']},{origin['y']}",
        "X-BayMorph-Shape": f"{shape['rows']},{shape['columns']}",
        "X-BayMorph-Block": str(description["block"]),
        "X-BayMorph-Dtype": description["dtype"],
    }


def _kind_of(name: str, target: Path) -> str | None:
    """Return the listing kind of a folder entry, or None to skip it."""
    if target.is_dir():
        return "dir"

    if not target.is_file():
        return None

    lowered = name.lower()

    if lowered.endswith(FITS_SUFFIXES):
        return "fits"

    if lowered.endswith(YAML_SUFFIXES):
        return "yaml"

    return None


class _Subscriber:
    """The bounded queue of one event stream."""

    def __init__(self, size: int) -> None:
        self.queue: queue.Queue[Any] = queue.Queue(maxsize=size)
        self.dropped = False
        self.thread = threading.current_thread()

    def offer(self, frame: bytes) -> bool:
        """Queue a frame; return False, and mark the stream dropped, when full."""
        try:
            self.queue.put_nowait(frame)
        except queue.Full:
            self.dropped = True
            return False

        return True

    def end(self) -> None:
        """Ask the handler of the stream to return."""
        self.dropped = True

        try:
            self.queue.put_nowait(_END)
        except queue.Full:
            # The handler is not waiting: it reads the full queue and stops.
            pass


class AppServer(ThreadingHTTPServer):
    """The application server of one project, bound to ``127.0.0.1``.

    Build it with :func:`make_server`. Attributes ``token``, ``port`` and
    ``url`` give its address; ``serve_forever()`` serves until
    ``shutdown()`` is called from another thread, and ``close()`` ends the
    event streams and closes the socket.

    Parameters
    ----------
    project : pathlib.Path
        Resolved project folder.
    port : int
        Port to bind; 0 lets the system choose a free one.
    environment : dict
        Environment captured when the server started, for the fit children.
    """

    request_queue_size = 64
    daemon_threads = True

    def __init__(
        self, project: Path, *, port: int, environment: dict[str, str]
    ) -> None:
        self.project = project
        self.environment = environment
        self.token = secrets.token_urlsafe(32)
        self.mutation_lock = threading.Lock()
        self._subscribers_lock = threading.Lock()
        self._subscribers: list[_Subscriber] = []
        self._closing = False
        self._image_lock = threading.Lock()
        self._image: tuple[dict[str, Any], Any] | None = None
        self._runner_lock = threading.Lock()
        self._runner: Any = None
        self._runs_lock = threading.Lock()
        self._seen_runs: set[str] = set()
        self._run_models: list[str] | None = None
        self.store = SessionStore(project, on_change=self._session_changed)
        super().__init__(("127.0.0.1", port), _Handler)

    # -- address ---------------------------------------------------------------

    @property
    def port(self) -> int:
        """Port the server listens on."""
        return int(self.server_address[1])

    @property
    def url(self) -> str:
        """Address of the page, with the token in the query."""
        return f"http://127.0.0.1:{self.port}/?token={self.token}"

    # -- log -------------------------------------------------------------------

    def redact(self, text: str) -> str:
        """Remove the token from a text bound for the log."""
        text = text.replace(self.token, _REDACTED)
        return _TOKEN_IN_QUERY.sub(rf"\1{_REDACTED}", text)

    def log(self, text: str) -> None:
        """Write a line to the server log, standard error, without the token."""
        sys.stderr.write(self.redact(text) + "\n")

    # -- image held in memory --------------------------------------------------

    def set_image(self, record: dict[str, Any], pixels: Any) -> None:
        """Keep the pixels of the image opened last."""
        with self._image_lock:
            self._image = (record, pixels)

    def current_image(self) -> tuple[dict[str, Any], Any]:
        """Return the image opened in this process, or refuse with 404."""
        with self._image_lock:
            image = self._image

        if image is None:
            raise _Refusal(404, "No image is open: open it again.")

        return image

    # -- jobs ------------------------------------------------------------------

    def runner(self) -> Any:
        """Return the job runner, built at its first use.

        The runner gets the environment captured when the server started; it
        derives the children's environment from it.
        """
        with self._runner_lock:
            if self._runner is None:
                self._runner = jobs.JobRunner(
                    self.project, self.environment, self.publish
                )

            return self._runner

    def current_runner(self) -> Any:
        """Return the job runner, or None before the first fit."""
        with self._runner_lock:
            return self._runner

    def job_running(self) -> bool:
        """Return whether a fit started by this server is running."""
        runner = self.current_runner()
        return runner is not None and bool(runner.busy())

    def stop_job(self) -> bool:
        """Stop a running fit; return whether one was running."""
        runner = self.current_runner()

        if runner is None or not runner.busy():
            return False

        runner.shutdown()
        return True

    def expect_run_models(self, models: list[str] | None) -> None:
        """Keep the models of the run being started, for its first record."""
        with self._runs_lock:
            self._run_models = None if models is None else list(models)

    def publish(self, message: dict[str, Any]) -> None:
        """Receive a message of the job runner and pass it on.

        Run records are merged into the session; the first record of a new run
        gets the models kept by :meth:`expect_run_models`, and the outcome of
        every model is recorded after the final one. Log lines go to the event
        streams only. Thread-safe; it never takes the mutation lock.
        """
        kind = message.get("type")

        if kind == "log":
            self._broadcast(message)
            return

        if kind != "run":
            raise ValueError(f"Unknown message type from the job runner: {kind!r}.")

        record = dict(message["run"])

        with self._runs_lock:
            if record["id"] not in self._seen_runs:
                self._seen_runs.add(record["id"])

                if self._run_models is not None:
                    record["models"] = self._run_models
                    self._run_models = None

        stored = self.store.upsert_run(record)
        self._broadcast({"type": "run", "run": stored})

        if record.get("status") == "exited":
            self._record_outcomes(stored)

    def _record_outcomes(self, record: dict[str, Any]) -> None:
        """Record the outcome of every model of a finished run."""
        try:
            outcomes = [
                engine.run_outcome(Path(record["config"]), model, record["mode"])
                for model in record.get("models") or []
            ]
        except Exception as error:
            # Recorded in the run and logged with its traceback, never hidden.
            self.log(
                f"The outcomes of run {record['id']} could not be read:\n"
                + traceback.format_exc().translate(_TEXT_CONTROL_CHARACTERS)
            )
            change = {
                "id": record["id"],
                "outcomes_error": f"{type(error).__name__}: {error}",
            }
        else:
            change = {"id": record["id"], "outcomes": outcomes}

        self._broadcast({"type": "run", "run": self.store.upsert_run(change)})

    # -- event streams ---------------------------------------------------------

    def _session_changed(self, snapshot: dict[str, Any]) -> None:
        self._broadcast({"type": "session", "session": snapshot})

    def _broadcast(self, message: dict[str, Any]) -> None:
        frame = b"data: " + _json_bytes(message) + b"\n\n"

        with self._subscribers_lock:
            for subscriber in list(self._subscribers):
                if not subscriber.offer(frame):
                    self._subscribers.remove(subscriber)

    def subscribe(self) -> _Subscriber | None:
        """Add an event stream; None once the server is closing."""
        with self._subscribers_lock:
            if self._closing:
                return None

            subscriber = _Subscriber(SUBSCRIBER_QUEUE_SIZE)
            self._subscribers.append(subscriber)
            return subscriber

    def unsubscribe(self, subscriber: _Subscriber) -> None:
        """Remove an event stream."""
        with self._subscribers_lock:
            if subscriber in self._subscribers:
                self._subscribers.remove(subscriber)

    def subscriber_count(self) -> int:
        """Return the number of open event streams."""
        with self._subscribers_lock:
            return len(self._subscribers)

    # -- closing ---------------------------------------------------------------

    def close(self) -> None:
        """End every event stream, wait for its handler, close the socket.

        Call it after ``shutdown()`` when ``serve_forever()`` runs in another
        thread. The handler threads are daemon threads, which
        ``server_close()`` does not join, so the handlers of the event streams
        are joined here, each for at most ``CLOSE_WAIT_SECONDS``. A running
        fit is not stopped here: :func:`serve` does it.
        """
        with self._subscribers_lock:
            if self._closing:
                return

            self._closing = True
            subscribers, self._subscribers = self._subscribers, []

        for subscriber in subscribers:
            subscriber.end()

        for subscriber in subscribers:
            if subscriber.thread is not threading.current_thread():
                subscriber.thread.join(CLOSE_WAIT_SECONDS)

        self.server_close()


class _Handler(BaseHTTPRequestHandler):
    """Handler of one connection: checks, then a static file or an API route."""

    server: AppServer
    timeout = HANDLER_TIMEOUT_SECONDS
    _responded = False

    _GET_ROUTES = {
        "state": "_get_state",
        "events": "_get_events",
        "files": "_get_files",
        "image/meta": "_get_image_meta",
        "image/data": "_get_image_data",
        "namespace/suggest": "_get_namespace",
        "gain-sources": "_get_gain_sources",
        "config/summary": "_get_config_summary",
        "results": "_get_results",
        "results/array": "_get_result_array",
        "figures/corner.svg": "_get_corner",
        "figures/corner.png": "_get_corner_png",
    }

    _POST_ROUTES = {
        "open": "_post_open",
        "config/load": "_post_config_load",
        "config/validate": "_post_config_validate",
        "config/save": "_post_config_save",
        "config/gain": "_post_config_gain",
        "runs": "_post_runs",
    }

    # -- plumbing --------------------------------------------------------------

    def version_string(self) -> str:
        return "BayMorph"

    def log_message(self, format: str, *args: Any) -> None:
        message = (format % args).translate(_CONTROL_CHARACTERS)
        self.server.log(
            f"{self.address_string()} - [{self.log_date_time_string()}] {message}"
        )

    def end_headers(self) -> None:
        self.send_header("Content-Security-Policy", CONTENT_SECURITY_POLICY)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")

        path = urlsplit(getattr(self, "path", "") or "").path

        if path == "/api" or path.startswith("/api/"):
            self.send_header("Cache-Control", "no-store")
        else:
            self.send_header("Cache-Control", "no-cache")

        super().end_headers()

    def send_error(
        self, code: int, message: str | None = None, explain: str | None = None
    ) -> None:
        # The errors that http.server finds itself (malformed request line,
        # unknown method, request line too long) get the JSON error body too,
        # sent as HTTP/1.0: an HTTP/0.9 answer would carry no headers.
        if getattr(self, "request_version", "") == "HTTP/0.9":
            self.request_version = "HTTP/1.0"

        text = message or self.responses.get(code, ("Error", ""))[0]
        self.log_error("code %d, message %s", code, text)
        self.close_connection = True
        body = _json_bytes({"error": text, "schema": SCHEMA})
        self._responded = True
        self.send_response(code)
        self.send_header("Connection", "close")
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()

        if getattr(self, "command", "") != "HEAD" and code >= 200 and code not in (
            204,
            304,
        ):
            self.wfile.write(body)

    def _send_bytes(
        self,
        body: bytes,
        content_type: str,
        *,
        status: int = 200,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        self._responded = True
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))

        for name, value in (headers or {}).items():
            self.send_header(name, value)

        self.end_headers()
        self.wfile.write(body)

    def _send_json(
        self,
        payload: Mapping[str, Any],
        *,
        status: int = 200,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        body = _json_bytes({**payload, "schema": SCHEMA})
        self._send_bytes(body, "application/json", status=status, headers=headers)

    def _send_file(
        self, path: Path, content_type: str, headers: Mapping[str, str] | None = None
    ) -> None:
        with path.open("rb") as stream:
            size = os.fstat(stream.fileno()).st_size
            self._responded = True
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(size))

            for name, value in (headers or {}).items():
                self.send_header(name, value)

            self.end_headers()
            remaining = size

            # A log still being written may grow: send the size announced.
            while remaining > 0:
                chunk = stream.read(min(remaining, 1 << 20))

                if not chunk:
                    break

                self.wfile.write(chunk)
                remaining -= len(chunk)

    def _revision(self) -> int:
        return int(self.server.store.snapshot()["revision"])

    def _log_traceback(self) -> None:
        """Log the exception being handled, its lines kept."""
        self.server.log(
            f"Error while answering {self.requestline!r}:\n"
            + traceback.format_exc().translate(_TEXT_CONTROL_CHARACTERS)
        )

    # -- entry points ----------------------------------------------------------

    def do_GET(self) -> None:
        self._handle("GET")

    def do_POST(self) -> None:
        self._handle("POST")

    def _handle(self, method: str) -> None:
        self._responded = False

        try:
            if self.request_version == "HTTP/0.9":
                self.request_version = "HTTP/1.0"
                raise _Refusal(400, "HTTP/0.9 requests are refused.")

            if not self.path.startswith("/") or self.path.startswith("//"):
                raise _Refusal(400, "The request target must be a path.")

            parts = urlsplit(self.path)
            self._check_origin()

            if parts.path == "/api" or parts.path.startswith("/api/"):
                self._check_token()
                self._api(method, parts.path, parts.query)
            elif method == "GET":
                self._static(parts.path)
            else:
                raise _Refusal(
                    405, "Static files are served to GET only.", {"Allow": "GET"}
                )
        except _Refusal as refusal:
            if refusal.status in (411, 413):
                self.close_connection = True

            self._answer_error(refusal.status, refusal.message, refusal.headers)
        except Exception as error:
            status = _status_for(error)

            if self._responded:
                # The answer has started: only the log can tell.
                self.close_connection = True

                if not isinstance(error, (ConnectionError, TimeoutError)):
                    self._log_traceback()

                return

            if status == 500:
                self._log_traceback()
                message = f"{type(error).__name__}: {error}"
            else:
                message = str(error)

            self._answer_error(status, message)

    def _answer_error(
        self, status: int, message: str, headers: Mapping[str, str] | None = None
    ) -> None:
        if self._responded:
            self.close_connection = True
            return

        if status in (411, 413):
            headers = {**(headers or {}), "Connection": "close"}

        self._send_json({"error": message}, status=status, headers=headers)

    # -- checks ----------------------------------------------------------------

    def _check_origin(self) -> None:
        port = self.server.port
        hosts = self.headers.get_all("Host") or []
        allowed_hosts = (f"127.0.0.1:{port}", f"localhost:{port}")

        if len(hosts) != 1 or hosts[0] not in allowed_hosts:
            raise _Refusal(
                403, "Refused: the Host header must be 127.0.0.1 or localhost here."
            )

        origins = self.headers.get_all("Origin") or []
        allowed = (f"http://127.0.0.1:{port}", f"http://localhost:{port}")

        if len(origins) > 1 or (origins and origins[0] not in allowed):
            raise _Refusal(403, "Refused: a request from another origin.")

        sites = self.headers.get_all("Sec-Fetch-Site") or []

        if len(sites) > 1 or (sites and sites[0] not in ("same-origin", "none")):
            raise _Refusal(403, "Refused: a cross-site request.")

    def _check_token(self) -> None:
        given = self.headers.get_all("X-BayMorph-Token") or []
        expected = self.server.token.encode("ascii")

        if len(given) != 1 or not secrets.compare_digest(
            given[0].encode("utf-8", "replace"), expected
        ):
            raise _Refusal(401, "Missing or wrong access token.")

    def _json_body(self) -> dict[str, Any]:
        if self.headers.get_all("Transfer-Encoding"):
            raise _Refusal(411, "Chunked request bodies are refused: send a length.")

        lengths = self.headers.get_all("Content-Length") or []

        if len(lengths) != 1:
            raise _Refusal(400, "A POST needs one Content-Length header.")

        text = lengths[0].strip()

        if not _DECIMAL.fullmatch(text):
            raise _Refusal(400, "The Content-Length must be a non-negative integer.")

        length = int(text)

        if length > MAX_BODY_BYTES:
            raise _Refusal(413, f"The request body exceeds {MAX_BODY_BYTES} bytes.")

        if length == 0:
            return {}

        data = self.rfile.read(length)

        if len(data) != length:
            raise _Refusal(400, "The request body is shorter than its length.")

        try:
            payload = json.loads(data.decode("utf-8"), parse_constant=_refuse_constant)
        except (RecursionError, ValueError) as error:
            raise _Refusal(
                400, f"The request body is not valid JSON: {error}"
            ) from None

        if not isinstance(payload, dict):
            raise _Refusal(400, "The request body must be a JSON object.")

        return payload

    def _check_revision(self, body: Mapping[str, Any]) -> None:
        """Refuse a stale revision; call it under the mutation lock."""
        if "revision" not in body:
            return

        revision = body["revision"]

        if type(revision) is not int:
            raise ValueError("'revision' must be an integer.")

        current = self.server.store.snapshot()["revision"]

        if revision != current:
            raise StaleRevision(
                f"The session is at revision {current}, not {revision}: reload it."
            )

    # -- requests --------------------------------------------------------------

    @staticmethod
    def _text(source: Mapping[str, Any], key: str) -> str:
        if key not in source:
            raise ValueError(f"The request needs {key!r}.")

        value = source[key]

        if not isinstance(value, str) or not value:
            raise ValueError(f"{key!r} must be a non-empty string.")

        return value

    @staticmethod
    def _query(text: str) -> dict[str, str]:
        try:
            pairs = parse_qsl(
                text,
                keep_blank_values=True,
                max_num_fields=MAX_QUERY_FIELDS,
                errors="strict",
            )
        except ValueError as error:
            raise ValueError(f"The query string is not valid: {error}") from None

        query: dict[str, str] = {}

        for key, value in pairs:
            if key in query:
                raise ValueError(f"The query repeats {key!r}.")

            query[key] = value

        return query

    def _mode(self, source: Mapping[str, Any]) -> str:
        mode = self._text(source, "mode")

        if mode not in MODES:
            raise ValueError("'mode' must be 'fast' or 'evidence'.")

        return mode

    # -- paths -----------------------------------------------------------------

    def _under_project(self, text: str) -> Path:
        if "\x00" in text:
            raise ValueError("A path cannot hold a NUL character.")

        given = Path(text).expanduser()
        candidate = given if given.is_absolute() else self.server.project / given

        try:
            return candidate.resolve()
        except RuntimeError as error:
            # pathlib reports a symbolic-link loop as RuntimeError.
            raise ValueError(f"The path cannot be resolved: {error}") from None

    def _shown(self, path: Path) -> str:
        """The path recorded in the session: relative inside the project."""
        project = self.server.project

        if path.is_relative_to(project):
            return path.relative_to(project).as_posix()

        return str(path)

    def _config_path(self, text: str) -> Path:
        path = self._under_project(text)
        configs = self.server.project / "configs"

        if path.parent != configs:
            raise PermissionError(
                "Configurations are read and written only directly in the "
                "configs/ folder of the project."
            )

        if path.suffix not in YAML_SUFFIXES:
            raise ValueError("A configuration is a .yaml or .yml file.")

        return path

    def _project_folder(self, text: str) -> Path:
        project = self.server.project
        folder = self._under_project(text) if text else project

        if not folder.is_relative_to(project):
            raise PermissionError("Only folders inside the project are listed.")

        if any(part.startswith(".") for part in folder.relative_to(project).parts):
            raise PermissionError("Hidden folders are not listed.")

        if not folder.exists():
            raise FileNotFoundError(f"No such folder in the project: {text}")

        if not folder.is_dir():
            raise ValueError(f"Not a folder: {text}")

        return folder

    # -- static files ----------------------------------------------------------

    def _static(self, path: str) -> None:
        not_found = _Refusal(404, "Not found.")

        try:
            decoded = unquote(path, errors="strict")
        except UnicodeDecodeError:
            raise not_found from None

        if "\x00" in decoded or "\\" in decoded:
            raise not_found

        root = Path(STATIC_ROOT).resolve()
        target = (root / (decoded[1:] or "index.html")).resolve()

        if not target.is_relative_to(root) or not target.is_file():
            raise not_found

        content_type = STATIC_TYPES.get(target.suffix)

        if content_type is None:
            raise not_found

        self._send_bytes(target.read_bytes(), content_type)

    # -- API -------------------------------------------------------------------

    def _api(self, method: str, path: str, query_text: str) -> None:
        # An authorised body is read before routing, so that every answer
        # follows a complete request.
        body = self._json_body() if method == "POST" else {}

        if not path.startswith(API + "/"):
            raise _Refusal(404, "Unknown API route.")

        route = path[len(API) + 1 :]

        if method == "GET":
            name = self._GET_ROUTES.get(route)

            if name is not None:
                return getattr(self, name)(self._query(query_text))

            match = _PRODUCT_ROUTE.fullmatch(route)

            if match is not None:
                return self._get_product(match.group(1), self._query(query_text))

            match = _LOG_ROUTE.fullmatch(route)

            if match is not None:
                return self._get_run_log(match.group(1))
        elif method == "POST":
            name = self._POST_ROUTES.get(route)

            if name is not None:
                return getattr(self, name)(body)

            match = _CANCEL_ROUTE.fullmatch(route)

            if match is not None:
                return self._post_cancel(match.group(1), body)

        raise _Refusal(404, "Unknown API route.")

    def _get_state(self, query: dict[str, str]) -> None:
        self._send_json({"session": self.server.store.snapshot()})

    def _get_events(self, query: dict[str, str]) -> None:
        subscriber = self.server.subscribe()

        if subscriber is None:
            raise _Refusal(503, "The server is closing.")

        try:
            # Subscribed before the snapshot, so no change falls in between.
            first = {"type": "session", "session": self.server.store.snapshot()}
            frame = b"data: " + _json_bytes(first) + b"\n\n"
            self._responded = True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(frame)

            while True:
                try:
                    item = subscriber.queue.get(timeout=HEARTBEAT_SECONDS)
                except queue.Empty:
                    item = b": heartbeat\n\n"

                if item is _END or subscriber.dropped:
                    break

                self.wfile.write(item)
        except (ConnectionError, TimeoutError):
            # The client has gone; its queue is removed below.
            self.close_connection = True
        finally:
            self.server.unsubscribe(subscriber)

    def _get_files(self, query: dict[str, str]) -> None:
        project = self.server.project
        folder = self._project_folder(query.get("dir", ""))
        entries = []

        for name in sorted(os.listdir(folder)):
            if name.startswith("."):
                continue

            try:
                target = (folder / name).resolve()
            except (OSError, RuntimeError):
                # A broken or looping link is not listed.
                continue

            if not target.is_relative_to(project):
                continue

            kind = _kind_of(name, target)

            if kind is not None:
                entries.append(
                    {
                        "name": name,
                        "path": (folder / name).relative_to(project).as_posix(),
                        "kind": kind,
                    }
                )

        self._send_json({"entries": entries, "dir": self._shown(folder)})

    def _post_open(self, body: dict[str, Any]) -> None:
        target = self._under_project(self._text(body, "path"))
        hdu = body.get("hdu")

        if isinstance(hdu, bool) or not isinstance(hdu, (int, str, type(None))):
            raise ValueError("'hdu' must be an integer, a string or null.")

        with self.server.mutation_lock:
            self._check_revision(body)
            opened = engine.open_image(target, hdu)
            pixels = opened.pop("pixels")
            _array_description(pixels)
            record = {**opened, "path": self._shown(target)}
            self.server.store.update(image=record)
            self.server.set_image(record, pixels)
            self.server.store.note(
                "image_opened",
                path=record["path"],
                sha256=record.get("sha256"),
                hdu_index=record.get("hdu_index"),
            )
            revision = self._revision()

        self._send_json({"image": record, "revision": revision})

    def _get_image_meta(self, query: dict[str, str]) -> None:
        record, pixels = self.server.current_image()
        description = _array_description(pixels)
        headers = _array_headers(description)
        headers["X-BayMorph-Image-Sha256"] = str(record["sha256"])
        self._send_json({"image": record, "pixels": description}, headers=headers)

    def _get_image_data(self, query: dict[str, str]) -> None:
        record, pixels = self.server.current_image()
        headers = _array_headers(_array_description(pixels))
        headers["X-BayMorph-Image-Sha256"] = str(record["sha256"])
        self._send_bytes(
            pixels.array.tobytes(), "application/octet-stream", headers=headers
        )

    def _post_config_load(self, body: dict[str, Any]) -> None:
        path = self._config_path(self._text(body, "path"))

        with self.server.mutation_lock:
            self._check_revision(body)
            record = {**engine.load_config_text(path), "path": self._shown(path)}
            self.server.store.update(config=record)
            self.server.store.note(
                "config_loaded", path=record["path"], sha256=record.get("sha256")
            )
            revision = self._revision()

        self._send_json({"config": record, "revision": revision})

    def _post_config_validate(self, body: dict[str, Any]) -> None:
        text = body.get("text")

        if not isinstance(text, str):
            raise ValueError("'text' must be a string.")

        self._send_json({"validation": engine.validate_text(text)})

    def _post_config_save(self, body: dict[str, Any]) -> None:
        path = self._config_path(self._text(body, "path"))
        text = body.get("text")

        if not isinstance(text, str):
            raise ValueError("'text' must be a string.")

        if "base_sha256" not in body:
            raise ValueError("The request needs 'base_sha256' (null for a new file).")

        base = body["base_sha256"]

        if base is not None and not isinstance(base, str):
            raise ValueError("'base_sha256' must be a string or null.")

        with self.server.mutation_lock:
            self._check_revision(body)
            # The project's configs/ folder is created at the first save.
            path.parent.mkdir(exist_ok=True)
            saved = engine.save_config_text(path, text, base_sha256=base)
            record = {**saved, "path": self._shown(path)}
            self.server.store.update(config=record)
            self.server.store.note(
                "config_saved", path=record["path"], sha256=record.get("sha256")
            )
            revision = self._revision()

        self._send_json({"config": record, "revision": revision})

    def _get_config_summary(self, query: dict[str, str]) -> None:
        path = self._config_path(self._text(query, "config"))
        self._send_json({"summary": engine.config_summary(path)})

    def _post_config_gain(self, body: dict[str, Any]) -> None:
        # Not a mutation: nothing is written, so no lock and no revision.
        path = self._config_path(self._text(body, "path"))
        source = self._text(body, "source")
        base = self._text(body, "base_sha256")
        draft = engine.set_effective_gain(
            path, source=source, value=body.get("value"), base_sha256=base
        )
        self._send_json({"draft": draft})

    def _get_namespace(self, query: dict[str, str]) -> None:
        path = self._config_path(self._text(query, "config"))
        self._send_json({"namespace": engine.suggest_namespace(path)})

    def _get_gain_sources(self, query: dict[str, str]) -> None:
        self._send_json({"gain_sources": list(engine.GAIN_SOURCES)})

    def _post_runs(self, body: dict[str, Any]) -> None:
        path = self._config_path(self._text(body, "config"))
        mode = self._mode(body)
        server = self.server

        with server.mutation_lock:
            self._check_revision(body)
            validation = engine.load_config_text(path)["validation"]

            if not validation.get("valid"):
                raise PackageError(
                    validation.get("message") or "The configuration is not valid."
                )

            models = list(validation.get("models") or [])
            runner = server.runner()
            server.expect_run_models(models)

            try:
                started = runner.start(path, mode)
            finally:
                server.expect_run_models(None)

            server.store.note(
                "run_started", run=started["id"], mode=mode, config=self._shown(path)
            )
            snapshot = server.store.snapshot()

        record = next(
            (run for run in snapshot["runs"] if run["id"] == started["id"]),
            {**started, "models": models},
        )
        self._send_json({"run": record, "revision": snapshot["revision"]})

    def _post_cancel(self, run_id: str, body: dict[str, Any]) -> None:
        server = self.server

        with server.mutation_lock:
            self._check_revision(body)
            runner = server.current_runner()
            current = None if runner is None else runner.current()

            if current is None or current.get("id") != run_id:
                raise _Refusal(404, f"Run {run_id} is not the current job.")

        # Cancelling waits for the child; the mutation lock is not held.
        self._send_json({"cancelled": bool(runner.cancel())})

    def _get_run_log(self, run_id: str) -> None:
        runs = self.server.store.snapshot()["runs"]
        record = next((run for run in runs if run.get("id") == run_id), None)

        if record is None:
            raise _Refusal(404, f"No run {run_id} in this session.")

        if not isinstance(record.get("log"), str) or not record["log"]:
            raise _Refusal(404, f"Run {run_id} has no log.")

        logs = self.server.project / STATE_FOLDER / "logs"
        path = self._under_project(record["log"])

        if path == logs or not path.is_relative_to(logs):
            raise PermissionError("A run log is read only from the logs folder.")

        if not path.is_file():
            raise _Refusal(404, f"The log of run {run_id} is missing.")

        self._send_file(path, "text/plain; charset=utf-8")

    def _products_of(self, query: dict[str, str]) -> tuple[Path, str, str]:
        config = self._config_path(self._text(query, "config"))
        model = self._text(query, "model")
        mode = self._mode(query)

        if self.server.job_running():
            raise JobBusy(
                "A fit is running in this project: its products are read when "
                "it ends."
            )

        return config, model, mode

    def _get_results(self, query: dict[str, str]) -> None:
        config, model, mode = self._products_of(query)
        results = engine.results(config, model, mode)
        self.server.store.note(
            "results_viewed", model=model, mode=mode, config=self._shown(config)
        )
        self._send_json({"results": results})

    def _get_result_array(self, query: dict[str, str]) -> None:
        config, model, mode = self._products_of(query)
        payload = engine.result_array(config, model, mode, self._text(query, "which"))
        headers = _array_headers(_array_description(payload))
        self._send_bytes(
            payload.array.tobytes(), "application/octet-stream", headers=headers
        )

    def _get_corner(self, query: dict[str, str]) -> None:
        config, model, mode = self._products_of(query)
        self._send_bytes(engine.corner_svg(config, model, mode), "image/svg+xml")

    def _get_corner_png(self, query: dict[str, str]) -> None:
        config, model, mode = self._products_of(query)
        size = self._text(query, "size")
        self._send_bytes(
            engine.corner_png(config, model, mode, size=size), "image/png"
        )

    def _get_product(self, name: str, query: dict[str, str]) -> None:
        config, model, mode = self._products_of(query)
        path = engine.product_file(config, model, mode, name)
        content_type = PRODUCT_TYPES.get(Path(name).suffix)

        if content_type is None:
            raise _Refusal(404, f"Product {name} has no download type.")

        self._send_file(
            Path(path),
            content_type,
            {"Content-Disposition": f'attachment; filename="{name}"'},
        )


def make_server(
    project: Path,
    *,
    port: int = 0,
    environment: Mapping[str, str] | None = None,
) -> AppServer:
    """Build the application server of a project, bound to ``127.0.0.1``.

    Nothing is spawned: the job runner is built when the first fit starts.

    Parameters
    ----------
    project : pathlib.Path
        Existing project folder.
    port : int, default=0
        Port to bind, 0 to 65535; 0 lets the system choose a free port, read
        back after binding.
    environment : mapping, optional
        Environment of the fit children, before the server's own changes.
        Default: a copy of ``os.environ`` taken now.

    Returns
    -------
    AppServer
        The bound server; ``serve_forever()`` starts serving.

    Raises
    ------
    ValueError
        If the project is not an existing folder or the port is invalid.
    """
    folder = Path(project).expanduser()

    if not folder.is_dir():
        raise ValueError(f"The project is not an existing folder: {folder}")

    if isinstance(port, bool) or not isinstance(port, int) or not 0 <= port <= 65535:
        raise ValueError(f"The port must be an integer from 0 to 65535, not {port!r}.")

    captured = dict(os.environ) if environment is None else dict(environment)
    return AppServer(folder.resolve(), port=port, environment=captured)


def serve(project: Path, *, port: int = 0, open_browser: bool = True) -> int:
    """Serve the application of a project until Ctrl-C, SIGTERM or SIGHUP.

    The environment is captured first, for the fit children; then the server
    process alone sets ``BAYMORPH_USETEX=0`` for the figures it draws. On
    exit a running fit is stopped, and the previous signal handlers are
    restored.

    Python's own SIGINT handler is installed even when the server inherits
    SIGINT ignored, as a server started in the background of a script does:
    Ctrl-C then stops the server, and a fit child starts with SIGINT at its
    default (``exec`` resets a caught signal, not an ignored one), so that
    Cancel can interrupt it.

    Parameters
    ----------
    project : pathlib.Path
        Existing project folder.
    port : int, default=0
        Port to bind; 0 lets the system choose a free port.
    open_browser : bool, default=True
        Open the page in the default browser.

    Returns
    -------
    int
        Exit status 0.
    """
    environment = dict(os.environ)
    os.environ["BAYMORPH_USETEX"] = "0"
    server = make_server(project, port=port, environment=environment)
    previous: dict[int, Any] = {}

    def stop(signum: int, frame: Any) -> None:
        raise SystemExit(0)

    try:
        for signum in (signal.SIGTERM, signal.SIGHUP):
            previous[signum] = signal.signal(signum, stop)

        previous[signal.SIGINT] = signal.signal(
            signal.SIGINT, signal.default_int_handler
        )

        print(f"BayMorph app (preview) for {server.project}", flush=True)
        print(f"Open {server.url}", flush=True)
        print("Press Ctrl-C to stop the server.", flush=True)

        if open_browser:
            webbrowser.open(server.url)

        try:
            server.serve_forever()
        except (KeyboardInterrupt, SystemExit):
            pass
    finally:
        try:
            if server.stop_job():
                print("The running fit was stopped.", flush=True)
        finally:
            server.close()

            for signum, handler in previous.items():
                signal.signal(signum, handler)

    return 0
