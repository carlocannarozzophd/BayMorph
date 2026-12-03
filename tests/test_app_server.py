"""Tests for the HTTP server of the browser application."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from html.parser import HTMLParser
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from astropy.io import fits

import baymorph
from baymorph.app import engine, jobs
from baymorph.app import server as server_module
from baymorph.app.engine import (
    ArrayPayload,
    FileChangedOnDisk,
    PackageError,
    ProductsUnavailable,
)
from baymorph.app.jobs import JobBusy
from baymorph.app.server import CONTENT_SECURITY_POLICY, SCHEMA, make_server
from baymorph.app.session import StaleRevision

EXAMPLE_CONFIG = (
    Path(baymorph.__file__).resolve().parent
    / "resources"
    / "configs"
    / "simulated_galaxy.yaml"
)
VALID_YAML = "object:\n  name: galaxy\n"
INVALID_YAML = "object:\n  name: invalid\n"
PACKAGE_MESSAGE = (
    "ValueError: Uniform prior upper bound must be greater than its lower bound."
)
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
SUMMARY = {"object_name": "galaxy", "models": ["single_sersic"], "mode": "fast"}


# -- clients -----------------------------------------------------------------


def call(server, method, path, *, body=None, token=True, headers=None):
    """Send one request with http.client and return status, headers, body."""
    connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=20)
    sent = {}

    if token:
        sent["X-BayMorph-Token"] = server.token if token is True else token

    sent.update(headers or {})
    data = None if body is None else json.dumps(body).encode("utf-8")

    try:
        connection.request(method, path, body=data, headers=sent)
        response = connection.getresponse()
        return SimpleNamespace(
            status=response.status, headers=response.headers, body=response.read()
        )
    finally:
        connection.close()


def payload(answer) -> dict:
    assert answer.headers["Content-Type"] == "application/json"
    decoded = json.loads(answer.body)
    assert decoded["schema"] == SCHEMA
    return decoded


def raw(server, request: bytes) -> SimpleNamespace:
    """Send raw bytes and read the answer until the server closes."""
    with socket.create_connection(("127.0.0.1", server.port), timeout=20) as sock:
        sock.sendall(request)
        received = b""

        while chunk := sock.recv(65536):
            received += chunk

    head, _, body = received.partition(b"\r\n\r\n")
    status_line, *lines = head.decode("latin-1").split("\r\n")
    headers = {}

    for line in lines:
        name, _, value = line.partition(":")
        headers[name.strip().lower()] = value.strip()

    return SimpleNamespace(
        status=int(status_line.split()[1]), headers=headers, body=body
    )


def head_lines(server, *lines: str, token: bool = True) -> bytes:
    """Build a raw request from its first lines, with Host and token."""
    fields = [*lines, f"Host: 127.0.0.1:{server.port}"]

    if token:
        fields.append(f"X-BayMorph-Token: {server.token}")

    return ("\r\n".join(fields) + "\r\n\r\n").encode("latin-1")


class EventStream:
    """Read an event stream over a raw socket."""

    def __init__(self, server) -> None:
        self.sock = socket.create_connection(("127.0.0.1", server.port), timeout=10)
        self.sock.sendall(head_lines(server, "GET /api/v1/events HTTP/1.1"))
        self.buffer = b""
        head = self._until(b"\r\n\r\n").decode("latin-1")
        self.status = int(head.split("\r\n")[0].split()[1])
        self.headers = {
            name.strip().lower(): value.strip()
            for name, _, value in (
                line.partition(":") for line in head.split("\r\n")[1:]
            )
        }

    def _until(self, marker: bytes) -> bytes:
        while marker not in self.buffer:
            chunk = self.sock.recv(65536)

            if not chunk:
                raise EOFError("the event stream ended")

            self.buffer += chunk

        frame, _, self.buffer = self.buffer.partition(marker)
        return frame

    def frame(self) -> str:
        return self._until(b"\n\n").decode("utf-8")

    def message(self) -> dict:
        """Return the next data message, skipping heartbeats."""
        while True:
            frame = self.frame()

            if frame.startswith("data: "):
                assert "\n" not in frame
                return json.loads(frame[len("data: ") :])

    def close(self) -> None:
        self.sock.close()


def wait_for(condition, seconds: float = 10.0) -> None:
    deadline = time.monotonic() + seconds

    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("condition not met within the deadline")

        time.sleep(0.01)


# -- fixtures ----------------------------------------------------------------


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    (root / "configs").mkdir(parents=True)
    (root / "data").mkdir()
    (root / "data" / "galaxy.fits").write_bytes(b"SIMPLE fake pixels")
    (root / "configs" / "galaxy.yaml").write_text(VALID_YAML, encoding="utf-8")
    return root


@pytest.fixture
def start_server():
    started = []

    def start(project: Path, *, environment=None, **options):
        if environment is None:
            environment = {"BAYMORPH_TEST": "1"}

        server = make_server(project, environment=environment, **options)
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        thread.start()
        started.append((server, thread))
        return server

    yield start

    for server, thread in started:
        server.shutdown()
        server.close()
        thread.join(10)
        assert not thread.is_alive()


@pytest.fixture
def app(start_server, project):
    return start_server(project)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@pytest.fixture
def fake_engine(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Replace the package calls of the engine with small fakes."""
    calls: list[tuple] = []
    pixels = np.arange(6, dtype="<f4").reshape(2, 3)

    def validate_text(text):
        valid = "invalid" not in text
        return {
            "valid": valid,
            "message": "" if valid else PACKAGE_MESSAGE,
            "models": ["single_sersic", "double_sersic"] if valid else [],
            "kind": "structural",
        }

    def load_config_text(path):
        calls.append(("load_config_text", path))
        text = path.read_text(encoding="utf-8")
        return {
            "path": str(path),
            "text": text,
            "sha256": _sha256_text(text),
            "has_comments": "#" in text,
            "validation": validate_text(text),
        }

    def save_config_text(path, text, *, base_sha256):
        calls.append(("save_config_text", path))

        if path.exists() and _sha256_text(path.read_text("utf-8")) != base_sha256:
            raise FileChangedOnDisk("The file changed on disk since it was loaded.")

        path.write_text(text, encoding="utf-8")
        return load_config_text(path)

    def open_image(path, hdu, *, max_side=2048):
        calls.append(("open_image", path, hdu))

        if not path.is_file():
            raise FileNotFoundError(f"No FITS file at {path}.")

        return {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "hdu_index": 0,
            "hdu_name": "PRIMARY",
            "shape": {"rows": 2, "columns": 3},
            "display_percentiles": {"p0.5": 0.0, "p99.5": 5.0},
            "facts": {"telescope": None},
            "header": {"cards": []},
            "pixels": ArrayPayload(
                array=pixels, frame="whole_image", origin=(0, 0), block=1
            ),
        }

    def run_outcome(config, model, mode):
        calls.append(("run_outcome", config, model, mode))
        return {"model": model, "status": "complete", "marker_mode": mode}

    def results(config, model, mode):
        calls.append(("results", config, model, mode))
        return {"outcome": {"status": "complete"}, "table": [], "logz": None}

    def result_array(config, model, mode, which):
        array = np.ones((3, 4), dtype="|u1" if which == "fitting_mask" else "<f4")
        return ArrayPayload(array=array, frame="cutout", origin=(10, 20), block=1)

    def corner_svg(config, model, mode):
        return b"<svg xmlns='http://www.w3.org/2000/svg'></svg>"

    def corner_png(config, model, mode, *, size):
        calls.append(("corner_png", config, model, mode, size))

        if size not in ("small", "large"):
            raise ValueError(f"Unknown corner size {size!r}.")

        return PNG_SIGNATURE + size.encode("ascii")

    def config_summary(path):
        calls.append(("config_summary", path))

        if not path.is_file():
            raise FileNotFoundError(f"The configuration file does not exist: {path}.")

        return dict(SUMMARY)

    def set_effective_gain(path, *, source, value, base_sha256):
        calls.append(("set_effective_gain", path, source, value, base_sha256))
        text = path.read_text(encoding="utf-8")

        if _sha256_text(text) != base_sha256:
            raise FileChangedOnDisk("The file changed on disk since it was loaded.")

        if source not in engine.GAIN_SOURCES:
            raise ValueError(f"Unknown effective-gain source {source!r}.")

        if "invalid" in text:
            raise PackageError(PACKAGE_MESSAGE)

        return {"text": f"{text}# {source} {value}\n", "comments_dropped": False}

    def product_file(config, model, mode, name):
        return config.parent.parent / "products" / name

    monkeypatch.setattr(engine, "validate_text", validate_text)
    monkeypatch.setattr(engine, "load_config_text", load_config_text)
    monkeypatch.setattr(engine, "save_config_text", save_config_text)
    monkeypatch.setattr(engine, "open_image", open_image)
    monkeypatch.setattr(engine, "run_outcome", run_outcome)
    monkeypatch.setattr(engine, "results", results)
    monkeypatch.setattr(engine, "result_array", result_array)
    monkeypatch.setattr(engine, "corner_svg", corner_svg)
    monkeypatch.setattr(engine, "corner_png", corner_png)
    monkeypatch.setattr(engine, "config_summary", config_summary)
    monkeypatch.setattr(engine, "set_effective_gain", set_effective_gain)
    monkeypatch.setattr(engine, "product_file", product_file)
    monkeypatch.setattr(engine, "suggest_namespace", lambda config: "galaxy_v2")
    return SimpleNamespace(calls=calls, pixels=pixels)


class FakeRunner:
    """A job runner that starts nothing and publishes as the real one."""

    built: list[FakeRunner] = []

    def __init__(self, project, env, publish) -> None:
        self.project = Path(project)
        self.env = dict(env)
        self.publish = publish
        self.running = False
        self.record = None
        self.starts = 0
        self.cancels = 0
        self.shutdowns = 0
        self.built.append(self)

    def start(self, config, mode):
        if self.running:
            raise JobBusy("A job already runs for this project.")

        self.starts += 1
        run_id = f"20261202T14300{self.starts}Z-1a2b3c"
        log = self.project / ".baymorph-app" / "logs" / f"{run_id}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("Preparing the image\nfit started\n", encoding="utf-8")
        self.record = {
            "id": run_id,
            "mode": mode,
            "config": str(config),
            "command": [sys.executable, "-P", "-m", "baymorph.cli", "run"],
            "shown_command": f"baymorph run configs/{config.name} --mode {mode}",
            "log": str(log),
            "status": "running",
            "started": "2026-12-02T14:30:05+00:00",
            "pid": 999_999,
            "pgid": 999_999,
        }
        self.running = True
        self.publish({"type": "run", "run": dict(self.record)})
        return dict(self.record)

    def finish(self, exit_code: int = 0) -> None:
        self.running = False
        self.record = {
            **self.record,
            "status": "exited",
            "exit_code": exit_code,
            "ended": "2026-12-02T14:31:05+00:00",
            "cancelled": False,
        }
        self.publish({"type": "run", "run": dict(self.record)})

    def cancel(self) -> bool:
        self.cancels += 1
        return self.running

    def busy(self) -> bool:
        return self.running

    def current(self):
        return None if self.record is None else dict(self.record)

    def shutdown(self) -> None:
        self.shutdowns += 1
        self.running = False


@pytest.fixture
def fake_runner(monkeypatch: pytest.MonkeyPatch) -> type[FakeRunner]:
    runner_class = type("Runner", (FakeRunner,), {"built": []})
    monkeypatch.setattr(jobs, "JobRunner", runner_class)
    return runner_class


@pytest.fixture
def static_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "static"
    (root / "js").mkdir(parents=True)
    (root / "index.html").write_text("<!DOCTYPE html><title>t</title>", "utf-8")
    (root / "js" / "store.js").write_text("export const a = 1;\n", "utf-8")
    (tmp_path / "secret.txt").write_text("secret", "utf-8")
    (root / "link.css").symlink_to(tmp_path / "secret.txt")
    monkeypatch.setattr(server_module, "STATIC_ROOT", root)
    return root


# -- security ----------------------------------------------------------------


def test_the_api_needs_the_token_in_its_header(app) -> None:
    assert call(app, "GET", "/api/v1/state").status == 200

    refused = [
        call(app, "GET", "/api/v1/state", token=False),
        call(app, "GET", "/api/v1/state", token="wrong"),
        call(app, "GET", "/api/v1/state", token="tökén" * 7),
        call(app, "GET", f"/api/v1/state?token={app.token}", token=False),
        call(app, "POST", "/api/v1/config/validate", token=False),
    ]

    for answer in refused:
        assert answer.status == 401
        assert payload(answer)["error"] == "Missing or wrong access token."

    twice = raw(
        app,
        head_lines(app, "GET /api/v1/state HTTP/1.0", f"X-BayMorph-Token: {app.token}"),
    )
    assert twice.status == 401


@pytest.mark.parametrize(
    ("name", "value", "status"),
    [
        ("Origin", "http://evil.example", 403),
        ("Origin", "null", 403),
        ("Origin", "http://127.0.0.1:1", 403),
        ("Origin", "https://127.0.0.1:{port}", 403),
        ("Origin", "http://127.0.0.1:{port}", 200),
        ("Origin", "http://localhost:{port}", 200),
        ("Sec-Fetch-Site", "cross-site", 403),
        ("Sec-Fetch-Site", "same-site", 403),
        ("Sec-Fetch-Site", "same-origin", 200),
        ("Sec-Fetch-Site", "none", 200),
        ("Host", "evil.example:{port}", 403),
        ("Host", "127.0.0.1:1", 403),
        ("Host", "localhost:{port}", 200),
    ],
)
def test_foreign_origins_and_hosts_are_refused(app, name, value, status) -> None:
    headers = {name: value.format(port=app.port)}

    for path in ("/api/v1/state", "/"):
        answer = call(app, "GET", path, headers=headers)

        assert answer.status == status, path

        if status == 403:
            assert payload(answer)["error"].startswith("Refused")


def test_a_request_without_host_is_refused(app) -> None:
    for target in ("/", "/api/v1/state"):
        request = f"GET {target} HTTP/1.0\r\nX-BayMorph-Token: {app.token}\r\n\r\n"
        answer = raw(app, request.encode())

        assert answer.status == 403
        assert json.loads(answer.body)["schema"] == SCHEMA


def test_request_bodies_are_checked_before_they_are_read(app) -> None:
    validate = "POST /api/v1/config/validate HTTP/1.1"
    cases = [
        (head_lines(app, validate, "Transfer-Encoding: chunked"), 411),
        (head_lines(app, validate, "Content-Length: 9000000"), 413),
        (head_lines(app, validate), 400),
        (head_lines(app, validate, "Content-Length: -1"), 400),
        (head_lines(app, validate, "Content-Length: twelve"), 400),
        (head_lines(app, validate, "Content-Length: 1", "Content-Length: 1"), 400),
        # Unauthorised: refused before the body headers are even looked at.
        (head_lines(app, validate, "Transfer-Encoding: chunked", token=False), 401),
        (
            head_lines(
                app, validate, "Content-Length: 9000000", "Origin: http://evil.example"
            ),
            403,
        ),
    ]

    for request, status in cases:
        answer = raw(app, request)

        assert answer.status == status, request
        assert json.loads(answer.body)["schema"] == SCHEMA

        if status in (411, 413):
            assert answer.headers["connection"] == "close"


@pytest.mark.parametrize(
    "body", [b"{not json", b"[1, 2]", b'"text"', b'{"text": NaN}', b"\xff\xfe"]
)
def test_a_body_that_is_not_a_json_object_is_refused(app, body) -> None:
    connection = http.client.HTTPConnection("127.0.0.1", app.port, timeout=20)

    try:
        connection.request(
            "POST",
            "/api/v1/config/validate",
            body=body,
            headers={"X-BayMorph-Token": app.token},
        )
        response = connection.getresponse()
        answer = SimpleNamespace(
            status=response.status, headers=response.headers, body=response.read()
        )
    finally:
        connection.close()

    assert answer.status == 400
    assert "request body" in payload(answer)["error"]


def test_configurations_stay_in_the_configs_folder(
    app, project: Path, tmp_path: Path, fake_engine
) -> None:
    outside = tmp_path / "outside.yaml"
    outside.write_text(VALID_YAML, encoding="utf-8")
    (project / "configs" / "link.yaml").symlink_to(outside)
    (project / "configs" / "sub").mkdir()

    for path in (
        "../outside.yaml",
        str(outside),
        "configs/../../outside.yaml",
        "configs/sub/x.yaml",
        "configs/link.yaml",
        "data/galaxy.yaml",
        "galaxy.yaml",
    ):
        for route, body in (
            ("config/save", {"path": path, "text": VALID_YAML, "base_sha256": None}),
            ("config/load", {"path": path}),
            ("runs", {"config": path, "mode": "fast"}),
        ):
            answer = call(app, "POST", f"/api/v1/{route}", body=body)

            assert answer.status == 403, (route, path)

        answer = call(app, "GET", f"/api/v1/namespace/suggest?config={path}")
        assert answer.status == 403, path

    answer = call(
        app,
        "POST",
        "/api/v1/config/save",
        body={"path": "configs/galaxy.txt", "text": VALID_YAML, "base_sha256": None},
    )

    assert answer.status == 400
    assert outside.read_text(encoding="utf-8") == VALID_YAML
    assert not (project / "configs" / "sub" / "x.yaml").exists()
    assert not (project / "configs" / "galaxy.txt").exists()
    assert fake_engine.calls == []


def test_static_files_never_leave_their_folder(app, static_root: Path) -> None:
    assert call(app, "GET", "/js/store.js", token=False).status == 200

    for path in (
        "/../secret.txt",
        "/%2e%2e/secret.txt",
        "/js/%2e%2e/%2e%2e/secret.txt",
        "/%2fetc%2fpasswd",
        "/link.css",
        "/js",
        "/js/",
        "/js%5cstore.js",
        "/index.html%00.js",
        "/%ff.js",
        "/missing.js",
        "/static/index.html",
    ):
        answer = call(app, "GET", path, token=False)

        assert answer.status == 404, path
        assert b"secret" not in answer.body

    answer = call(app, "POST", "/index.html")
    assert answer.status == 405
    assert answer.headers["Allow"] == "GET"


def test_static_files_carry_their_media_type(app, static_root: Path) -> None:
    expected = {
        "page.html": "text/html; charset=utf-8",
        "app.js": "text/javascript; charset=utf-8",
        "app.css": "text/css; charset=utf-8",
        "maps.json": "application/json",
        "icon.svg": "image/svg+xml",
        "icon.png": "image/png",
        "font.ttf": "font/ttf",
        "font.woff2": "font/woff2",
        "manifest.webmanifest": "application/manifest+json",
    }

    for name in (*expected, "notes.txt", "README", "data.npy", "page.htm"):
        (static_root / name).write_bytes(b"content")

    for name, media_type in expected.items():
        answer = call(app, "GET", f"/{name}", token=False)

        assert answer.status == 200, name
        assert answer.headers["Content-Type"] == media_type
        assert answer.body == b"content"

    for name in ("notes.txt", "README", "data.npy", "page.htm"):
        assert call(app, "GET", f"/{name}", token=False).status == 404, name

    index = call(app, "GET", "/", token=False)
    assert index.status == 200
    assert index.body == b"<!DOCTYPE html><title>t</title>"


class _PageScan(HTMLParser):
    """Collect the title, the scripts and the inline styles of a page."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.scripts: list[dict] = []
        self.styles = 0
        self.refused: list[str] = []
        self._open: str | None = None

    def handle_starttag(self, tag: str, attrs: list) -> None:
        for name, _ in attrs:
            if name == "style" or name.startswith("on"):
                self.refused.append(f"<{tag} {name}=...>")

        if tag == "style":
            self.styles += 1
        elif tag == "script":
            self.scripts.append({"attributes": dict(attrs), "body": ""})

        self._open = tag if tag in ("script", "title") else None

    def handle_endtag(self, tag: str) -> None:
        self._open = None

    def handle_data(self, data: str) -> None:
        if self._open == "script":
            self.scripts[-1]["body"] += data
        elif self._open == "title":
            self.title += data


def test_the_packaged_page_is_served(app) -> None:
    """The page loads only module script files: no inline script or style."""
    answer = call(app, "GET", "/?token=anything", token=False)

    assert answer.status == 200
    assert answer.headers["Content-Type"] == "text/html; charset=utf-8"
    assert answer.headers["Cache-Control"] == "no-cache"

    scan = _PageScan()
    scan.feed(answer.body.decode("utf-8"))
    scan.close()

    assert scan.title == "BayMorph app preview"
    assert scan.styles == 0
    assert scan.refused == []

    for script in scan.scripts:
        assert script["attributes"].get("type") == "module", script
        assert script["attributes"].get("src"), script
        assert script["body"] == "", script


def test_the_page_scripts_never_write_markup_or_styles() -> None:
    """Untrusted text reaches the page only through text nodes (CSP too)."""
    root = Path(server_module.__file__).resolve().parent / "static" / "js"
    scripts = sorted(root.rglob("*.js"))
    forbidden = (
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "document.write",
        "eval(",
        "new Function",
        'setAttribute("style"',
        "setAttribute('style'",
    )

    assert root / "app.js" in scripts

    hits = [
        (script.relative_to(root).as_posix(), token)
        for script in scripts
        for token in forbidden
        if token in script.read_text(encoding="utf-8")
    ]

    assert hits == []


def test_every_response_carries_the_security_headers(app) -> None:
    answers = {
        "api": call(app, "GET", "/api/v1/state"),
        "api refused": call(app, "GET", "/api/v1/state", token=False),
        "api missing": call(app, "GET", "/api/v1/nothing"),
        "static": call(app, "GET", "/"),
        "static missing": call(app, "GET", "/nothing.js"),
        "bad request line": raw(app, b"GARBAGE\r\n\r\n"),
        "http 0.9 request": raw(app, b"GET /\r\n\r\n"),
        "unknown method": raw(app, head_lines(app, "BREW / HTTP/1.0")),
        # Exactly the bytes the server reads before it refuses the line.
        "request line too long": raw(app, b"GET /" + b"a" * 65_532),
    }

    assert answers["bad request line"].status == 400
    assert answers["http 0.9 request"].status == 400
    assert answers["unknown method"].status == 501
    assert answers["request line too long"].status == 414

    for label, answer in answers.items():
        headers = {name.lower(): value for name, value in answer.headers.items()}

        assert headers["content-security-policy"] == CONTENT_SECURITY_POLICY, label
        assert headers["x-content-type-options"] == "nosniff", label
        assert headers["referrer-policy"] == "no-referrer", label
        assert not [name for name in headers if name.startswith("access-control")]

        if label.startswith("api"):
            assert headers["cache-control"] == "no-store", label
        else:
            assert headers["cache-control"] == "no-cache", label

        if answer.status >= 400:
            assert json.loads(answer.body)["schema"] == SCHEMA, label


def test_the_token_stays_out_of_the_log_and_the_files(
    app, project: Path, fake_engine, fake_runner, capsys: pytest.CaptureFixture[str]
) -> None:
    call(app, "GET", f"/?token={app.token}", token=False)
    call(app, "GET", f"/api/v1/state?token={app.token}")
    call(app, "GET", f"/api/v1/no-route/{app.token}")
    raw(app, f"GET /{app.token} HTTP/1.0 extra\r\n\r\n".encode())
    call(app, "POST", "/api/v1/open", body={"path": "data/galaxy.fits"})
    run = {"config": "configs/galaxy.yaml", "mode": "fast"}
    call(app, "POST", "/api/v1/runs", body=run)

    log = capsys.readouterr().err

    assert app.token not in log
    assert "token=<redacted>" in log
    assert "<redacted>" in log

    for path in project.rglob("*"):
        if path.is_file():
            assert app.token.encode() not in path.read_bytes(), path

    assert app.token not in json.dumps(payload(call(app, "GET", "/api/v1/state")))


# -- routes ------------------------------------------------------------------


def test_state_and_gain_sources_answer_json_with_the_schema(app) -> None:
    session = payload(call(app, "GET", "/api/v1/state"))["session"]

    assert session["schema"] == "baymorph.app.session/1"
    assert session["revision"] == 0

    sources = payload(call(app, "GET", "/api/v1/gain-sources"))["gain_sources"]
    assert sources == list(engine.GAIN_SOURCES)

    for path in ("/api/v1/nothing", "/api/v1/state/extra", "/api/v2/state", "/api"):
        assert call(app, "GET", path).status == 404, path

    assert call(app, "POST", "/api/v1/state", body={}).status == 404
    assert call(app, "GET", "/api/v1/open").status == 404


def test_files_lists_one_folder_of_the_project(
    app, project: Path, tmp_path: Path
) -> None:
    (project / "data" / "b.FITS").write_bytes(b"")
    (project / "data" / "c.fits.gz").write_bytes(b"")
    (project / "data" / "notes.txt").write_bytes(b"")
    (project / "data" / "nested").mkdir()
    (project / "data" / "nested" / "deep.fits").write_bytes(b"")
    (project / ".hidden").mkdir()
    (project / ".baymorph-app").mkdir()
    (project / "configs" / "other.yml").write_text(VALID_YAML, "utf-8")
    (tmp_path / "elsewhere").mkdir()
    (project / "out_link").symlink_to(tmp_path / "elsewhere")
    (project / "data" / "loop.fits").symlink_to(project / "data" / "loop.fits")

    root = payload(call(app, "GET", "/api/v1/files"))

    assert root["dir"] == "."
    assert root["entries"] == [
        {"name": "configs", "path": "configs", "kind": "dir"},
        {"name": "data", "path": "data", "kind": "dir"},
    ]

    data = payload(call(app, "GET", "/api/v1/files?dir=data"))["entries"]

    assert data == [
        {"name": "b.FITS", "path": "data/b.FITS", "kind": "fits"},
        {"name": "c.fits.gz", "path": "data/c.fits.gz", "kind": "fits"},
        {"name": "galaxy.fits", "path": "data/galaxy.fits", "kind": "fits"},
        {"name": "nested", "path": "data/nested", "kind": "dir"},
    ]

    configs = payload(call(app, "GET", "/api/v1/files?dir=configs"))["entries"]
    assert [entry["kind"] for entry in configs] == ["yaml", "yaml"]

    for folder, status in (
        ("..", 403),
        (str(tmp_path), 403),
        ("out_link", 403),
        (".baymorph-app", 403),
        (".hidden", 403),
        ("missing", 404),
        ("data/galaxy.fits", 400),
    ):
        assert call(app, "GET", f"/api/v1/files?dir={folder}").status == status

    assert call(app, "GET", "/api/v1/files?dir=data&dir=configs").status == 400


def test_open_keeps_the_pixels_and_serves_them_with_their_headers(
    app, project: Path, fake_engine
) -> None:
    missing = call(app, "GET", "/api/v1/image/meta")
    assert missing.status == 404
    assert payload(missing)["error"] == "No image is open: open it again."
    assert call(app, "GET", "/api/v1/image/data").status == 404

    opened = payload(
        call(app, "POST", "/api/v1/open", body={"path": "data/galaxy.fits", "hdu": 0})
    )
    image = opened["image"]
    sha256 = hashlib.sha256((project / "data" / "galaxy.fits").read_bytes()).hexdigest()

    assert image["path"] == "data/galaxy.fits"
    assert image["sha256"] == sha256
    assert "pixels" not in image
    assert opened["revision"] == 2
    assert fake_engine.calls[-1] == ("open_image", project / "data" / "galaxy.fits", 0)

    meta = call(app, "GET", "/api/v1/image/meta")
    described = payload(meta)

    assert described["image"] == image
    assert described["pixels"] == {
        "frame": "whole_image",
        "origin": {"x": 0, "y": 0},
        "shape": {"rows": 2, "columns": 3},
        "block": 1,
        "dtype": "<f4",
    }

    data = call(app, "GET", "/api/v1/image/data")

    assert data.headers["Content-Type"] == "application/octet-stream"
    assert data.body == fake_engine.pixels.tobytes()

    for answer in (meta, data):
        assert answer.headers["X-BayMorph-Image-Sha256"] == sha256
        assert answer.headers["X-BayMorph-Frame"] == "whole_image"
        assert answer.headers["X-BayMorph-Origin"] == "0,0"
        assert answer.headers["X-BayMorph-Shape"] == "2,3"
        assert answer.headers["X-BayMorph-Block"] == "1"
        assert answer.headers["X-BayMorph-Dtype"] == "<f4"

    session = payload(call(app, "GET", "/api/v1/state"))["session"]
    assert session["image"] == image
    assert session["events"][-1]["kind"] == "image_opened"


def test_open_checks_its_arguments(
    app, project: Path, tmp_path: Path, fake_engine
) -> None:
    for hdu in (True, 1.5, [0], {"index": 0}):
        body = {"path": "data/galaxy.fits", "hdu": hdu}
        assert call(app, "POST", "/api/v1/open", body=body).status == 400, hdu

    for body in ({}, {"path": ""}, {"path": 3}):
        assert call(app, "POST", "/api/v1/open", body=body).status == 400, body

    assert fake_engine.calls == []

    missing = call(app, "POST", "/api/v1/open", body={"path": "data/none.fits"})
    assert missing.status == 404

    outside = tmp_path / "outside.fits"
    outside.write_bytes(b"pixels outside the project")
    opened = payload(call(app, "POST", "/api/v1/open", body={"path": str(outside)}))

    assert opened["image"]["path"] == str(outside.resolve())


@pytest.mark.parametrize(
    "display",
    [
        {"median": 5.0, "scale": 20.0, "black": -35.0, "white": 900.0},
        dict.fromkeys(("median", "scale", "black", "white")),
        "absent",
    ],
    ids=["numbers", "undefined", "absent"],
)
def test_open_and_meta_carry_the_display_statistics_unchanged(
    app, project: Path, fake_engine, monkeypatch: pytest.MonkeyPatch, display
) -> None:
    fake_open_image = engine.open_image

    def open_image(path, hdu, *, max_side=2048):
        record = fake_open_image(path, hdu, max_side=max_side)

        if display != "absent":
            record["display"] = dict(display)

        return record

    monkeypatch.setattr(engine, "open_image", open_image)

    opened = payload(
        call(app, "POST", "/api/v1/open", body={"path": "data/galaxy.fits", "hdu": 0})
    )["image"]
    meta = payload(call(app, "GET", "/api/v1/image/meta"))["image"]
    session = payload(call(app, "GET", "/api/v1/state"))["session"]

    if display == "absent":
        # A record without the field, as the engine wrote it before, is served.
        assert "display" not in opened
    else:
        assert opened["display"] == display

    assert opened["display_percentiles"] == {"p0.5": 0.0, "p99.5": 5.0}
    assert meta == opened
    assert session["image"] == opened
    assert call(app, "GET", "/api/v1/image/data").status == 200


def test_config_load_validate_and_save(app, project: Path, fake_engine) -> None:
    loaded = payload(
        call(app, "POST", "/api/v1/config/load", body={"path": "configs/galaxy.yaml"})
    )["config"]

    assert loaded["path"] == "configs/galaxy.yaml"
    assert loaded["text"] == VALID_YAML

    validation = payload(
        call(app, "POST", "/api/v1/config/validate", body={"text": INVALID_YAML})
    )["validation"]

    assert validation["valid"] is False
    assert validation["message"] == PACKAGE_MESSAGE

    on_disk = "object:\n  name: edited in a text editor\n"
    (project / "configs" / "galaxy.yaml").write_text(on_disk, encoding="utf-8")
    stale = call(
        app,
        "POST",
        "/api/v1/config/save",
        body={
            "path": "configs/galaxy.yaml",
            "text": "object:\n  name: from the page\n",
            "base_sha256": loaded["sha256"],
        },
    )

    assert stale.status == 409
    assert payload(stale)["error"] == "The file changed on disk since it was loaded."
    assert (project / "configs" / "galaxy.yaml").read_text("utf-8") == on_disk

    saved = payload(
        call(
            app,
            "POST",
            "/api/v1/config/save",
            body={
                "path": "configs/galaxy.yaml",
                "text": "object:\n  name: from the page\n",
                "base_sha256": _sha256_text(on_disk),
            },
        )
    )

    assert saved["config"]["text"] == "object:\n  name: from the page\n"
    assert [event["kind"] for event in payload(call(app, "GET", "/api/v1/state"))[
        "session"
    ]["events"]] == ["config_loaded", "config_saved"]

    for body in (
        {"path": "configs/galaxy.yaml", "text": VALID_YAML},
        {"path": "configs/galaxy.yaml", "text": 3, "base_sha256": None},
        {"path": "configs/galaxy.yaml", "text": VALID_YAML, "base_sha256": 7},
    ):
        assert call(app, "POST", "/api/v1/config/save", body=body).status == 400


def test_the_first_save_creates_the_configs_folder(
    start_server, tmp_path: Path, fake_engine
) -> None:
    bare = tmp_path / "bare"
    bare.mkdir()
    app = start_server(bare)

    answer = call(
        app,
        "POST",
        "/api/v1/config/save",
        body={"path": "configs/new.yaml", "text": VALID_YAML, "base_sha256": None},
    )

    assert answer.status == 200
    assert (bare / "configs" / "new.yaml").read_text("utf-8") == VALID_YAML


def test_a_stale_revision_changes_nothing(
    app, project: Path, fake_engine, fake_runner
) -> None:
    call(app, "POST", "/api/v1/config/load", body={"path": "configs/galaxy.yaml"})
    revision = payload(call(app, "GET", "/api/v1/state"))["session"]["revision"]
    fake_engine.calls.clear()

    stale = revision - 1
    requests = [
        ("open", {"path": "data/galaxy.fits", "revision": stale}),
        ("config/load", {"path": "configs/galaxy.yaml", "revision": stale}),
        (
            "config/save",
            {
                "path": "configs/new.yaml",
                "text": VALID_YAML,
                "base_sha256": None,
                "revision": stale,
            },
        ),
        ("runs", {"config": "configs/galaxy.yaml", "mode": "fast", "revision": stale}),
    ]

    for route, body in requests:
        answer = call(app, "POST", f"/api/v1/{route}", body=body)

        assert answer.status == 409, route
        assert "reload" in payload(answer)["error"]

    assert fake_engine.calls == []
    assert fake_runner.built == []
    assert not (project / "configs" / "new.yaml").exists()

    bad = {"path": "configs/galaxy.yaml", "revision": True}
    assert call(app, "POST", "/api/v1/config/load", body=bad).status == 400

    current = {"path": "configs/galaxy.yaml", "revision": revision}
    assert call(app, "POST", "/api/v1/config/load", body=current).status == 200


def test_runs_start_with_the_models_of_the_configuration(
    app, project: Path, fake_engine, fake_runner
) -> None:
    started = payload(
        call(
            app,
            "POST",
            "/api/v1/runs",
            body={"config": "configs/galaxy.yaml", "mode": "fast"},
        )
    )
    run = started["run"]
    [runner] = fake_runner.built

    assert run["status"] == "running"
    assert run["models"] == ["single_sersic", "double_sersic"]
    assert runner.env == {"BAYMORPH_TEST": "1"}
    assert runner.project == project.resolve()

    busy = call(
        app,
        "POST",
        "/api/v1/runs",
        body={"config": "configs/galaxy.yaml", "mode": "evidence"},
    )

    assert busy.status == 409
    assert payload(busy)["error"] == "A job already runs for this project."
    assert runner.starts == 1

    session = payload(call(app, "GET", "/api/v1/state"))["session"]
    assert [stored["id"] for stored in session["runs"]] == [run["id"]]
    assert session["events"][-1]["kind"] == "run_started"
    assert session["events"][-1]["config"] == "configs/galaxy.yaml"


def test_a_run_is_refused_before_its_start(
    app, project: Path, fake_engine, fake_runner
) -> None:
    (project / "configs" / "invalid.yaml").write_text(INVALID_YAML, "utf-8")

    invalid = call(
        app,
        "POST",
        "/api/v1/runs",
        body={"config": "configs/invalid.yaml", "mode": "fast"},
    )

    assert invalid.status == 422
    assert payload(invalid)["error"] == PACKAGE_MESSAGE

    for body in (
        {"config": "configs/galaxy.yaml", "mode": "slow"},
        {"config": "configs/galaxy.yaml"},
        {"mode": "fast"},
    ):
        assert call(app, "POST", "/api/v1/runs", body=body).status == 400, body

    assert all(runner.starts == 0 for runner in fake_runner.built)


def test_the_outcomes_of_a_finished_run_are_recorded(
    app, project: Path, fake_engine, fake_runner, monkeypatch, capsys
) -> None:
    body = {"config": "configs/galaxy.yaml", "mode": "evidence"}
    run_id = payload(call(app, "POST", "/api/v1/runs", body=body))["run"]["id"]
    [runner] = fake_runner.built

    runner.finish(exit_code=0)

    [run] = payload(call(app, "GET", "/api/v1/state"))["session"]["runs"]

    assert run["id"] == run_id
    assert run["status"] == "exited"
    assert run["models"] == ["single_sersic", "double_sersic"]
    assert run["outcomes"] == [
        {"model": "single_sersic", "status": "complete", "marker_mode": "evidence"},
        {"model": "double_sersic", "status": "complete", "marker_mode": "evidence"},
    ]

    def broken(config, model, mode):
        raise KeyError("status")

    monkeypatch.setattr(engine, "run_outcome", broken)
    payload(call(app, "POST", "/api/v1/runs", body=body))
    runner.finish(exit_code=1)

    second = payload(call(app, "GET", "/api/v1/state"))["session"]["runs"][1]

    assert second["outcomes_error"] == "KeyError: 'status'"
    assert "outcomes" not in second
    assert "Traceback" in capsys.readouterr().err


def test_only_the_current_job_is_cancelled(
    app, fake_engine, fake_runner
) -> None:
    unknown = call(app, "POST", "/api/v1/runs/20261202T143001Z-1a2b3c/cancel")
    assert unknown.status == 404

    body = {"config": "configs/galaxy.yaml", "mode": "fast"}
    run_id = payload(call(app, "POST", "/api/v1/runs", body=body))["run"]["id"]

    other = call(app, "POST", "/api/v1/runs/20261202T999999Z-000000/cancel")
    assert other.status == 404

    answer = payload(call(app, "POST", f"/api/v1/runs/{run_id}/cancel", body={}))
    assert answer["cancelled"] is True
    assert fake_runner.built[0].cancels == 1


def test_products_wait_for_the_running_fit(
    app, project: Path, fake_engine, fake_runner
) -> None:
    body = {"config": "configs/galaxy.yaml", "mode": "fast"}
    payload(call(app, "POST", "/api/v1/runs", body=body))
    query = "config=configs/galaxy.yaml&model=single_sersic&mode=fast"
    routes = (
        f"/api/v1/results?{query}",
        f"/api/v1/results/array?{query}&which=fitting_mask",
        f"/api/v1/figures/corner.svg?{query}",
        f"/api/v1/products/fit_summary.json?{query}",
    )

    for route in routes:
        answer = call(app, "GET", route)

        assert answer.status == 409, route
        assert "running" in payload(answer)["error"]

    fake_runner.built[0].finish()
    (project / "products").mkdir()
    (project / "products" / "fit_summary.json").write_text("{}", "utf-8")
    (project / "products" / "corner.weird").write_text("x", "utf-8")

    results = payload(call(app, "GET", routes[0]))["results"]
    assert results["outcome"] == {"status": "complete"}

    mask = call(app, "GET", routes[1])
    assert mask.body == np.ones((3, 4), dtype="|u1").tobytes()
    assert mask.headers["X-BayMorph-Dtype"] == "|u1"
    assert mask.headers["X-BayMorph-Frame"] == "cutout"
    assert mask.headers["X-BayMorph-Origin"] == "10,20"
    assert mask.headers["X-BayMorph-Shape"] == "3,4"
    assert "X-BayMorph-Image-Sha256" not in mask.headers

    corner = call(app, "GET", routes[2])
    assert corner.headers["Content-Type"] == "image/svg+xml"
    assert corner.body.startswith(b"<svg")

    product = call(app, "GET", routes[3])
    assert product.headers["Content-Type"] == "application/json"
    assert (
        product.headers["Content-Disposition"]
        == 'attachment; filename="fit_summary.json"'
    )
    assert product.body == b"{}"

    unknown_type = call(app, "GET", f"/api/v1/products/corner.weird?{query}")
    assert unknown_type.status == 404

    for bad in ("model=single_sersic&mode=fast", f"{query}&mode=fast"):
        assert call(app, "GET", f"/api/v1/results?{bad}").status == 400

    events = payload(call(app, "GET", "/api/v1/state"))["session"]["events"]
    assert events[-1] == {
        "time": events[-1]["time"],
        "kind": "results_viewed",
        "model": "single_sersic",
        "mode": "fast",
        "config": "configs/galaxy.yaml",
    }


def test_the_log_of_a_run_is_replayed(
    app, project: Path, tmp_path: Path, fake_engine, fake_runner
) -> None:
    body = {"config": "configs/galaxy.yaml", "mode": "fast"}
    run = payload(call(app, "POST", "/api/v1/runs", body=body))["run"]

    log = call(app, "GET", f"/api/v1/runs/{run['id']}/log")

    assert log.status == 200
    assert log.headers["Content-Type"] == "text/plain; charset=utf-8"
    assert log.headers["Cache-Control"] == "no-store"
    assert log.body == b"Preparing the image\nfit started\n"

    assert call(app, "GET", "/api/v1/runs/20261202T000000Z-ffffff/log").status == 404

    (tmp_path / "private.txt").write_text("not a log", "utf-8")
    app.store.upsert_run({"id": "tampered", "log": str(tmp_path / "private.txt")})
    app.store.upsert_run({"id": "relative", "log": "../private.txt"})

    for run_id in ("tampered", "relative"):
        answer = call(app, "GET", f"/api/v1/runs/{run_id}/log")

        assert answer.status == 403
        assert b"not a log" not in answer.body

    Path(run["log"]).unlink()
    assert call(app, "GET", f"/api/v1/runs/{run['id']}/log").status == 404


@pytest.mark.parametrize(
    ("error", "status", "message"),
    [
        (ProductsUnavailable("Outcome missing: no marker."), 404, None),
        (FileChangedOnDisk("The file changed on disk."), 409, None),
        (PackageError("ValueError: the package refused it."), 422, None),
        (PermissionError("Not allowed."), 403, None),
        (FileNotFoundError("No such file."), 404, None),
        (ValueError("Bad argument."), 400, None),
        (JobBusy("A job already runs."), 409, None),
        (StaleRevision("Stale."), 409, None),
        (KeyError("surprise"), 500, "KeyError: 'surprise'"),
        (RuntimeError("Unexpected."), 500, "RuntimeError: Unexpected."),
    ],
)
def test_errors_map_to_their_statuses(
    app, monkeypatch, capsys, error, status, message
) -> None:
    def fail(config):
        raise error

    monkeypatch.setattr(engine, "suggest_namespace", fail)

    answer = call(app, "GET", "/api/v1/namespace/suggest?config=configs/galaxy.yaml")
    log = capsys.readouterr().err

    assert answer.status == status
    assert payload(answer)["error"] == (message or str(error))
    assert ("Traceback (most recent call last):\n" in log) is (status == 500)


def test_namespace_suggestion(app, fake_engine) -> None:
    answer = call(app, "GET", "/api/v1/namespace/suggest?config=configs/galaxy.yaml")

    assert payload(answer)["namespace"] == "galaxy_v2"



def test_config_summary_answers_the_summary(app, project: Path, fake_engine) -> None:
    answer = call(app, "GET", "/api/v1/config/summary?config=configs/galaxy.yaml")

    assert answer.status == 200
    assert answer.headers["Cache-Control"] == "no-store"
    assert payload(answer)["summary"] == SUMMARY
    assert fake_engine.calls == [
        ("config_summary", project / "configs" / "galaxy.yaml")
    ]

    missing = call(app, "GET", "/api/v1/config/summary?config=configs/absent.yaml")
    assert missing.status == 404

    for query, status in (
        ("config=../outside.yaml", 403),
        ("config=data/galaxy.yaml", 403),
        ("config=configs/galaxy.txt", 400),
        ("config=", 400),
        ("", 400),
    ):
        answer = call(app, "GET", f"/api/v1/config/summary?{query}")
        assert answer.status == status, query

    assert len(fake_engine.calls) == 2


def test_config_gain_answers_a_draft_and_changes_nothing(
    app, project: Path, fake_engine
) -> None:
    config = project / "configs" / "galaxy.yaml"
    base = _sha256_text(config.read_text("utf-8"))
    before = payload(call(app, "GET", "/api/v1/state"))["session"]
    body = {
        "path": "configs/galaxy.yaml",
        "source": "declared",
        "value": 2.5,
        "base_sha256": base,
        "revision": before["revision"] + 7,
    }

    answer = payload(call(app, "POST", "/api/v1/config/gain", body=body))

    assert answer["draft"] == {
        "text": VALID_YAML + "# declared 2.5\n",
        "comments_dropped": False,
    }
    assert "revision" not in answer
    assert fake_engine.calls == [
        ("set_effective_gain", config, "declared", 2.5, base)
    ]
    assert config.read_text("utf-8") == VALID_YAML
    assert payload(call(app, "GET", "/api/v1/state"))["session"] == before

    absent = {"path": "configs/galaxy.yaml", "source": "absent", "base_sha256": base}
    assert call(app, "POST", "/api/v1/config/gain", body=absent).status == 200
    assert fake_engine.calls[-1][3] is None


def test_config_gain_refusals_have_their_statuses(
    app, project: Path, fake_engine
) -> None:
    (project / "configs" / "invalid.yaml").write_text(INVALID_YAML, "utf-8")
    base = _sha256_text(VALID_YAML)
    good = {"path": "configs/galaxy.yaml", "source": "declared", "value": 2.5}
    cases = [
        ({**good, "base_sha256": "0" * 64}, 409),
        ({**good, "source": "guess", "base_sha256": base}, 400),
        (
            {
                **good,
                "path": "configs/invalid.yaml",
                "base_sha256": _sha256_text(INVALID_YAML),
            },
            422,
        ),
        ({**good, "path": "configs/absent.yaml", "base_sha256": base}, 404),
        ({**good, "path": "../outside.yaml", "base_sha256": base}, 403),
        ({**good, "path": "data/galaxy.yaml", "base_sha256": base}, 403),
        ({**good, "base_sha256": None}, 400),
        ({**good, "base_sha256": ""}, 400),
        (good, 400),
        ({"path": "configs/galaxy.yaml", "value": 2.5, "base_sha256": base}, 400),
        ({**good, "source": 3, "base_sha256": base}, 400),
    ]

    for body, status in cases:
        answer = call(app, "POST", "/api/v1/config/gain", body=body)

        assert answer.status == status, body

    stale = call(
        app, "POST", "/api/v1/config/gain", body={**good, "base_sha256": "0" * 64}
    )
    assert payload(stale)["error"] == "The file changed on disk since it was loaded."
    invalid = call(app, "POST", "/api/v1/config/gain", body=cases[2][0])
    assert payload(invalid)["error"] == PACKAGE_MESSAGE
    assert (project / "configs" / "galaxy.yaml").read_text("utf-8") == VALID_YAML


def test_corner_png_waits_for_the_running_fit(
    app, project: Path, fake_engine, fake_runner
) -> None:
    query = "config=configs/galaxy.yaml&model=single_sersic&mode=fast"
    payload(
        call(
            app,
            "POST",
            "/api/v1/runs",
            body={"config": "configs/galaxy.yaml", "mode": "fast"},
        )
    )

    for size in ("small", "medium"):
        answer = call(app, "GET", f"/api/v1/figures/corner.png?{query}&size={size}")

        assert answer.status == 409, size
        assert "running" in payload(answer)["error"]

    assert not [entry for entry in fake_engine.calls if entry[0] == "corner_png"]
    fake_runner.built[0].finish()

    for size in ("small", "large"):
        answer = call(app, "GET", f"/api/v1/figures/corner.png?{query}&size={size}")

        assert answer.status == 200
        assert answer.headers["Content-Type"] == "image/png"
        assert answer.headers["Cache-Control"] == "no-store"
        assert answer.body == PNG_SIGNATURE + size.encode("ascii")

    assert fake_engine.calls[-1] == (
        "corner_png",
        project / "configs" / "galaxy.yaml",
        "single_sersic",
        "fast",
        "large",
    )

    for bad in (f"{query}&size=medium", query, f"{query}&size="):
        answer = call(app, "GET", f"/api/v1/figures/corner.png?{bad}")

        assert answer.status == 400, bad

    outside = "config=../outside.yaml&model=single_sersic&mode=fast&size=small"
    assert call(app, "GET", f"/api/v1/figures/corner.png?{outside}").status == 403


NEW_ROUTES = [
    pytest.param(
        "GET",
        "/api/v1/config/summary?config=configs/galaxy.yaml",
        None,
        "config_summary",
        id="summary",
    ),
    pytest.param(
        "POST",
        "/api/v1/config/gain",
        {
            "path": "configs/galaxy.yaml",
            "source": "declared",
            "value": 2.5,
            "base_sha256": "0" * 64,
        },
        "set_effective_gain",
        id="gain",
    ),
    pytest.param(
        "GET",
        "/api/v1/figures/corner.png?config=configs/galaxy.yaml&model=single_sersic"
        "&mode=fast&size=small",
        None,
        "corner_png",
        id="corner",
    ),
]


@pytest.mark.parametrize(("method", "path", "body", "name"), NEW_ROUTES)
@pytest.mark.parametrize(
    ("error", "status"),
    [
        (FileChangedOnDisk("The file changed on disk."), 409),
        (ValueError("Bad argument."), 400),
        (PackageError("ValueError: the package refused it."), 422),
        (FileNotFoundError("No such file."), 404),
        (ProductsUnavailable("Outcome missing: no marker."), 404),
    ],
)
def test_the_new_routes_map_errors_to_their_statuses(
    app, monkeypatch, method, path, body, name, error, status
) -> None:
    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(engine, name, fail)

    answer = call(app, method, path, body=body)

    assert answer.status == status
    assert payload(answer)["error"] == str(error)


# -- events ------------------------------------------------------------------


def test_events_start_with_the_session_and_carry_changes(app, fake_engine) -> None:
    stream = EventStream(app)

    try:
        assert stream.status == 200
        assert stream.headers["content-type"] == "text/event-stream"
        assert stream.headers["cache-control"] == "no-store"
        assert stream.headers["content-security-policy"] == CONTENT_SECURITY_POLICY

        first = stream.message()
        assert first["type"] == "session"
        assert first["session"]["revision"] == 0

        app.publish({"type": "log", "run": "r1", "line": "fit started ✓"})
        assert stream.message() == {
            "type": "log",
            "run": "r1",
            "line": "fit started ✓",
        }

        call(app, "POST", "/api/v1/open", body={"path": "data/galaxy.fits"})

        changed = stream.message()
        assert changed["type"] == "session"
        assert changed["session"]["revision"] == 1
        assert changed["session"]["image"]["path"] == "data/galaxy.fits"
        assert stream.message()["session"]["revision"] == 2
    finally:
        stream.close()


def test_events_send_heartbeats(app, monkeypatch) -> None:
    monkeypatch.setattr(server_module, "HEARTBEAT_SECONDS", 0.05)
    stream = EventStream(app)

    try:
        assert stream.frame().startswith("data: ")
        assert stream.frame() == ": heartbeat"
    finally:
        stream.close()


def test_a_closed_client_leaves_no_thread_and_no_queue(app, monkeypatch) -> None:
    monkeypatch.setattr(server_module, "HEARTBEAT_SECONDS", 0.05)
    before = set(threading.enumerate())
    stream = EventStream(app)
    stream.message()

    assert app.subscriber_count() == 1
    assert len(set(threading.enumerate()) - before) == 1

    stream.close()

    wait_for(lambda: app.subscriber_count() == 0)
    wait_for(lambda: set(threading.enumerate()) <= before)


def test_close_ends_the_event_streams_promptly(start_server, project) -> None:
    app = start_server(project)
    before = set(threading.enumerate())
    streams = [EventStream(app) for _ in range(3)]

    for stream in streams:
        stream.message()

    assert len(set(threading.enumerate()) - before) == 3

    started = time.monotonic()
    app.shutdown()
    app.close()

    assert time.monotonic() - started < 5.0
    assert app.subscriber_count() == 0
    assert set(threading.enumerate()) <= before

    for stream in streams:
        with pytest.raises((EOFError, ConnectionError)):
            stream.message()

        stream.close()


def test_an_overflowing_subscriber_is_dropped(app, monkeypatch) -> None:
    monkeypatch.setattr(server_module, "SUBSCRIBER_QUEUE_SIZE", 3)
    slow = app.subscribe()

    for number in range(4):
        app.publish({"type": "log", "run": "r1", "line": f"line {number}"})

    assert slow.dropped
    assert app.subscriber_count() == 0


# -- construction and serving -------------------------------------------------


def test_stop_job_shuts_a_running_fit_down(app, fake_engine, fake_runner) -> None:
    assert app.stop_job() is False

    body = {"config": "configs/galaxy.yaml", "mode": "fast"}
    payload(call(app, "POST", "/api/v1/runs", body=body))
    [runner] = fake_runner.built

    assert app.stop_job() is True
    assert runner.shutdowns == 1
    assert app.stop_job() is False


def test_make_server_binds_localhost_and_spawns_nothing(
    project: Path, fake_runner, monkeypatch
) -> None:
    monkeypatch.setenv("BAYMORPH_PROBE", "captured")
    server = make_server(project)

    try:
        assert server.server_address[0] == "127.0.0.1"
        assert server.url == f"http://127.0.0.1:{server.port}/?token={server.token}"
        assert len(server.token) >= 43
        assert server.environment["BAYMORPH_PROBE"] == "captured"
        assert fake_runner.built == []
        assert not (project / ".baymorph-app").exists()
    finally:
        server.close()

    with pytest.raises(ValueError, match="existing folder"):
        make_server(project / "missing")

    for port in (-1, 65536, True, 1.5):
        with pytest.raises(ValueError, match="port"):
            make_server(project, port=port)


def test_serve_runs_until_sigterm(project: Path) -> None:
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path(baymorph.__file__).resolve().parents[1])
    script = (
        "import sys\n"
        "from pathlib import Path\n"
        "from baymorph.app.server import serve\n"
        "raise SystemExit(serve(Path(sys.argv[1]), port=0, open_browser=False))\n"
    )
    idle = None
    child = subprocess.Popen(
        [sys.executable, "-c", script, str(project)],
        cwd=project,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    try:
        url = None
        deadline = time.monotonic() + 60

        while url is None and time.monotonic() < deadline:
            line = child.stdout.readline()

            if not line:
                break

            if line.startswith("Open http://127.0.0.1:"):
                url = line.split()[1]

        assert url is not None, child.stderr.read() if child.poll() is not None else ""
        port = int(url.split(":")[2].split("/")[0])
        # A connection that never sends a request, accepted before the next.
        idle = socket.create_connection(("127.0.0.1", port), timeout=20)
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
        connection.request("GET", "/")
        response = connection.getresponse()

        assert response.status == 200
        assert b"BayMorph app preview" in response.read()
        connection.close()

        stopped = time.monotonic()
        child.send_signal(signal.SIGTERM)

        assert child.wait(timeout=20) == 0
        assert time.monotonic() - stopped < 10
    finally:
        if idle is not None:
            idle.close()

        if child.poll() is None:
            child.kill()

        child.wait(timeout=20)
        child.stdout.close()
        child.stderr.close()


def test_serve_handles_sigint_even_when_started_with_it_ignored(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probe = (
        "import signal\n"
        "print(signal.getsignal(signal.SIGINT) is signal.default_int_handler)\n"
    )
    seen = []

    class FakeServer:
        url = "http://127.0.0.1:1/?token=t"

        def __init__(self, folder: Path) -> None:
            self.project = folder

        def serve_forever(self) -> None:
            seen.append(signal.getsignal(signal.SIGINT))
            # A fit child: its own session, as the job runner starts it.
            child = subprocess.run(
                [sys.executable, "-c", probe],
                start_new_session=True,
                capture_output=True,
                text=True,
                timeout=60,
                check=True,
            )
            seen.append(child.stdout.strip())

        def stop_job(self) -> bool:
            return False

        def close(self) -> None:
            pass

    monkeypatch.setattr(
        server_module, "make_server", lambda folder, **_: FakeServer(folder)
    )
    monkeypatch.delenv("BAYMORPH_USETEX", raising=False)
    # As a server started in the background of a script inherits it.
    original = signal.signal(signal.SIGINT, signal.SIG_IGN)

    try:
        assert server_module.serve(project, open_browser=False) == 0
        assert signal.getsignal(signal.SIGINT) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGINT, original)

    assert seen == [signal.default_int_handler, "True"]


# -- with the real engine ----------------------------------------------------


def test_open_with_the_engine_serves_little_endian_pixels(
    app, project: Path
) -> None:
    pixels = np.arange(20 * 30, dtype=">f4").reshape(20, 30)
    path = project / "data" / "real.fits"
    fits.PrimaryHDU(data=pixels).writeto(path)

    opened = payload(call(app, "POST", "/api/v1/open", body={"path": "data/real.fits"}))
    meta = call(app, "GET", "/api/v1/image/meta")
    data = call(app, "GET", "/api/v1/image/data")
    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()

    assert opened["image"]["sha256"] == sha256
    assert payload(meta)["image"]["shape"] == {"rows": 20, "columns": 30}
    assert meta.headers["X-BayMorph-Image-Sha256"] == sha256
    assert data.headers["X-BayMorph-Image-Sha256"] == sha256
    assert data.headers["X-BayMorph-Shape"] == "20,30"
    assert data.headers["X-BayMorph-Dtype"] == "<f4"
    assert data.body == pixels.astype("<f4").tobytes()


def test_config_with_the_engine(app, project: Path) -> None:
    shutil.copy(EXAMPLE_CONFIG, project / "configs" / "example.yaml")
    text = EXAMPLE_CONFIG.read_text(encoding="utf-8")

    loaded = payload(
        call(app, "POST", "/api/v1/config/load", body={"path": "configs/example.yaml"})
    )["config"]

    assert loaded["path"] == "configs/example.yaml"
    assert loaded["text"] == text
    assert loaded["has_comments"] is True
    assert loaded["validation"]["valid"] is True

    validation = payload(
        call(app, "POST", "/api/v1/config/validate", body={"text": text})
    )["validation"]
    assert validation["valid"] is True

    edited = text + "\n"
    (project / "configs" / "example.yaml").write_text(edited, encoding="utf-8")
    stale = call(
        app,
        "POST",
        "/api/v1/config/save",
        body={
            "path": "configs/example.yaml",
            "text": text,
            "base_sha256": loaded["sha256"],
        },
    )

    assert stale.status == 409
    assert (project / "configs" / "example.yaml").read_text("utf-8") == edited

    saved = call(
        app,
        "POST",
        "/api/v1/config/save",
        body={
            "path": "configs/example.yaml",
            "text": text,
            "base_sha256": hashlib.sha256(edited.encode("utf-8")).hexdigest(),
        },
    )

    assert saved.status == 200
    assert (project / "configs" / "example.yaml").read_text("utf-8") == text


def test_a_run_with_the_real_runner_reports_its_outcomes(
    start_server, project: Path
) -> None:
    """The terminal command fails early (its image is missing): no fit runs."""
    mapping = yaml.safe_load(EXAMPLE_CONFIG.read_text(encoding="utf-8"))
    mapping.pop("simulation")
    mapping["data"]["image_path"] = "data/missing.fits"
    config = project / "configs" / "missing.yaml"
    config.write_text(yaml.safe_dump(mapping, sort_keys=False), encoding="utf-8")
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path(baymorph.__file__).resolve().parents[1])
    app = start_server(project, environment=environment)
    stream = EventStream(app)

    try:
        stream.message()
        body = {"config": "configs/missing.yaml", "mode": "fast"}
        run = payload(call(app, "POST", "/api/v1/runs", body=body))["run"]
        lines = []

        while True:
            message = stream.message()

            if message["type"] == "log" and message["run"] == run["id"]:
                lines.append(message["line"])

            if message["type"] == "run" and "outcomes" in message["run"]:
                final = message["run"]
                break
    finally:
        stream.close()
        app.stop_job()

    assert run["status"] == "running"
    assert run["models"] == ["single_sersic"]
    assert run["shown_command"] == "baymorph run configs/missing.yaml --mode fast"
    assert final["status"] == "exited"
    assert final["exit_code"] == 1
    assert final["models"] == ["single_sersic"]
    assert [outcome["status"] for outcome in final["outcomes"]] == ["missing"]
    assert any(line.startswith("baymorph: error:") for line in lines)

    replay = call(app, "GET", f"/api/v1/runs/{run['id']}/log")
    assert replay.body.decode("utf-8").splitlines() == lines
    assert app.store.snapshot()["runs"][-1] == final
