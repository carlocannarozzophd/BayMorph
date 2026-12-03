"""Tests for the session store of the browser application."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from baymorph.app import session as session_module
from baymorph.app.session import (
    MAX_EVENTS,
    SCHEMA,
    SessionStore,
    StaleRevision,
)


def _session_file(project: Path) -> Path:
    return project / ".baymorph-app" / "session.json"


def _write_session(project: Path, payload: object) -> Path:
    path = _session_file(project)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _dead_pid() -> int:
    """Return the identifier of a child that has exited and been reaped."""
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    return child.pid


def test_a_new_store_is_empty_and_writes_nothing(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)

    snapshot = store.snapshot()

    assert snapshot == {
        "schema": SCHEMA,
        "revision": 0,
        "project": str(tmp_path.resolve()),
        "image": None,
        "config": None,
        "runs": [],
        "events": [],
    }
    assert not (tmp_path / ".baymorph-app").exists()


def test_update_bumps_the_revision_and_writes_the_file(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)

    changed = store.update(image={"path": "data/galaxy.fits", "sha256": "ab"})

    assert changed["revision"] == 1
    assert changed["image"] == {"path": "data/galaxy.fits", "sha256": "ab"}
    on_disk = json.loads(_session_file(tmp_path).read_text(encoding="utf-8"))
    assert on_disk == changed == store.snapshot()

    store.update(config=None)

    assert store.snapshot()["revision"] == 2
    leftovers = [
        path.name
        for path in (tmp_path / ".baymorph-app").iterdir()
        if path.name != "session.json"
    ]
    assert leftovers == []


def test_a_failed_write_leaves_the_file_and_the_session_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SessionStore(tmp_path)
    store.update(image={"path": "first.fits"})
    before = _session_file(tmp_path).read_bytes()

    def refuse(source, destination):
        raise OSError("disk full")

    monkeypatch.setattr(session_module.os, "replace", refuse)

    with pytest.raises(OSError, match="disk full"):
        store.update(image={"path": "second.fits"})

    monkeypatch.undo()

    assert _session_file(tmp_path).read_bytes() == before
    assert store.snapshot()["image"] == {"path": "first.fits"}
    assert store.snapshot()["revision"] == 1
    assert sorted(path.name for path in (tmp_path / ".baymorph-app").iterdir()) == [
        "session.json"
    ]


def test_update_refuses_unknown_keys_and_values(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)

    with pytest.raises(ValueError, match="Unknown session keys"):
        store.update(imgae={"path": "typo.fits"})

    for key in ("runs", "events", "schema", "project"):
        with pytest.raises(ValueError, match="Unknown session keys"):
            store.update(**{key: []})

    with pytest.raises(ValueError, match="object or null"):
        store.update(image="galaxy.fits")

    with pytest.raises(ValueError, match="integer"):
        store.update(revision=True, image=None)

    assert store.snapshot()["revision"] == 0
    assert not _session_file(tmp_path).exists()


def test_a_stale_revision_is_refused_before_any_write(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    store.update(revision=0, image={"path": "a.fits"})
    before = _session_file(tmp_path).read_bytes()

    with pytest.raises(StaleRevision, match="revision 1, not 0"):
        store.update(revision=0, image={"path": "b.fits"})

    assert _session_file(tmp_path).read_bytes() == before
    assert store.update(revision=1, image={"path": "b.fits"})["revision"] == 2


def test_a_session_of_this_schema_is_loaded(tmp_path: Path) -> None:
    first = SessionStore(tmp_path)
    first.update(config={"path": "configs/galaxy.yaml", "sha256": "cd"})
    first.note("config_loaded", path="configs/galaxy.yaml")
    first.upsert_run({"id": "20261202T143005Z-1a2b3c", "status": "exited"})

    second = SessionStore(tmp_path)

    assert second.snapshot() == first.snapshot()
    assert second.snapshot()["revision"] == 3


# An image record as the server keeps it, without the display statistics, as
# sessions written before they existed hold it.
EARLIER_IMAGE = {
    "path": "data/galaxy.fits",
    "sha256": "ab" * 32,
    "hdu_index": 0,
    "hdu_name": "PRIMARY",
    "shape": {"rows": 64, "columns": 96},
    "display_percentiles": {"p0.5": 0.0, "p99.5": 100.0},
    "facts": {"telescope": None},
    "header": {"cards": []},
}


@pytest.mark.parametrize(
    "image",
    [
        EARLIER_IMAGE,
        {
            **EARLIER_IMAGE,
            "display": {"median": 5.0, "scale": 20.0, "black": -35.0, "white": 900.0},
        },
        {
            **EARLIER_IMAGE,
            "display": dict.fromkeys(("median", "scale", "black", "white")),
        },
    ],
    ids=["without display", "with display", "with undefined display"],
)
def test_an_image_record_with_or_without_display_is_loaded_unchanged(
    tmp_path: Path, image: dict
) -> None:
    _write_session(
        tmp_path,
        {
            "schema": SCHEMA,
            "revision": 4,
            "project": str(tmp_path.resolve()),
            "image": image,
            "config": None,
            "runs": [],
            "events": [],
        },
    )

    snapshot = SessionStore(tmp_path).snapshot()

    assert snapshot["image"] == image
    assert snapshot["revision"] == 4
    assert snapshot["events"] == []


@pytest.mark.parametrize(
    "content",
    [
        b"{not json",
        b"\xff\xfe",
        json.dumps([1, 2, 3]).encode(),
        json.dumps({"schema": "baymorph.app.session/0", "revision": 4}).encode(),
        json.dumps({"schema": SCHEMA, "revision": "4"}).encode(),
        json.dumps(
            {"schema": SCHEMA, "revision": 1, "runs": [{"no": "id"}], "events": []}
        ).encode(),
    ],
)
def test_another_session_file_is_ignored_and_kept(
    tmp_path: Path, content: bytes
) -> None:
    path = _session_file(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(content)

    store = SessionStore(tmp_path)
    snapshot = store.snapshot()

    assert snapshot["revision"] == 0
    assert snapshot["image"] is None and snapshot["runs"] == []
    [event] = snapshot["events"]
    assert event["kind"] == "session_ignored"
    assert event["kept_as"].startswith("session.json.ignored-")
    assert path.read_bytes() == content

    store.update(image=None)

    assert (path.parent / event["kept_as"]).read_bytes() == content
    assert json.loads(path.read_text(encoding="utf-8"))["schema"] == SCHEMA


def test_runs_whose_process_is_gone_are_marked_interrupted(tmp_path: Path) -> None:
    gone = _dead_pid()
    runs = [
        {"id": "a", "status": "running", "pid": gone},
        {"id": "b", "status": "running", "pid": os.getpid()},
        {"id": "c", "status": "exited", "pid": gone, "exit_code": 0},
        {"id": "d", "status": "running"},
    ]
    _write_session(
        tmp_path,
        {
            "schema": SCHEMA,
            "revision": 7,
            "project": "/elsewhere",
            "image": None,
            "config": None,
            "runs": runs,
            "events": [],
        },
    )

    snapshot = SessionStore(tmp_path).snapshot()

    assert [run["status"] for run in snapshot["runs"]] == [
        "interrupted",
        "running",
        "exited",
        "interrupted",
    ]
    assert snapshot["revision"] == 7
    assert snapshot["project"] == str(tmp_path.resolve())
    assert [event["run"] for event in snapshot["events"]] == ["a", "d"]
    assert {event["kind"] for event in snapshot["events"]} == {"run_interrupted"}


def test_the_event_log_keeps_the_newest_events(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)

    for number in range(MAX_EVENTS + 10):
        store.note("image_opened", number=number)

    events = store.snapshot()["events"]

    assert len(events) == MAX_EVENTS
    assert [event["number"] for event in events] == list(range(10, MAX_EVENTS + 10))
    assert events[-1]["kind"] == "image_opened"
    assert events[-1]["time"].endswith("+00:00")

    with pytest.raises(ValueError, match="Reserved"):
        store.note("image_opened", time="now")

    with pytest.raises(ValueError, match="non-empty"):
        store.note("")


def test_a_value_that_is_not_json_changes_nothing(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    store.note("results_viewed", model="single_sersic")
    revision = store.snapshot()["revision"]

    with pytest.raises(ValueError):
        store.note("results_viewed", value=float("nan"))

    assert store.snapshot()["revision"] == revision
    assert "nan" not in _session_file(tmp_path).read_text(encoding="utf-8").lower()


def test_upsert_run_merges_the_keys_of_a_record(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)

    store.upsert_run({"id": "r1", "status": "running", "pid": 12})
    store.upsert_run({"id": "r1", "models": ["single_sersic"]})
    merged = store.upsert_run({"id": "r1", "status": "exited", "exit_code": 0})
    store.upsert_run({"id": "r2", "status": "running"})

    assert merged == {
        "id": "r1",
        "status": "exited",
        "pid": 12,
        "models": ["single_sersic"],
        "exit_code": 0,
    }
    assert [run["id"] for run in store.snapshot()["runs"]] == ["r1", "r2"]

    with pytest.raises(ValueError, match="string id"):
        store.upsert_run({"status": "running"})


def test_snapshots_are_copies_and_reach_the_listener_in_order(tmp_path: Path) -> None:
    seen: list[int] = []
    store = SessionStore(
        tmp_path, on_change=lambda snapshot: seen.append(snapshot["revision"])
    )

    snapshot = store.update(image={"path": "a.fits"})
    snapshot["image"]["path"] = "changed.fits"
    store.snapshot()["runs"].append({"id": "x"})

    assert store.snapshot()["image"] == {"path": "a.fits"}
    assert store.snapshot()["runs"] == []

    def change(number: int) -> None:
        for _ in range(10):
            store.note("event", thread=number)

    threads = [threading.Thread(target=change, args=(number,)) for number in range(4)]

    for thread in threads:
        thread.start()

    for thread in threads:
        thread.join()

    assert seen == list(range(1, 42))
    assert store.snapshot()["revision"] == 41
