"""Session of the browser application, persisted in the project folder.

The session is what the page shows and what survives a restart of the server:
the project, the image opened, the configuration loaded, the runs started and
an event log. It is kept in ``<project>/.baymorph-app/session.json`` with its
own schema version, ``SCHEMA``.

Every change bumps the integer ``revision`` and is written at once, atomically
(a temporary file in the same folder, flushed and synchronised to disk, then
``os.replace``), under a lock. A caller that passes the revision it saw to
``SessionStore.update`` gets ``StaleRevision`` when the session has changed
since.

A file that is not valid JSON, not an object, or of another schema is ignored
but never deleted: the store starts fresh, says so in its event log, and moves
the file aside in the same folder before its first write. Times are ISO 8601
strings in UTC. The module uses the standard library only.
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
import threading
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "baymorph.app.session/1"
"""Schema of the persisted session; another schema is ignored on load."""

STATE_FOLDER = ".baymorph-app"
"""Folder of the application's own files inside the project."""

SESSION_FILE = "session.json"

MAX_EVENTS = 500
"""Number of events kept: the newest."""

UPDATABLE_KEYS = frozenset({"image", "config"})
"""Keys that ``SessionStore.update`` changes; runs and events have their own
methods."""

_EVENT_KEYS = frozenset({"time", "kind"})


class StaleRevision(Exception):
    """A change was based on a revision of the session that is not current."""


def utc_now() -> str:
    """Return the current time as an ISO 8601 string in UTC.

    Returns
    -------
    str
        For example ``2026-12-02T14:30:05.123+00:00``.
    """
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _pid_alive(pid: Any) -> bool:
    """Return whether a process with this identifier exists."""
    if type(pid) is not int or pid <= 0:
        return False

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # The process exists but belongs to another user.
        return True

    return True


def _is_session(payload: Any) -> str | None:
    """Return why a parsed file is not a session of this schema, or None."""
    if not isinstance(payload, dict):
        return "the file does not hold a JSON object"

    if payload.get("schema") != SCHEMA:
        return f"its schema is {payload.get('schema')!r}, not {SCHEMA!r}"

    revision = payload.get("revision")

    if type(revision) is not int or revision < 0:
        return "its revision is not a non-negative integer"

    for key in UPDATABLE_KEYS:
        if payload.get(key) is not None and not isinstance(payload.get(key), dict):
            return f"its {key!r} is neither an object nor null"

    runs = payload.get("runs")

    if not isinstance(runs, list) or not all(
        isinstance(run, dict) and isinstance(run.get("id"), str) for run in runs
    ):
        return "its runs are not a list of records with an id"

    events = payload.get("events")

    if not isinstance(events, list) or not all(
        isinstance(event, dict) for event in events
    ):
        return "its events are not a list of objects"

    return None


class SessionStore:
    """The session of one project, kept in memory and on disk.

    Parameters
    ----------
    project : pathlib.Path
        Project folder. The session lives in ``<project>/.baymorph-app/``,
        which is created at the first write.
    on_change : callable, optional
        Called with a snapshot after every change, under the store's lock, so
        that successive snapshots reach it in the order of their revisions. It
        must return quickly and must not call the store.

    Notes
    -----
    The snapshot holds ``schema``, ``revision``, ``project``, ``image``,
    ``config``, ``runs`` and ``events``. Loading a session whose runs are
    recorded as running marks those whose process is gone as ``interrupted``.
    """

    def __init__(
        self,
        project: Path,
        *,
        on_change: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.project = Path(project).resolve()
        self.folder = self.project / STATE_FOLDER
        self.path = self.folder / SESSION_FILE
        self._on_change = on_change
        self._lock = threading.Lock()
        self._set_aside: Path | None = None
        self._state = self._fresh()
        self._load()

    # -- loading -------------------------------------------------------------

    def _fresh(self) -> dict[str, Any]:
        """Return an empty session of this project."""
        return {
            "schema": SCHEMA,
            "revision": 0,
            "project": str(self.project),
            "image": None,
            "config": None,
            "runs": [],
            "events": [],
        }

    def _aside_path(self) -> Path:
        """Return a free name, in the same folder, for an ignored file."""
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        candidate = self.folder / f"{SESSION_FILE}.ignored-{stamp}"
        number = 1

        while candidate.exists():
            candidate = self.folder / f"{SESSION_FILE}.ignored-{stamp}-{number}"
            number += 1

        return candidate

    def _load(self) -> None:
        """Read the session file when it exists and holds this schema."""
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            return

        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            reason = f"it is not valid JSON ({error})"
        else:
            reason = _is_session(payload)

        if reason is not None:
            self._set_aside = self._aside_path()
            self._state["events"].append(
                {
                    "time": utc_now(),
                    "kind": "session_ignored",
                    "file": SESSION_FILE,
                    "reason": reason,
                    "kept_as": self._set_aside.name,
                }
            )
            return

        state = self._fresh()
        state.update(
            {key: payload.get(key) for key in ("revision", "image", "config")}
        )
        state["runs"] = payload["runs"]
        state["events"] = payload["events"][-MAX_EVENTS:]

        for run in state["runs"]:
            if run.get("status") == "running" and not _pid_alive(run.get("pid")):
                run["status"] = "interrupted"
                state["events"].append(
                    {
                        "time": utc_now(),
                        "kind": "run_interrupted",
                        "run": run["id"],
                        "reason": "its process was gone when the session loaded",
                    }
                )

        state["events"] = state["events"][-MAX_EVENTS:]
        self._state = state

    # -- reading -------------------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        """Return a deep copy of the session.

        Returns
        -------
        dict
            The session, safe to change and to serialise.
        """
        with self._lock:
            return copy.deepcopy(self._state)

    # -- changing ------------------------------------------------------------

    def update(self, *, revision: int | None = None, **changes: Any) -> dict[str, Any]:
        """Change the image or the configuration of the session.

        Parameters
        ----------
        revision : int, optional
            The revision the caller saw. When given, it must be the current
            one.
        **changes
            New values of ``image`` and ``config`` (an object or None).

        Returns
        -------
        dict
            A snapshot of the changed session.

        Raises
        ------
        ValueError
            A key other than ``image`` or ``config``, a value that is neither
            an object nor None, or a revision that is not an integer.
        StaleRevision
            The session changed since ``revision``.
        """
        unknown = sorted(set(changes) - UPDATABLE_KEYS)

        if unknown:
            raise ValueError(
                f"Unknown session keys {unknown}: update changes only "
                f"{sorted(UPDATABLE_KEYS)}."
            )

        for key, value in changes.items():
            if value is not None and not isinstance(value, dict):
                raise ValueError(f"The session's {key!r} must be an object or null.")

        if revision is not None and type(revision) is not int:
            raise ValueError("The revision must be an integer.")

        with self._lock:
            if revision is not None and revision != self._state["revision"]:
                raise StaleRevision(
                    f"The session is at revision {self._state['revision']}, "
                    f"not {revision}: reload it before changing it."
                )

            state = copy.deepcopy(self._state)
            state.update(copy.deepcopy(changes))
            return self._commit(state)

    def note(self, kind: str, **detail: Any) -> None:
        """Add an event to the session's log, which keeps the newest 500.

        Parameters
        ----------
        kind : str
            Kind of event, such as ``image_opened``.
        **detail
            JSON values that describe it; ``time`` and ``kind`` are reserved.
        """
        if not isinstance(kind, str) or not kind:
            raise ValueError("The kind of an event must be a non-empty string.")

        reserved = sorted(_EVENT_KEYS & set(detail))

        if reserved:
            raise ValueError(f"Reserved event keys: {reserved}.")

        event = {"time": utc_now(), "kind": kind, **copy.deepcopy(detail)}

        with self._lock:
            state = copy.deepcopy(self._state)
            state["events"] = [*state["events"], event][-MAX_EVENTS:]
            self._commit(state)

    def upsert_run(self, record: dict[str, Any]) -> dict[str, Any]:
        """Add a run record, or merge it into the stored one with its id.

        The keys of ``record`` replace those of the stored record; the other
        stored keys are kept.

        Parameters
        ----------
        record : dict
            Run record with a string ``id``.

        Returns
        -------
        dict
            A copy of the stored record after the merge.
        """
        if not isinstance(record, dict) or not isinstance(record.get("id"), str):
            raise ValueError("A run record must be an object with a string id.")

        with self._lock:
            state = copy.deepcopy(self._state)

            for stored in state["runs"]:
                if stored["id"] == record["id"]:
                    stored.update(copy.deepcopy(record))
                    merged = stored
                    break
            else:
                merged = copy.deepcopy(record)
                state["runs"].append(merged)

            self._commit(state)
            return copy.deepcopy(merged)

    # -- writing -------------------------------------------------------------

    def _commit(self, state: dict[str, Any]) -> dict[str, Any]:
        """Write a changed session and make it current; the lock is held.

        The new state replaces the old one only once it is on disk, so a
        failed write leaves the session as it was.
        """
        state["revision"] = self._state["revision"] + 1
        text = json.dumps(state, allow_nan=False, indent=1)

        self.folder.mkdir(exist_ok=True)

        if self._set_aside is not None:
            if self.path.exists():
                os.rename(self.path, self._set_aside)

            self._set_aside = None

        descriptor, temporary = tempfile.mkstemp(
            dir=self.folder, prefix=".session-", suffix=".tmp"
        )

        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                stream.write(text)
                stream.flush()
                os.fsync(stream.fileno())

            os.replace(temporary, self.path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise

        self._state = state
        snapshot = copy.deepcopy(state)

        if self._on_change is not None:
            self._on_change(copy.deepcopy(snapshot))

        return snapshot
