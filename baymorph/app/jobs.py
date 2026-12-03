"""Job runner of the BayMorph browser application.

A fit runs as the terminal command, ``python -P -m baymorph.cli run <absolute
yaml> --mode <mode>``, in a child process that leads its own session and
process group, with the project as working directory and ``stdin`` from
``/dev/null``. Its stdout and stderr go straight to a log file,
``<project>/.baymorph-app/logs/<run id>.log``, which a tail thread follows, so
the fit survives the server and its log can be replayed. ``-P`` keeps the
working directory off ``sys.path``, so a ``baymorph/`` folder or a
``numpy.py`` in a project cannot shadow the installed packages.

The child's environment is built from the one captured when the server
started, before the server changed its own, plus unbuffered UTF-8 output, and
is checked once to import the server's own ``baymorph`` package.

One job runs at a time per runner and, through the lock file
``<project>/.baymorph-app/job.lock``, per project across application
instances.

Run records
-----------
A run record is a JSON-safe dictionary: ``id`` (made of ``[0-9A-Za-z_-]``,
increasing with the start time), ``mode``, ``config`` (absolute path),
``command`` (the argument list), ``shown_command`` (the equivalent terminal
command, relative to the project), ``log``, ``status`` (``"running"``, then
``"exited"``), ``started`` (ISO 8601, UTC), ``pid`` and ``pgid``. The final
record adds ``exit_code`` (negative for a signal), ``ended`` and
``cancelled`` (True when :meth:`JobRunner.cancel` signalled the job).

Messages
--------
The runner hands every change to its ``publish`` callable:
``{"type": "run", "run": record}`` and
``{"type": "log", "run": <id>, "line": <str>}``. The initial record is
published inside :meth:`JobRunner.start`, before any log line of the run; the
final record after the log is drained, the child reaped and the lock
released, so :meth:`JobRunner.busy` is already False when it arrives. Log
lines and the final record are published from the runner's tail thread:
``publish`` must be thread-safe and must not block.

Only the standard library is used; the top-level ``baymorph`` package is
imported only to locate it.
"""

from __future__ import annotations

import codecs
import copy
import fcntl
import json
import os
import re
import secrets
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import baymorph

__all__ = [
    "INFERENCE_MODES",
    "JobBusy",
    "JobRunner",
    "child_environment",
    "verify_child_package",
]

INFERENCE_MODES: tuple[str, ...] = ("fast", "evidence")
"""Modes a job may run in."""

PACKAGE_CHECK_TIMEOUT_SECONDS = 60.0
"""Longest time a child may take to import ``baymorph`` in the package check."""

_PACKAGE_PROBE = "import baymorph; print(baymorph.__file__)"


class JobBusy(RuntimeError):
    """A job already runs for this project.

    Either this runner's job, or another process's that holds the project
    lock file with a live process id.
    """


def child_environment(base: Mapping[str, str]) -> dict[str, str]:
    """Return the environment of a job child.

    Parameters
    ----------
    base : mapping of str to str
        The environment captured when the server started, before the server
        changed its own (for example its ``BAYMORPH_USETEX``).

    Returns
    -------
    dict of str to str
        A copy of ``base`` with ``PYTHONUNBUFFERED=1`` and
        ``PYTHONIOENCODING=utf-8``.

    Raises
    ------
    ValueError
        If a key or a value is not a string.
    """
    environment: dict[str, str] = {}

    for key, value in base.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError(
                f"The environment entry {key!r} must map a string to a string."
            )

        environment[key] = value

    environment["PYTHONUNBUFFERED"] = "1"
    environment["PYTHONIOENCODING"] = "utf-8"
    return environment


def _server_package_file() -> Path:
    """Return the resolved ``__init__.py`` of the server's ``baymorph``."""
    return Path(baymorph.__file__).resolve()


def _child_package_file(env: Mapping[str, str], cwd: Path | None) -> Path:
    """Return the resolved ``baymorph.__file__`` that a child imports."""
    try:
        completed = subprocess.run(
            [sys.executable, "-P", "-c", _PACKAGE_PROBE],
            env=dict(env),
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=PACKAGE_CHECK_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(
            f"A child Python did not import baymorph within {error.timeout:g} s."
        ) from error

    lines = completed.stdout.splitlines()

    if completed.returncode != 0 or not lines:
        detail = completed.stderr.strip().splitlines()
        raise RuntimeError(
            "A child Python could not import baymorph (exit code "
            f"{completed.returncode}): {detail[-1] if detail else 'no message'}"
        )

    return Path(lines[-1].strip()).resolve()


def verify_child_package(
    env: Mapping[str, str], *, cwd: Path | None = None
) -> dict[str, str]:
    """Check that a child Python imports the server's ``baymorph`` package.

    The child runs ``[sys.executable, "-P", "-c", "import baymorph;
    print(baymorph.__file__)"]`` with ``env`` in ``cwd``. When the file it
    prints differs from the server's ``baymorph.__file__`` (paths compared
    after ``resolve()``), the folder that holds the server's package is
    prepended to ``PYTHONPATH`` and the check is made once more.

    Parameters
    ----------
    env : mapping of str to str
        Environment of the child, usually :func:`child_environment`.
    cwd : pathlib.Path, optional
        Working directory of the check: the folder where the jobs will run,
        so that a relative ``PYTHONPATH`` entry resolves as it will for
        them. By default the current directory.

    Returns
    -------
    dict of str to str
        The environment to give the jobs: a copy of ``env``, with the
        server's package root prepended to ``PYTHONPATH`` when the retry was
        needed.

    Raises
    ------
    RuntimeError
        If the child cannot import ``baymorph``, takes longer than
        :data:`PACKAGE_CHECK_TIMEOUT_SECONDS`, or still imports another
        package after the retry.
    """
    expected = _server_package_file()
    environment = dict(env)
    found = _child_package_file(environment, cwd)

    if found == expected:
        return environment

    root = str(expected.parent.parent)
    current = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = (
        root if not current else f"{root}{os.pathsep}{current}"
    )
    retried = _child_package_file(environment, cwd)

    if retried != expected:
        raise RuntimeError(
            f"A child Python imports baymorph from {retried}, not from the "
            f"server's {expected}, even with {root} first on PYTHONPATH."
        )

    return environment


class _LineSplitter:
    """Split the bytes of a log into lines.

    The bytes are decoded as UTF-8 incrementally, so a character split
    across two reads is decoded whole, and an undecodable byte becomes
    U+FFFD. ``\\r\\n`` is one line end, and a lone ``\\r`` or ``\\n`` is one
    too, also when ``\\r`` and ``\\n`` arrive in different reads.
    """

    _END = re.compile(r"\r\n|\r|\n")

    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._partial: list[str] = []
        self._after_carriage_return = False

    def feed(self, data: bytes) -> list[str]:
        """Return the lines completed by ``data``."""
        return self._split(self._decoder.decode(data))

    def finish(self) -> list[str]:
        """Return the remaining lines, the last one without a line end."""
        lines = self._split(self._decoder.decode(b"", final=True))

        if self._partial:
            lines.append("".join(self._partial))
            self._partial = []

        return lines

    def _split(self, text: str) -> list[str]:
        if not text:
            return []

        if self._after_carriage_return and text.startswith("\n"):
            text = text[1:]

        self._after_carriage_return = False

        if not text:
            return []

        lines = []
        position = 0

        for match in self._END.finditer(text):
            self._partial.append(text[position : match.start()])
            lines.append("".join(self._partial))
            self._partial = []
            position = match.end()

        if position < len(text):
            self._partial.append(text[position:])

        self._after_carriage_return = text.endswith("\r")
        return lines


@dataclass
class _Job:
    """State of one job: its record, child and threads."""

    record: dict[str, Any]
    process: subprocess.Popen
    pgid: int
    log: Path
    lock_pid: int
    exited: threading.Event = field(default_factory=threading.Event)
    finished: threading.Event = field(default_factory=threading.Event)
    cancelled: bool = False
    escalation: threading.Thread | None = None
    tail: threading.Thread | None = None


def _pid_alive(pid: int) -> bool:
    """Return whether a process exists; PermissionError means it does."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True

    return True


def _group_alive(pgid: int) -> bool:
    """Return whether a process group still has a member."""
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True

    return True


def _signal_group(pgid: int, number: int) -> None:
    """Send a signal to a process group; a missing group is already gone."""
    try:
        os.killpg(pgid, number)
    except ProcessLookupError:
        pass


def _utc_iso(moment: datetime) -> str:
    """Return a UTC time as an ISO 8601 string."""
    return moment.isoformat(timespec="milliseconds")


class JobRunner:
    """Run one fit at a time as the terminal command in a child process.

    Parameters
    ----------
    project : pathlib.Path
        The project folder: the jobs' working directory, which holds the
        lock file and the logs under ``.baymorph-app/``.
    env : mapping of str to str
        The base environment captured when the server started. The child's
        environment, :func:`child_environment` of it checked by
        :func:`verify_child_package` in the project, is built at the first
        :meth:`start` and kept for the runner's life: creating a runner
        starts no process.
    publish : callable
        Receives every run record and log line (see the module docstring).
        It is called from the request thread inside :meth:`start` and from
        the runner's tail thread, so it must be thread-safe and must not
        block.

    Notes
    -----
    :meth:`cancel` sends SIGINT to the child, so that Python raises
    ``KeyboardInterrupt`` and the fit stops its sampler pool and finishes its
    writes. A thread then escalates: if the child still runs after
    :attr:`interrupt_grace_seconds`, or has exited leaving processes in its
    group, the group receives SIGTERM, and after
    :attr:`terminate_grace_seconds` SIGKILL. The child keeps an ignored SIGINT
    of the server process across ``exec``; :func:`baymorph.app.server.serve`
    makes sure that SIGINT is not ignored.
    """

    interrupt_grace_seconds: float = 10.0
    """Time allowed after SIGINT before the group receives SIGTERM."""

    terminate_grace_seconds: float = 5.0
    """Time allowed after SIGTERM before the group receives SIGKILL."""

    poll_seconds: float = 0.1
    """Interval at which the tail thread reads the log."""

    def __init__(
        self,
        project: Path,
        env: Mapping[str, str],
        publish: Callable[[dict[str, Any]], None],
    ) -> None:
        self.project = Path(project).resolve()
        self.env = dict(env)
        self.publish = publish
        self._lock = threading.Lock()
        self._environment_lock = threading.Lock()
        self._environment: dict[str, str] | None = None
        self._job: _Job | None = None
        self._running = False
        self._last_start: datetime | None = None

    @property
    def lock_path(self) -> Path:
        """pathlib.Path : The project's job lock file."""
        return self.project / ".baymorph-app" / "job.lock"

    @property
    def log_dir(self) -> Path:
        """pathlib.Path : The folder of the job logs."""
        return self.project / ".baymorph-app" / "logs"

    # Seams -------------------------------------------------------------------

    def _command(self, config: Path, mode: str) -> list[str]:
        """Return the command of a job; tests replace it with a fake child."""
        return [
            sys.executable,
            "-P",
            "-m",
            "baymorph.cli",
            "run",
            str(config),
            "--mode",
            mode,
        ]

    def _verified_environment(self) -> dict[str, str]:
        """Return the checked child environment, built once per runner."""
        with self._environment_lock:
            if self._environment is None:
                self._environment = verify_child_package(
                    child_environment(self.env), cwd=self.project
                )

            return dict(self._environment)

    # Public interface ----------------------------------------------------------

    def start(self, config: Path, mode: str) -> dict[str, Any]:
        """Start a fit of ``config`` in ``mode`` as a child process.

        Parameters
        ----------
        config : pathlib.Path
            An existing configuration file inside the project.
        mode : {"fast", "evidence"}
            Inference mode, passed as ``--mode``.

        Returns
        -------
        dict
            A copy of the initial run record, already published.

        Raises
        ------
        ValueError
            If the mode is unknown or the configuration is outside the
            project.
        FileNotFoundError
            If the configuration file does not exist.
        JobBusy
            If a job of this runner runs, or the project lock file names a
            live process (or cannot be read).
        RuntimeError
            If the child environment fails the package check.
        """
        if mode not in INFERENCE_MODES:
            raise ValueError(
                f"Unknown mode {mode!r}: choose one of {', '.join(INFERENCE_MODES)}."
            )

        path = Path(config).resolve()

        if not path.is_file():
            raise FileNotFoundError(f"The configuration file does not exist: {config}.")

        try:
            relative = path.relative_to(self.project)
        except ValueError:
            raise ValueError(
                f"The configuration {path} is not inside the project {self.project}."
            ) from None

        with self._lock:
            if self._running:
                running = None if self._job is None else self._job.record["id"]
                raise JobBusy(
                    "A BayMorph job of this application is already running"
                    + ("" if running is None else f" (run {running})")
                    + ": one job at a time."
                )

            self._running = True

        try:
            job = self._spawn(path, relative, mode)
        except BaseException:
            with self._lock:
                self._running = False

            raise

        record = copy.deepcopy(job.record)

        try:
            self.publish({"type": "run", "run": copy.deepcopy(record)})
        finally:
            job.tail.start()

        return record

    def cancel(self) -> bool:
        """Cancel the running job.

        SIGINT goes to the child at once, and a background thread escalates
        to SIGTERM and SIGKILL of its process group after the grace periods.

        Returns
        -------
        bool
            True when a running job was signalled, now or by an earlier
            call; False when no job runs.
        """
        with self._lock:
            job = self._job

            if job is None or not self._running or job.exited.is_set():
                return False

            if job.cancelled:
                return True

            job.cancelled = True
            job.process.send_signal(signal.SIGINT)
            job.escalation = threading.Thread(
                target=self._escalate,
                args=(job,),
                name=f"baymorph-app-cancel-{job.record['id']}",
                daemon=True,
            )
            job.escalation.start()
            return True

    def busy(self) -> bool:
        """Return whether a job of this runner is running.

        True from :meth:`start` until the child is reaped and the lock file
        released, which happens before the final record is published.
        """
        with self._lock:
            return self._running

    def current(self) -> dict[str, Any] | None:
        """Return a copy of the latest run record, or None before any start."""
        with self._lock:
            return None if self._job is None else copy.deepcopy(self._job.record)

    def shutdown(self) -> None:
        """Cancel a running job, wait for it to end and release the lock."""
        with self._lock:
            job = self._job

        if job is None:
            return

        self.cancel()

        with self._lock:
            escalation = job.escalation

        if escalation is not None and escalation is not threading.current_thread():
            escalation.join()

        tail = job.tail

        if tail is not None and tail.ident is not None:
            if tail is not threading.current_thread():
                tail.join()

        self._release_lock(job.lock_pid)

    # Internals -------------------------------------------------------------------

    def _next_start(self) -> datetime:
        """Return a start time later than the previous one of this runner."""
        moment = datetime.now(timezone.utc)

        if self._last_start is not None and moment <= self._last_start:
            moment = self._last_start + timedelta(microseconds=1)

        self._last_start = moment
        return moment

    def _spawn(self, config: Path, relative: Path, mode: str) -> _Job:
        """Take the project lock and start the child of one job."""
        environment = self._verified_environment()
        command = self._command(config, mode)
        started = self._next_start()
        run_id = (
            f"{started:%Y%m%dT%H%M%S}{started.microsecond:06d}Z-"
            f"{secrets.token_hex(3)}"
        )
        started_text = _utc_iso(started)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.log_dir / f"{run_id}.log"
        server_pid = os.getpid()
        self._acquire_lock(
            {
                "pid": server_pid,
                "pgid": None,
                "started": started_text,
                "command": command,
            }
        )

        try:
            with log_path.open("xb") as log:
                process = subprocess.Popen(
                    command,
                    cwd=self.project,
                    env=environment,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
        except BaseException:
            self._release_lock(server_pid)
            raise

        # The child leads a new session and group, so its group id is its pid.
        pid = process.pid
        lock_pid = server_pid

        try:
            self._rewrite_lock(
                {"pid": pid, "pgid": pid, "started": started_text, "command": command}
            )
            lock_pid = pid
        except OSError:
            # The lock still names the live server, so it still protects the
            # project, and it is released by that pid when the job ends.
            pass

        record = {
            "id": run_id,
            "mode": mode,
            "config": str(config),
            "command": list(command),
            "shown_command": (
                f"baymorph run {shlex.quote(relative.as_posix())} --mode {mode}"
            ),
            "log": str(log_path),
            "status": "running",
            "started": started_text,
            "pid": pid,
            "pgid": pid,
        }
        job = _Job(
            record=record, process=process, pgid=pid, log=log_path, lock_pid=lock_pid
        )
        job.tail = threading.Thread(
            target=self._follow,
            args=(job,),
            name=f"baymorph-app-tail-{run_id}",
            daemon=True,
        )

        with self._lock:
            self._job = job

        return job

    def _follow(self, job: _Job) -> None:
        """Publish the job's log lines, then reap it and publish its end."""
        splitter = _LineSplitter()

        try:
            with job.log.open("rb") as stream:
                while True:
                    exited = job.process.poll() is not None
                    self._publish_lines(job, splitter.feed(stream.read()))

                    if exited:
                        break

                    time.sleep(self.poll_seconds)

                self._publish_lines(job, splitter.feed(stream.read()))
                self._publish_lines(job, splitter.finish())
        finally:
            exit_code = job.process.wait()

            with self._lock:
                job.exited.set()
                escalation = job.escalation

            if escalation is not None:
                escalation.join()

            try:
                self._release_lock(job.lock_pid)
            finally:
                # Even if the lock file could not be removed, the job has
                # ended: a lock naming its dead process is replaced later.
                self._finish(job, exit_code)

    def _finish(self, job: _Job, exit_code: int) -> None:
        """Record the end of a job and publish its final record."""
        with self._lock:
            job.record.update(
                {
                    "status": "exited",
                    "exit_code": int(exit_code),
                    "ended": _utc_iso(datetime.now(timezone.utc)),
                    "cancelled": bool(job.cancelled),
                }
            )
            final = copy.deepcopy(job.record)
            self._running = False

        try:
            self.publish({"type": "run", "run": final})
        finally:
            job.finished.set()

    def _publish_lines(self, job: _Job, lines: list[str]) -> None:
        for line in lines:
            self.publish({"type": "log", "run": job.record["id"], "line": line})

    def _escalate(self, job: _Job) -> None:
        """Stop the job's process group after the grace periods."""
        for grace, number in (
            (self.interrupt_grace_seconds, signal.SIGTERM),
            (self.terminate_grace_seconds, signal.SIGKILL),
        ):
            if self._wait_for_group(job, time.monotonic() + grace):
                return

            _signal_group(job.pgid, number)

        self._wait_for_group(job, time.monotonic() + self.terminate_grace_seconds)

    def _wait_for_group(self, job: _Job, deadline: float) -> bool:
        """Wait until the leader is reaped and its group is empty."""
        while True:
            # A leader that has exited but is not yet reaped is still a
            # member of its group, so the group is judged only after reaping.
            if job.exited.is_set() and not _group_alive(job.pgid):
                return True

            remaining = deadline - time.monotonic()

            if remaining <= 0:
                return False

            if job.exited.is_set():
                time.sleep(min(0.05, remaining))
            else:
                job.exited.wait(remaining)

    def _read_lock(self) -> dict[str, Any] | None:
        """Return the content of the lock file, or None when unreadable."""
        try:
            holder = json.loads(self.lock_path.read_bytes().decode("utf-8"))
        except (OSError, ValueError):
            return None

        return holder if isinstance(holder, dict) else None

    def _guard(self):
        """Return an open guard file; hold ``fcntl.flock`` on it to edit the lock."""
        guard = self.lock_path.with_name("job.lock.guard")
        guard.parent.mkdir(parents=True, exist_ok=True)
        return guard.open("a+b")

    def _acquire_lock(self, payload: dict[str, Any]) -> None:
        """Create the project lock file, replacing one whose process is dead."""
        lock = self.lock_path

        with self._guard() as guard:
            fcntl.flock(guard.fileno(), fcntl.LOCK_EX)

            try:
                try:
                    descriptor = os.open(
                        lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644
                    )
                except FileExistsError:
                    holder = self._read_lock()
                    pid = None if holder is None else holder.get("pid")

                    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
                        raise JobBusy(
                            f"The job lock file {lock} cannot be read: remove it "
                            "if no BayMorph job runs for this project."
                        ) from None

                    if _pid_alive(pid):
                        raise JobBusy(
                            "A BayMorph job already runs for this project: the "
                            f"lock file {lock} names the live process {pid}."
                        ) from None

                    lock.unlink(missing_ok=True)
                    descriptor = os.open(
                        lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644
                    )

                try:
                    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                        json.dump(payload, stream)
                except BaseException:
                    # A half-written lock would refuse every later job.
                    lock.unlink(missing_ok=True)
                    raise
            finally:
                fcntl.flock(guard.fileno(), fcntl.LOCK_UN)

    def _rewrite_lock(self, payload: dict[str, Any]) -> None:
        """Replace the content of the project lock file atomically."""
        lock = self.lock_path

        with self._guard() as guard:
            fcntl.flock(guard.fileno(), fcntl.LOCK_EX)

            try:
                descriptor, name = tempfile.mkstemp(
                    dir=lock.parent, prefix=".job.lock.", suffix=".tmp"
                )

                try:
                    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                        json.dump(payload, stream)

                    os.chmod(name, 0o644)
                    os.replace(name, lock)
                except BaseException:
                    Path(name).unlink(missing_ok=True)
                    raise
            finally:
                fcntl.flock(guard.fileno(), fcntl.LOCK_UN)

    def _release_lock(self, pid: int) -> None:
        """Remove the project lock file if it still names ``pid``."""
        lock = self.lock_path

        if not lock.parent.is_dir():
            return

        with self._guard() as guard:
            fcntl.flock(guard.fileno(), fcntl.LOCK_EX)

            try:
                holder = self._read_lock()

                if holder is not None and holder.get("pid") == pid:
                    lock.unlink(missing_ok=True)
            finally:
                fcntl.flock(guard.fileno(), fcntl.LOCK_UN)
