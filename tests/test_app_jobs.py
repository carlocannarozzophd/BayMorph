"""Tests of the job runner of the BayMorph browser application.

Most children are tiny Python scripts written to ``tmp_path`` and started
through a runner whose command and environment seams are replaced. The real
command line runs only on configurations that stop before any fit. Waits use
events and deadlines, and every test checks that no process is left in the
process group of its job.
"""

from __future__ import annotations

import copy
import json
import os
import re
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

import baymorph
from baymorph.app import jobs

SERVER_PACKAGE = Path(baymorph.__file__).resolve()
SERVER_ROOT = SERVER_PACKAGE.parent.parent
EXAMPLE_CONFIG = SERVER_PACKAGE.parent / "resources/configs/simulated_galaxy.yaml"
DEADLINE_SECONDS = 15.0
RUN_ID = re.compile(r"[0-9A-Za-z_-]+")


class Recorder:
    """A thread-safe publish callable that keeps every message."""

    def __init__(self) -> None:
        self.runner: jobs.JobRunner | None = None
        self.busy_at_final: list[bool] = []
        self._messages: list[dict] = []
        self._condition = threading.Condition()

    def __call__(self, message: dict) -> None:
        run = message.get("run")

        if message["type"] == "run" and run["status"] == "exited" and self.runner:
            self.busy_at_final.append(self.runner.busy())

        with self._condition:
            self._messages.append(copy.deepcopy(message))
            self._condition.notify_all()

    @property
    def messages(self) -> list[dict]:
        with self._condition:
            return list(self._messages)

    def wait_for(self, predicate, what: str) -> None:
        with self._condition:
            reached = self._condition.wait_for(
                lambda: predicate(self._messages), DEADLINE_SECONDS
            )

        assert reached, f"timed out waiting for {what}"

    def wait_line(self, run_id: str, text: str) -> None:
        self.wait_for(lambda messages: text in self.lines(run_id, messages), text)

    def wait_final(self, run_id: str) -> dict:
        self.wait_for(
            lambda messages: self._final(run_id, messages) is not None,
            f"the end of run {run_id}",
        )
        return self._final(run_id, self.messages)

    def lines(self, run_id: str, messages: list[dict] | None = None) -> list[str]:
        messages = self.messages if messages is None else messages
        return [
            message["line"]
            for message in messages
            if message["type"] == "log" and message["run"] == run_id
        ]

    @staticmethod
    def _final(run_id: str, messages: list[dict]) -> dict | None:
        for message in messages:
            run = message.get("run")

            if message["type"] == "run" and run["id"] == run_id:
                if run["status"] == "exited":
                    return run

        return None


class FakeRunner(jobs.JobRunner):
    """A runner whose child is a small script and needs no package check."""

    interrupt_grace_seconds = 1.0
    terminate_grace_seconds = 1.0
    poll_seconds = 0.02

    def __init__(self, project: Path, publish, script: Path) -> None:
        super().__init__(project, os.environ, publish)
        self.script = script

    def _command(self, config: Path, mode: str) -> list[str]:
        return [sys.executable, "-u", str(self.script)]

    def _verified_environment(self) -> dict[str, str]:
        return jobs.child_environment(self.env)


def _group_gone(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return True

    return False


def _assert_group_gone(pgid: int) -> None:
    deadline = time.monotonic() + DEADLINE_SECONDS

    while not _group_gone(pgid):
        assert time.monotonic() < deadline, f"processes remain in group {pgid}"
        time.sleep(0.02)


@pytest.fixture(autouse=True)
def default_sigint():
    """Start the fake children with SIGINT at its default, as serve() does.

    A child keeps an ignored SIGINT of the test process across ``exec``, and a
    test process started in the background of a script has SIGINT ignored.
    """
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, previous)


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "galaxy.yaml").write_text("object: {}\n", encoding="utf-8")
    return root


@pytest.fixture
def make_runner(tmp_path, project):
    created: list[jobs.JobRunner] = []

    def make(script: str, *, runner_project: Path | None = None, **attributes):
        path = tmp_path / f"child_{len(created)}.py"
        path.write_text(textwrap.dedent(script), encoding="utf-8")
        recorder = Recorder()
        runner = FakeRunner(runner_project or project, recorder, path)

        for name, value in attributes.items():
            setattr(runner, name, value)

        recorder.runner = runner
        created.append(runner)
        return runner, recorder

    yield make

    for runner in created:
        runner.shutdown()


WAITING_CHILD = """
    import sys
    import time

    print("ready", flush=True)

    try:
        while True:
            time.sleep(0.02)
    except KeyboardInterrupt:
        sys.exit(1)
"""


# Environment and package check ---------------------------------------------------


def test_child_environment_adds_unbuffered_utf8_output():
    base = {"BAYMORPH_USETEX": "1", "PATH": "/bin"}

    environment = jobs.child_environment(base)

    assert environment == {
        "BAYMORPH_USETEX": "1",
        "PATH": "/bin",
        "PYTHONUNBUFFERED": "1",
        "PYTHONIOENCODING": "utf-8",
    }
    assert base == {"BAYMORPH_USETEX": "1", "PATH": "/bin"}

    with pytest.raises(ValueError):
        jobs.child_environment({"PATH": 1})


def _fake_package(root: Path, body: str = "") -> Path:
    package = root / "baymorph"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(body, encoding="utf-8")
    return root


def test_package_check_runs_where_the_jobs_run(tmp_path):
    first = _fake_package(tmp_path / "first" / "shadow").parent
    second = tmp_path / "second"
    second.mkdir()
    env = jobs.child_environment(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(["shadow", str(SERVER_ROOT)])

    # In the second folder the relative entry finds nothing: no retry.
    assert jobs.verify_child_package(env, cwd=second) == env

    # In the first folder it finds the fake package, so the check sees the
    # fake one first and the retry puts the server's package root first.
    repaired = jobs.verify_child_package(env, cwd=first)

    assert repaired["PYTHONPATH"] == os.pathsep.join(
        [str(SERVER_ROOT), "shadow", str(SERVER_ROOT)]
    )
    assert {key: value for key, value in repaired.items() if key != "PYTHONPATH"} == {
        key: value for key, value in env.items() if key != "PYTHONPATH"
    }


def test_package_check_fails_closed(tmp_path, monkeypatch):
    shadow = _fake_package(tmp_path / "shadow")
    env = jobs.child_environment(os.environ)
    env["PYTHONPATH"] = str(shadow)
    monkeypatch.setattr(
        jobs,
        "_server_package_file",
        lambda: tmp_path / "elsewhere" / "baymorph" / "__init__.py",
    )

    with pytest.raises(RuntimeError, match="even with"):
        jobs.verify_child_package(env, cwd=tmp_path)


def test_package_check_reports_a_broken_import_and_a_timeout(tmp_path, monkeypatch):
    broken = _fake_package(tmp_path / "broken", "raise ImportError('broken')\n")
    env = jobs.child_environment(os.environ)
    env["PYTHONPATH"] = str(broken)

    with pytest.raises(RuntimeError, match="could not import baymorph"):
        jobs.verify_child_package(env, cwd=tmp_path)

    slow = _fake_package(tmp_path / "slow", "import time\ntime.sleep(30)\n")
    env["PYTHONPATH"] = str(slow)
    monkeypatch.setattr(jobs, "PACKAGE_CHECK_TIMEOUT_SECONDS", 0.5)

    with pytest.raises(RuntimeError, match="did not import baymorph within"):
        jobs.verify_child_package(env, cwd=tmp_path)


@pytest.fixture(scope="module")
def verified(tmp_path_factory):
    """The checked environment of a real runner, built once for the module."""
    project = tmp_path_factory.mktemp("verified") / "project"
    (project / "configs").mkdir(parents=True)
    runner = jobs.JobRunner(project, os.environ, lambda message: None)
    return project, runner._verified_environment()


def test_child_import_proof(verified, capsys):
    project, environment = verified

    completed = subprocess.run(
        [sys.executable, "-P", "-c", "import baymorph; print(baymorph.__file__)"],
        env=environment,
        cwd=project,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    line = completed.stdout.strip().splitlines()[-1]

    assert Path(line).resolve() == SERVER_PACKAGE

    with capsys.disabled():
        print(f"\nchild baymorph.__file__: {line}")


# Line splitting -------------------------------------------------------------------


SPLIT_CASES = [
    (b"one\r\ntwo\r\n", ["one", "two"]),
    (b"one\rtwo\rthree", ["one", "two", "three"]),
    (b"a\r\r\nb\n", ["a", "", "b"]),
    (b"x\n\ny\n", ["x", "", "y"]),
    (
        "caf\u00e9 \u2014 \U0001f30c\r\nend".encode(),
        ["caf\u00e9 \u2014 \U0001f30c", "end"],
    ),
    (b"bad \xff byte\n", ["bad \ufffd byte"]),
    (b"cut \xe2\x80", ["cut \ufffd"]),
]


@pytest.mark.parametrize(("data", "expected"), SPLIT_CASES)
def test_line_splitter_at_every_split_position(data, expected):
    for position in range(len(data) + 1):
        splitter = jobs._LineSplitter()
        lines = splitter.feed(data[:position]) + splitter.feed(data[position:])
        lines += splitter.finish()

        assert lines == expected, position

    splitter = jobs._LineSplitter()
    lines = [line for byte in data for line in splitter.feed(bytes([byte]))]

    assert lines + splitter.finish() == expected


# Runs -------------------------------------------------------------------------


@pytest.mark.parametrize("code", [0, 1, 3])
def test_fake_children_print_lines_and_exit(make_runner, project, code):
    runner, recorder = make_runner(
        f"""
        import sys

        print("first line")
        print("second line \\u00e9")
        sys.stderr.write("an error line\\n")
        sys.exit({code})
        """
    )

    assert runner.current() is None
    record = runner.start(project / "configs" / "galaxy.yaml", "fast")
    final = recorder.wait_final(record["id"])

    assert recorder.lines(record["id"]) == [
        "first line",
        "second line \u00e9",
        "an error line",
    ]
    messages = recorder.messages
    assert messages[0] == {"type": "run", "run": record}
    assert messages[-1] == {"type": "run", "run": final}
    assert record["status"] == "running"
    assert record["pgid"] == record["pid"]
    assert record["shown_command"] == "baymorph run configs/galaxy.yaml --mode fast"
    assert record["config"] == str((project / "configs" / "galaxy.yaml").resolve())
    assert Path(record["log"]) == project.resolve() / ".baymorph-app" / "logs" / (
        record["id"] + ".log"
    )
    assert RUN_ID.fullmatch(record["id"])
    assert final["status"] == "exited"
    assert final["exit_code"] == code
    assert final["cancelled"] is False
    assert final["ended"] >= final["started"]
    assert recorder.busy_at_final == [False]
    assert runner.busy() is False
    assert runner.current() == final
    assert not runner.lock_path.exists()
    _assert_group_gone(record["pgid"])


def test_carriage_returns_end_lines(make_runner, project):
    runner, recorder = make_runner(
        """
        import sys

        sys.stdout.write("one\\rtwo\\r\\nthree\\n\\nfour")
        """
    )

    record = runner.start(project / "configs" / "galaxy.yaml", "evidence")
    recorder.wait_final(record["id"])

    assert recorder.lines(record["id"]) == ["one", "two", "three", "", "four"]
    _assert_group_gone(record["pgid"])


def test_run_ids_increase_and_name_the_logs(make_runner, project):
    runner, recorder = make_runner("print('done')\n")
    ids = []

    for _ in range(3):
        record = runner.start(project / "configs" / "galaxy.yaml", "fast")
        recorder.wait_final(record["id"])
        ids.append(record["id"])
        _assert_group_gone(record["pgid"])

    assert ids == sorted(ids)
    assert len(set(ids)) == 3
    assert all(RUN_ID.fullmatch(run_id) for run_id in ids)
    assert sorted(path.stem for path in runner.log_dir.iterdir()) == ids


def test_shown_command_quotes_the_relative_path(make_runner, project):
    config = project / "configs" / "my galaxy.yaml"
    config.write_text("object: {}\n", encoding="utf-8")
    runner, recorder = make_runner("print('done')\n")

    record = runner.start(config, "evidence")
    recorder.wait_final(record["id"])

    assert record["shown_command"] == (
        "baymorph run 'configs/my galaxy.yaml' --mode evidence"
    )
    _assert_group_gone(record["pgid"])


def test_start_refuses_bad_arguments(make_runner, project, tmp_path):
    runner, recorder = make_runner("print('never')\n")
    outside = tmp_path / "outside.yaml"
    outside.write_text("object: {}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Unknown mode"):
        runner.start(project / "configs" / "galaxy.yaml", "turbo")

    with pytest.raises(ValueError, match="not inside the project"):
        runner.start(outside, "fast")

    with pytest.raises(FileNotFoundError):
        runner.start(project / "configs" / "absent.yaml", "fast")

    assert runner.busy() is False
    assert runner.current() is None
    assert recorder.messages == []
    assert not (project / ".baymorph-app").exists()


def test_creating_a_runner_starts_no_process(project, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a process was started")

    monkeypatch.setattr(jobs.subprocess, "Popen", refuse)
    monkeypatch.setattr(jobs.subprocess, "run", refuse)

    runner = jobs.JobRunner(project, {"PATH": "/bin"}, lambda message: None)

    assert runner.busy() is False
    assert runner.current() is None
    assert runner.cancel() is False
    runner.shutdown()
    assert not (project / ".baymorph-app").exists()


# Locks --------------------------------------------------------------------------


def test_lock_file_refuses_a_second_runner(make_runner, project):
    first, first_messages = make_runner(WAITING_CHILD)
    second, second_messages = make_runner("print('second')\n")
    config = project / "configs" / "galaxy.yaml"

    record = first.start(config, "fast")
    first_messages.wait_line(record["id"], "ready")
    holder = json.loads(first.lock_path.read_text(encoding="utf-8"))

    assert holder == {
        "pid": record["pid"],
        "pgid": record["pgid"],
        "started": record["started"],
        "command": record["command"],
    }

    with pytest.raises(jobs.JobBusy, match=str(record["pid"])) as caught:
        second.start(config, "fast")

    assert str(first.lock_path) in str(caught.value)

    with pytest.raises(jobs.JobBusy, match="one job at a time"):
        first.start(config, "fast")

    assert first.cancel() is True
    final = first_messages.wait_final(record["id"])
    assert final["cancelled"] is True
    assert not first.lock_path.exists()
    _assert_group_gone(record["pgid"])

    other = second.start(config, "fast")
    second_messages.wait_final(other["id"])
    assert second_messages.lines(other["id"]) == ["second"]
    _assert_group_gone(other["pgid"])


def test_dead_live_and_unreadable_locks(make_runner, project):
    runner, recorder = make_runner("print('done')\n")
    config = project / "configs" / "galaxy.yaml"
    runner.lock_path.parent.mkdir(parents=True)

    runner.lock_path.write_text("not json", encoding="utf-8")
    with pytest.raises(jobs.JobBusy, match="remove it if no BayMorph job runs"):
        runner.start(config, "fast")

    # Process 1 exists but belongs to another user: PermissionError is alive.
    runner.lock_path.write_text(json.dumps({"pid": 1}), encoding="utf-8")
    with pytest.raises(jobs.JobBusy, match="live process 1"):
        runner.start(config, "fast")

    finished = subprocess.Popen([sys.executable, "-c", "pass"])
    finished.wait()
    runner.lock_path.write_text(json.dumps({"pid": finished.pid}), encoding="utf-8")

    record = runner.start(config, "fast")
    recorder.wait_final(record["id"])

    assert not runner.lock_path.exists()
    assert runner.busy() is False
    _assert_group_gone(record["pgid"])


# Cancellation ----------------------------------------------------------------------


def test_pool_child_is_cancelled_without_leftovers(make_runner, project):
    runner, recorder = make_runner(
        """
        import multiprocessing
        import time


        def work(seconds):
            time.sleep(seconds)
            return seconds


        if __name__ == "__main__":
            with multiprocessing.Pool(2) as pool:
                pending = pool.map_async(work, [60, 60])
                print("pool ready", flush=True)
                pending.get(120)
        """,
        interrupt_grace_seconds=3.0,
        terminate_grace_seconds=1.0,
    )

    record = runner.start(project / "configs" / "galaxy.yaml", "fast")
    recorder.wait_line(record["id"], "pool ready")

    assert runner.cancel() is True
    assert runner.cancel() is True
    final = recorder.wait_final(record["id"])

    assert final["cancelled"] is True
    assert final["exit_code"] != 0
    assert _group_gone(record["pgid"])


@pytest.mark.parametrize(
    ("ignored", "expected"),
    [
        (("SIGINT",), -signal.SIGTERM),
        (("SIGINT", "SIGTERM"), -signal.SIGKILL),
    ],
)
def test_child_ignoring_signals_is_stopped(make_runner, project, ignored, expected):
    ignore = "\n".join(
        f"signal.signal(signal.{name}, signal.SIG_IGN)" for name in ignored
    )
    runner, recorder = make_runner(
        "import signal\nimport time\n"
        + ignore
        + "\nprint('ready', flush=True)\nwhile True:\n    time.sleep(0.02)\n",
        interrupt_grace_seconds=0.3,
        terminate_grace_seconds=0.3,
    )

    record = runner.start(project / "configs" / "galaxy.yaml", "fast")
    recorder.wait_line(record["id"], "ready")

    assert runner.cancel() is True
    final = recorder.wait_final(record["id"])

    assert final["exit_code"] == expected
    assert final["cancelled"] is True
    assert _group_gone(record["pgid"])


def test_escalation_stops_a_grandchild_left_in_the_group(make_runner, project):
    runner, recorder = make_runner(
        """
        import subprocess
        import sys
        import time

        child = subprocess.Popen(
            [sys.executable, "-c", "import time\\nwhile True: time.sleep(0.02)"]
        )
        print(f"grandchild {child.pid}", flush=True)

        try:
            while True:
                time.sleep(0.02)
        except KeyboardInterrupt:
            sys.exit(0)
        """,
        interrupt_grace_seconds=0.5,
        terminate_grace_seconds=0.5,
    )

    record = runner.start(project / "configs" / "galaxy.yaml", "fast")
    recorder.wait_for(
        lambda messages: any(
            line.startswith("grandchild ")
            for line in recorder.lines(record["id"], messages)
        ),
        "the grandchild",
    )
    line = next(
        line for line in recorder.lines(record["id"]) if line.startswith("grandchild")
    )
    grandchild = int(line.split()[1])

    assert os.getpgid(grandchild) == record["pgid"]
    assert runner.cancel() is True
    final = recorder.wait_final(record["id"])

    assert final["exit_code"] == 0
    assert final["cancelled"] is True
    assert _group_gone(record["pgid"])


def test_shutdown_cancels_and_releases_the_lock(make_runner, project):
    runner, recorder = make_runner(WAITING_CHILD)

    record = runner.start(project / "configs" / "galaxy.yaml", "fast")
    recorder.wait_line(record["id"], "ready")
    runner.shutdown()

    assert runner.busy() is False
    assert not runner.lock_path.exists()
    final = recorder.wait_final(record["id"])
    assert final["cancelled"] is True
    assert final["exit_code"] == 1
    assert _group_gone(record["pgid"])
    assert runner.cancel() is False


# The real command line ---------------------------------------------------------------


class CommandLineRunner(jobs.JobRunner):
    """The real command, with the environment checked once for the module."""

    poll_seconds = 0.02

    def __init__(self, project, publish, environment, extra=()):
        super().__init__(project, os.environ, publish)
        self.environment = environment
        self.extra = list(extra)

    def _verified_environment(self) -> dict[str, str]:
        return dict(self.environment)

    def _command(self, config: Path, mode: str) -> list[str]:
        return super()._command(config, mode) + self.extra


@pytest.mark.parametrize(
    ("extra", "code", "message"),
    [
        ((), 1, "baymorph: error: Unsupported top-level configuration sections"),
        (("--no-such-option",), 2, "unrecognized arguments: --no-such-option"),
    ],
)
def test_real_command_line_as_the_child(verified, tmp_path, extra, code, message):
    _, environment = verified
    project = tmp_path / "project"
    (project / "configs").mkdir(parents=True)
    config = project / "configs" / "galaxy.yaml"
    config.write_text(
        EXAMPLE_CONFIG.read_text(encoding="utf-8") + "\nunknown_section: {}\n",
        encoding="utf-8",
    )
    recorder = Recorder()
    runner = CommandLineRunner(project, recorder, environment, extra)
    recorder.runner = runner

    try:
        record = runner.start(config, "fast")
        final = recorder.wait_final(record["id"])
    finally:
        runner.shutdown()

    assert record["command"][:5] == [sys.executable, "-P", "-m", "baymorph.cli", "run"]
    assert record["command"][5:8] == [str(config.resolve()), "--mode", "fast"]
    assert final["exit_code"] == code
    assert any(message in line for line in recorder.lines(record["id"]))
    assert not (project / "runs").exists()
    _assert_group_gone(record["pgid"])
