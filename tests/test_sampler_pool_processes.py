"""The worker processes of a fit: their threads, and the death of one of them.

Every case runs in a Python process of its own with a time limit, because what
it guards against is a pool that waits for ever, and without the environment
variables that set the number of threads, as in the shell of a user.
"""

from __future__ import annotations

import gc
import os
import signal
import subprocess
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest

import baymorph
from baymorph.fitting import execution

# The import of the package takes most of the time of a case.
TIME_LIMIT = 60.0

HEADER = """
import os, signal, time
import multiprocess
import numpy as np
from baymorph.fitting.execution import sampler_pool
"""

# The parent uses several threads for a large matrix, as the preparation of an
# image does, and each worker then factorizes one as large as those of a climb.
LARGE_ARRAYS = """
def factorize(rows):
    matrix = np.random.default_rng(rows).normal(size=(rows, 17))
    return float(np.abs(np.linalg.qr(matrix)[1]).sum())

matrix = np.random.default_rng(0).normal(size=(1500, 1500))
np.linalg.cholesky(matrix @ matrix.T + 1500.0 * np.eye(1500))

with sampler_pool(2, **OPTIONS) as pool:
    found = pool.map(factorize, [26000, 26001], chunksize=1)

np.testing.assert_allclose(found, [factorize(26000), factorize(26001)], rtol=1e-9)
print("both factorized")
"""

# One worker has a task and the other waits for one, holding a lock of the pool.
DEAD_WORKER = """
def kill_and_wait(victims):
    others = [pid for pid in victims if pid != os.getpid()]
    os.kill(os.getpid() if VICTIM == "busy" else others[0], signal.SIGKILL)
    time.sleep(1000.0)

started = time.monotonic()

try:
    with sampler_pool(2) as pool:
        assert pool.map(abs, [-1, 2]) == [1, 2]
        pool.map(kill_and_wait, [[worker.pid for worker in pool._pool]])
except RuntimeError as error:
    assert "A worker process of the fit died (Killed" in str(error)
    assert "fewer processes" in str(error)
    assert multiprocess.active_children() == []
    assert time.monotonic() - started < 20.0
    print("stopped with an error")
"""


def _run_alone(code: str) -> str:
    """Run code in its own session without thread variables; return its output."""
    environment = {
        name: value
        for name, value in os.environ.items()
        if name not in execution._THREAD_ENVIRONMENT
    }
    environment["PYTHONPATH"] = str(Path(baymorph.__file__).resolve().parents[1])

    process = subprocess.Popen(
        [sys.executable, "-c", HEADER + code],
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )

    try:
        output, _ = process.communicate(timeout=TIME_LIMIT)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        output, _ = process.communicate()
        pytest.fail(f"Not ended after {TIME_LIMIT:.0f} s. Output: {output}")

    assert process.returncode == 0, output

    return output


@pytest.mark.parametrize(
    "options",
    ["{}", "{'initializer': factorize, 'initargs': (26002,)}"],
    ids=["plain", "initializer"],
)
def test_workers_factorize_large_arrays_after_a_parent_that_used_threads(
    options: str,
) -> None:
    """A worker of a parent that used several threads must not crash on a Mac.

    The fast mode and Nautilus open the pool with an initializer, the others without.
    """
    assert "both factorized" in _run_alone(LARGE_ARRAYS.replace("OPTIONS", options))


@pytest.mark.parametrize("victim", ["busy", "idle"])
def test_a_worker_that_is_killed_stops_the_pool_with_an_error(victim: str) -> None:
    """The caller gets an error in a few seconds, and no process is left."""
    output = _run_alone(f"VICTIM = {victim!r}\n{DEAD_WORKER}")

    assert "stopped with an error" in output


@pytest.mark.parametrize("fails", [False, True])
def test_a_finished_pool_is_let_go(fails: bool) -> None:
    """Its open files and its problem do not wait for the garbage collector."""
    gc.disable()

    try:
        try:
            with execution.sampler_pool(2) as pool:
                assert pool.map(abs, [-1]) == [1]

                if fails:
                    raise ValueError
        except ValueError:
            pass

        kept = weakref.ref(pool)
        del pool

        assert kept() is None
    finally:
        gc.enable()


@pytest.mark.skipif(sys.platform != "darwin", reason="Accelerate is only on a Mac.")
@pytest.mark.parametrize("processes", [1, 2])
def test_the_caller_uses_one_accelerate_thread_only_inside_the_pool(
    processes: int,
) -> None:
    """The threads that the caller had are given back when the pool ends."""
    library = execution._accelerate()
    assert library is not None

    before = library.BLASGetThreading()
    library.BLASSetThreading(0)

    try:
        with execution.sampler_pool(processes):
            assert library.BLASGetThreading() == 1

        assert library.BLASGetThreading() == 0
    finally:
        library.BLASSetThreading(before)


@pytest.mark.parametrize(("variable", "warned"), [(None, True), ("1", False)])
def test_a_mac_without_the_call_says_what_to_export(
    monkeypatch: pytest.MonkeyPatch,
    recwarn: pytest.WarningsRecorder,
    variable: str | None,
    warned: bool,
) -> None:
    """Before macOS 15 only the shell can keep Accelerate on one thread."""
    monkeypatch.setattr(execution, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(execution, "_accelerate", lambda: None)

    if variable is None:
        monkeypatch.delenv("VECLIB_MAXIMUM_THREADS", raising=False)
    else:
        monkeypatch.setenv("VECLIB_MAXIMUM_THREADS", variable)

    with execution.sampler_pool(2) as pool:
        assert pool.map(abs, [-1]) == [1]

    messages = [str(entry.message) for entry in recwarn]
    assert any("export VECLIB_MAXIMUM_THREADS=1" in m for m in messages) is warned
