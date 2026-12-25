"""Backend-neutral sampler execution configuration."""

from __future__ import annotations

import ctypes
import os
import signal
import sys
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Any


_AUTO_PROCESS_LIMIT = 10
_AUTO_RESERVED_CPUS = 2
_WORKER_THREAD_LIMITER = None
_WORKER_CHECK_SECONDS = 1.0
_ACCELERATE = "/System/Library/Frameworks/Accelerate.framework/Accelerate"

_THREAD_ENVIRONMENT = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


@dataclass(frozen=True)
class SamplerExecution:
    """Resolved computational execution settings for one sampler run."""

    requested_processes: str | int
    processes: int
    progress: bool

    def as_dict(self) -> dict[str, Any]:
        """Return execution settings suitable for provenance."""
        return {
            "requested_processes": self.requested_processes,
            "processes": self.processes,
            "progress": self.progress,
        }


def available_cpu_count() -> int:
    """Return the CPU count visible to the current Python process."""
    count = os.cpu_count()

    if count is None:
        return 1

    return max(
        1,
        int(count),
    )


def resolve_process_count(
    value: str | int,
) -> int:
    """Resolve one user-facing process-count specification."""
    if isinstance(
        value,
        bool,
    ):
        raise TypeError(
            "Sampler process count must be 'auto' or a positive integer."
        )

    if isinstance(
        value,
        int,
    ):
        if value < 1:
            raise ValueError(
                "Sampler process count must be at least 1."
            )

        return value

    normalized = str(
        value
    ).strip().lower()

    if normalized != "auto":
        raise ValueError(
            "Sampler process count must be 'auto' or a positive integer."
        )

    available = available_cpu_count()

    if available <= _AUTO_RESERVED_CPUS:
        return available

    return min(
        _AUTO_PROCESS_LIMIT,
        available - _AUTO_RESERVED_CPUS,
    )


def resolve_sampler_execution(
    config: Mapping[str, Any] | None = None,
) -> SamplerExecution:
    """Validate and resolve backend-neutral sampler execution settings."""
    raw = (
        {}
        if config is None
        else dict(config)
    )

    unknown = sorted(
        set(raw)
        - {
            "processes",
            "progress",
        }
    )

    if unknown:
        names = ", ".join(
            unknown
        )
        raise ValueError(
            "Unknown sampler execution option(s): "
            f"{names}."
        )

    requested_processes = raw.get(
        "processes",
        "auto",
    )

    progress = raw.get(
        "progress",
        True,
    )

    if not isinstance(
        progress,
        bool,
    ):
        raise TypeError(
            "Sampler execution progress must be a boolean."
        )

    return SamplerExecution(
        requested_processes=requested_processes,
        processes=resolve_process_count(
            requested_processes
        ),
        progress=progress,
    )


def _accelerate() -> Any | None:
    """Return Apple's Accelerate library if a call sets its threads, or None.

    ``BLASSetThreading`` exists from macOS 15 and holds for the calling thread.
    NumPy and SciPy, as pip installs them on a recent Mac, use Accelerate, which
    threadpoolctl does not know, and a worker sets its environment variable too late.
    """
    if sys.platform != "darwin":
        return None

    library = ctypes.CDLL(_ACCELERATE)

    return library if hasattr(library, "BLASSetThreading") else None


@contextmanager
def _one_accelerate_thread() -> Iterator[None]:
    """Keep the linear algebra of the calling thread on one thread on a Mac."""
    library = _accelerate()

    if library is None:
        yield
        return

    before = library.BLASGetThreading()
    library.BLASSetThreading(1)

    try:
        yield
    finally:
        library.BLASSetThreading(before)


def _configure_worker_threads() -> None:
    """Restrict numerical-library threading inside one worker process."""
    global _WORKER_THREAD_LIMITER

    # First of all: a process forked from one that has used several threads of
    # Accelerate crashes as soon as it uses several threads itself.
    library = _accelerate()

    if library is not None:
        library.BLASSetThreading(1)

    for name in _THREAD_ENVIRONMENT:
        os.environ[name] = "1"

    from threadpoolctl import threadpool_limits

    _WORKER_THREAD_LIMITER = threadpool_limits(
        limits=1
    )


def _configure_sampler_worker(
    initializer: Callable[..., None],
    initargs: tuple[Any, ...],
) -> None:
    """Configure worker threads and run a sampler-specific initializer."""
    _configure_worker_threads()
    initializer(*initargs)


def _map_or_raise(
    pool: Any,
    workers: Sequence[Any],
    function: Callable[..., Any],
    iterable: Iterable[Any],
    chunksize: int | None = None,
) -> list[Any]:
    """Run ``pool.map``, and raise if one of the workers has died.

    The pool replaces a dead worker but not its task, and would wait for ever.
    """
    result = pool.map_async(function, iterable, chunksize)

    while not result.ready():
        for worker in workers:
            code = worker.exitcode

            if code is not None:
                how = f"exit code {code}" if code >= 0 else signal.strsignal(-code)
                raise RuntimeError(
                    f"A worker process of the fit died ({how}), and the fit was "
                    "stopped. If the memory ran out, try again with fewer processes: "
                    "fit.fast.execution.processes in the fast mode, "
                    "fit.sampler.execution.processes in the evidence mode."
                )

        result.wait(_WORKER_CHECK_SECONDS)

    return result.get()


def _stop_pool(pool: Any, workers: Sequence[Any], stop: Callable[[], None]) -> None:
    """Stop a pool with ``stop``, or kill its workers if one of them has died.

    A dead worker may hold a lock of the pool, for which ``close`` and
    ``terminate`` would wait for ever.
    """
    if all(worker.exitcode is None for worker in workers):
        stop()
        pool.join()
        return

    pool._terminate.cancel()

    for part in (
        pool,
        pool._worker_handler,
        pool._task_handler,
        pool._result_handler,
    ):
        part._state = "TERMINATE"

    # No worker is replaced once this thread has ended.
    pool._change_notifier.put(None)
    pool._worker_handler.join()

    for worker in pool._pool:
        worker.kill()
        worker.join()


@contextmanager
def sampler_pool(
    processes: int,
    *,
    initializer: Callable[..., None] | None = None,
    initargs: tuple[Any, ...] = (),
) -> Iterator[Any | None]:
    """Provide one cleanly managed local sampler process pool.

    The linear algebra of every worker, and on a Mac that of the caller too, runs
    on one thread. ``map`` raises ``RuntimeError`` if a worker dies.
    """
    processes = resolve_process_count(
        processes
    )

    if initializer is None and initargs:
        raise ValueError(
            "sampler_pool initargs require an initializer."
        )

    if initializer is not None and not callable(initializer):
        raise TypeError(
            "sampler_pool initializer must be callable."
        )

    if processes == 1:
        with _one_accelerate_thread():
            yield None

        return

    try:
        import multiprocess as mp
    except ImportError as exc:
        raise ImportError(
            "Parallel BayMorph inference requires the multiprocess package."
        ) from exc

    if (
        sys.platform == "darwin"
        and _accelerate() is None
        and os.environ.get("VECLIB_MAXIMUM_THREADS") != "1"
    ):
        warnings.warn(
            "Before macOS 15 a fit with several processes can stop with an error, "
            "because its worker processes crash. Run "
            "'export VECLIB_MAXIMUM_THREADS=1' in the terminal before starting "
            "Python.",
            RuntimeWarning,
            stacklevel=3,
        )

    if initializer is None:
        pool = mp.Pool(
            processes=processes,
            initializer=_configure_worker_threads,
        )
    else:
        pool = mp.Pool(
            processes=processes,
            initializer=_configure_sampler_worker,
            initargs=(
                initializer,
                tuple(initargs),
            ),
        )

    workers = tuple(pool._pool)
    pool.map = partial(_map_or_raise, pool, workers)

    try:
        with _one_accelerate_thread():
            yield pool
    except BaseException:
        _stop_pool(pool, workers, pool.terminate)
        raise
    else:
        _stop_pool(pool, workers, pool.close)
    finally:
        # This attribute refers to the pool, which would keep its open files and
        # the problem of the fit until the garbage collector runs.
        del pool.map


__all__ = [
    "SamplerExecution",
    "available_cpu_count",
    "resolve_process_count",
    "resolve_sampler_execution",
    "sampler_pool",
]
