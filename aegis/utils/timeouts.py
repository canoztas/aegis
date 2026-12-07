"""Wall-clock timeout guard for slow detectors.

The scan worker is single-threaded and the scan path has no per-model timeout, so
a hung symbolic tool (Joern CPG build, CodeQL DB build) or a stuck LLM call would
block every queued scan. This wraps a synchronous call with a wall-clock deadline
and abandons the wait on expiry so the scan can proceed.

Python cannot forcibly kill a thread, so the underlying work may linger briefly;
detectors that shell out MUST also pass ``timeout=`` to ``subprocess.run`` so the
lingering worker actually terminates. This guard bounds the *scan's* wait, not the
subprocess itself.
"""

from __future__ import annotations

import concurrent.futures
from typing import Any, Callable


class DetectorTimeout(Exception):
    """Raised when a guarded detector call exceeds its wall-clock deadline."""


def run_with_timeout(fn: Callable[..., Any], timeout: float, *args, **kwargs) -> Any:
    """Run ``fn(*args, **kwargs)`` but give up after ``timeout`` seconds.

    A non-positive ``timeout`` disables the guard (runs inline). On expiry raises
    :class:`DetectorTimeout`; the worker thread is detached (``shutdown(wait=False)``)
    rather than joined so a hung call does not stall the caller.
    """
    if not timeout or timeout <= 0:
        return fn(*args, **kwargs)

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(fn, *args, **kwargs)
    try:
        return future.result(timeout=timeout)
    except concurrent.futures.TimeoutError as exc:
        raise DetectorTimeout(f"detector exceeded {timeout}s") from exc
    finally:
        # Do not block on a possibly-hung worker thread.
        executor.shutdown(wait=False)
