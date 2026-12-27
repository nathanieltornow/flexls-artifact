"""Bounded pool of compile subprocesses with a hard timeout and a memory cap.

Each task runs in its own process group, so:

* memory is reclaimed when it exits (no leak across a long batch),
* it is killed — whole process tree — if it exceeds the wall-clock `timeout`,
  which is the real backstop for solvers that ignore the soft in-process alarm
  (e.g. a SAT call stuck in C), and
* its address space is capped to `mem_gb`, so one pathological circuit raises
  MemoryError instead of taking down the host.

Peak host memory is bounded by `jobs * mem_gb` — size `jobs` to the box. (RLIMIT_AS
caps *virtual* memory, which can exceed RSS for numpy/qiskit; set `mem_gb` generously
and treat bounded `jobs` as the primary control. For a hard RSS ceiling, run the whole
batch under a cgroup, e.g. `systemd-run --scope -p MemoryMax=200G ...`.)
"""

from __future__ import annotations

import atexit
import os
import resource
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

# Live child process-group leaders, so an external SIGINT/SIGTERM/SIGHUP (e.g.
# `tmux kill-session`) reaps the whole tree instead of orphaning workers — each
# child runs in its own session (`start_new_session`), so killing the coordinator
# alone would otherwise leave them running.
_ACTIVE: set[int] = set()
_LOCK = threading.Lock()


def _kill_active() -> None:
    with _LOCK:
        pids = list(_ACTIVE)
    for pid in pids:
        try:
            os.killpg(os.getpgid(pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def _limits(mem_gb: float | None) -> Callable[[], None] | None:
    if not mem_gb or not hasattr(resource, "RLIMIT_AS"):
        return None

    def apply() -> None:
        nbytes = int(mem_gb * 1024**3)
        try:
            resource.setrlimit(resource.RLIMIT_AS, (nbytes, nbytes))
        except (ValueError, OSError):
            pass

    return apply


def _run_one(cmd: Sequence[str], timeout: int, mem_gb: float | None) -> dict[str, Any]:
    t0 = time.perf_counter()
    proc = subprocess.Popen(  # noqa: S603
        list(cmd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,  # own process group, so we can kill the whole tree
        preexec_fn=_limits(mem_gb),
    )
    with _LOCK:
        _ACTIVE.add(proc.pid)
    try:
        out, err = proc.communicate(timeout=timeout)
        return {"rc": proc.returncode, "out": out.strip(), "err": err.strip(),
                "secs": time.perf_counter() - t0, "timed_out": False}
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.communicate()
        return {"rc": -1, "out": "", "err": f"hard timeout after {timeout}s",
                "secs": time.perf_counter() - t0, "timed_out": True}
    finally:
        with _LOCK:
            _ACTIVE.discard(proc.pid)


def run_pool(
    tasks: Sequence[tuple[Any, Sequence[str]]],
    *,
    jobs: int,
    timeout: int,
    mem_gb: float | None,
    on_done: Callable[[int, int, Any, dict[str, Any]], None] | None = None,
) -> dict[Any, dict[str, Any]]:
    """Run `(key, cmd)` tasks at most `jobs` at a time; return `{key: result}`."""
    atexit.register(_kill_active)

    def _on_signal(signum, _frame):
        _kill_active()
        raise SystemExit(128 + signum)

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        try:
            signal.signal(sig, _on_signal)
        except ValueError:
            pass  # not in the main thread

    results: dict[Any, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        futures = {pool.submit(_run_one, cmd, timeout, mem_gb): key for key, cmd in tasks}
        for i, fut in enumerate(as_completed(futures), 1):
            key = futures[fut]
            results[key] = fut.result()
            if on_done is not None:
                on_done(i, len(tasks), key, results[key])
    return results
