"""Bounded persistent CPU workers; a native-call timeout replaces only that worker."""
from __future__ import annotations

import multiprocessing as mp
from multiprocessing.connection import wait
import os
import signal
import time
import traceback


def _worker(fn, pipe, parent_pid):
    # A killed launcher must not leave CPU workers running indefinitely on Linux.
    try:
        import ctypes
        ctypes.CDLL(None).prctl(1, signal.SIGTERM)
        if os.getppid() != parent_pid:
            return
    except (AttributeError, OSError):
        pass
    try:
        while True:
            task = pipe.recv()
            if task is None:
                return
            try:
                result = {"ok": True, "value": fn(task)}
            except Exception as exc:
                result = {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                          "traceback": traceback.format_exc()[-3000:]}
            pipe.send(result)
    except (EOFError, BrokenPipeError):
        return


def _stop(process, pipe):
    pipe.close()
    if process.is_alive():
        process.terminate()
    process.join(timeout=2)
    if process.is_alive():
        process.kill()
        process.join(timeout=2)


def bounded_map(fn, tasks, *, workers, timeout):
    """Yield (index, outcome); timeout is a hard wall-clock limit per task."""
    if workers <= 0 or timeout <= 0:
        raise ValueError("workers and task timeout must be positive")
    ctx = mp.get_context("spawn")
    todo = iter(enumerate(tasks))
    active = {}

    def start():
        parent, child = ctx.Pipe()
        p = ctx.Process(target=_worker, args=(fn, child, os.getpid()))
        p.start()
        child.close()
        return p, parent

    def assign(p, pipe):
        try:
            index, task = next(todo)
        except StopIteration:
            _stop(p, pipe)
            return
        pipe.send(task)
        active[pipe] = (p, index, time.monotonic())

    try:
        for _ in range(min(workers, len(tasks))):
            assign(*start())
        while active:
            ready = wait(list(active), timeout=min(0.5, timeout))
            for pipe in list(active):
                p, index, started = active[pipe]
                expired = time.monotonic() - started >= timeout
                if pipe not in ready and p.is_alive() and not expired:
                    continue
                del active[pipe]
                try:
                    if pipe in ready:
                        result = pipe.recv()
                    else:
                        result = {"ok": False, "error": "task_timeout" if expired else "worker_exit",
                                  "wall_seconds": time.monotonic() - started}
                except (EOFError, OSError):
                    result = {"ok": False, "error": f"worker_exit:{p.exitcode}"}
                if p.is_alive() and not expired and result.get("error", "").split(":")[0] != "worker_exit":
                    assign(p, pipe)
                else:
                    _stop(p, pipe)
                    assign(*start())
                # Keep every live worker in active even if the caller raises or
                # closes this generator while processing a yielded result.
                yield index, result
    finally:
        for pipe, (p, _, _) in active.items():
            _stop(p, pipe)

