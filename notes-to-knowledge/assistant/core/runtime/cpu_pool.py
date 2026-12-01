"""Shared process pool for CPU work (PDF analysis, rendering, local OCR checks).

One ProcessPoolExecutor per process, created on first use, in "spawn" mode everywhere (the Windows default,
so Linux behaves the same). Rules for functions run in it:
- defined at module level in an importable module (never in __main__ or a Streamlit script);
- everything they need passed as arguments (paths, settings values), not read from parent state.

Spawned children never re-run the parent's __main__: plain spawn makes every child re-import the main
script as __mp_main__, and Streamlit runs the page script as __main__, so each child would re-run the whole
page (and start its own pool). While a child is being started, __main__ is swapped for an empty module, so
the child only imports the module of the function it runs.
"""

import atexit
import logging
import multiprocessing.context
import os
import sys
import threading
import time
import types
from concurrent.futures import ProcessPoolExecutor

from assistant.core.config import get_settings
from assistant.core.runtime import metrics

log = logging.getLogger(__name__)

_pool: ProcessPoolExecutor | None = None
_lock = threading.Lock()
_start_lock = threading.Lock()
_EMPTY_MAIN = types.ModuleType("__main__")   # no __file__, no __spec__: spawn leaves the child's main alone


class _NoMainSpawnProcess(multiprocessing.context.SpawnProcess):
    def start(self) -> None:
        with _start_lock:
            main = sys.modules.get("__main__")
            sys.modules["__main__"] = _EMPTY_MAIN
            try:
                super().start()          # the spawn preparation data is computed here
            finally:
                if main is not None:
                    sys.modules["__main__"] = main


class _NoMainSpawnContext(multiprocessing.context.SpawnContext):
    Process = _NoMainSpawnProcess


def get_pool() -> ProcessPoolExecutor:
    global _pool
    with _lock:
        if _pool is not None and getattr(_pool, "_broken", False):   # a child crashed: start a fresh pool
            log.warning("CPU pool was broken; starting a new one")
            _pool.shutdown(wait=False, cancel_futures=True)
            _pool = None
        if _pool is None:
            workers = int(get_settings().section("cpu_pool").get("max_workers", 2))
            t0 = time.perf_counter()
            _pool = ProcessPoolExecutor(max_workers=workers, mp_context=_NoMainSpawnContext())
            _pool.submit(os.getpid).result()   # the children start on the first submit: time it once
            ms = int((time.perf_counter() - t0) * 1000)
            metrics.record("cpu_pool.start", duration_ms=ms)
            log.info("CPU pool started with %d processes in %d ms", workers, ms)
        return _pool


def shutdown() -> None:
    global _pool
    with _lock:
        if _pool is not None:
            _pool.shutdown(wait=True, cancel_futures=True)
            _pool = None


atexit.register(shutdown)
