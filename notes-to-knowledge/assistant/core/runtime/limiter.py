"""Rate limits (requests/min + calls in flight) with a budget split between processes.

Two levels:
- a GLOBAL limiter shared by every role, because the NVIDIA account has one total limit (`limits.global_rpm`);
- one limiter per model role (`models.<role>.rpm`, `max_in_flight`).

The worker gets `rpm × background_share`. The Streamlit UI gets the rest **only while an ingestion is running**
(an `ingest_file` job `running` with a fresh heartbeat, i.e. a live worker is using its share); otherwise the UI
gets `limits.ui_share_idle` (the whole budget by default). The UI checks this at most every `limits.ingest_check_s`
seconds and rebuilds its limiters when it changes (P1-T22). Each process calls configure() once at startup.
Phase 8 replaces this with a limiter shared through Redis.
"""

import asyncio
import time
from contextlib import asynccontextmanager
from typing import AsyncIterator

from aiolimiter import AsyncLimiter

from assistant.core.config import get_settings

DEFAULT_GLOBAL_RPM = 32.0
DEFAULT_BACKGROUND_SHARE = 0.8

_process = "ui"
# Keyed by (role, id(loop)): asyncio primitives belong to the loop they were created on.
_limiters: dict[tuple[str, int], tuple[AsyncLimiter, asyncio.Semaphore]] = {}
# Keyed by id(loop): one global limiter per event loop, shared by all roles.
_global_limiters: dict[int, AsyncLimiter] = {}
# UI process: is an ingestion running? (checked at most every limits.ingest_check_s)
_ingesting: bool | None = None
_checked_at = 0.0


def configure(process: str) -> None:
    global _process
    if process not in ("worker", "ui"):
        raise ValueError("process must be 'worker' or 'ui'")
    _process = process
    reset()


def reset() -> None:
    """Drop every limiter; they are re-created lazily with the current settings."""
    global _ingesting, _checked_at
    _limiters.clear()
    _global_limiters.clear()
    _ingesting, _checked_at = None, 0.0


def ingestion_running() -> bool:
    """An ingest_file job is running in a live worker (heartbeat newer than worker.stale_after_s). A document left
    `queued` with no worker does not count."""
    from datetime import datetime, timedelta, timezone

    from assistant.core.db import connect

    stale = float(get_settings().section("worker").get("stale_after_s", 120))
    since = (datetime.now(timezone.utc) - timedelta(seconds=stale)).isoformat()
    row = connect().execute("SELECT 1 FROM jobs WHERE type='ingest_file' AND status='running' AND heartbeat_at >= ? "
                            "LIMIT 1", (since,)).fetchone()
    return row is not None


def _refresh() -> None:
    """UI process: re-check the ingestion state at most every limits.ingest_check_s; rebuild the limiters when it
    changed (the budget depends on it)."""
    global _ingesting, _checked_at
    if _process != "ui":
        return
    every = float(get_settings().section("limits").get("ingest_check_s", 5))
    if _ingesting is not None and time.monotonic() - _checked_at < every:
        return
    _checked_at = time.monotonic()
    now_ingesting = ingestion_running()
    if now_ingesting != _ingesting:
        _limiters.clear()
        _global_limiters.clear()
        _ingesting = now_ingesting


def ui_share() -> float:
    """Share of the budget of the UI process right now."""
    limits = get_settings().section("limits")
    if _ingesting:
        return 1 - float(limits.get("background_share", DEFAULT_BACKGROUND_SHARE))
    return float(limits.get("ui_share_idle", 1.0))


def _share() -> float:
    if _process == "worker":
        return float(get_settings().section("limits").get("background_share", DEFAULT_BACKGROUND_SHARE))
    return ui_share()


def budget_rpm(role: str) -> float:
    return max(1.0, get_settings().model(role).rpm * _share())


def global_budget_rpm() -> float:
    total = get_settings().section("limits").get("global_rpm", DEFAULT_GLOBAL_RPM)
    return max(1.0, total * _share())


def _bucket(burst_cap: int, rpm: float) -> AsyncLimiter:
    # Spread requests evenly: a bucket of `burst` requests refilled at the rpm budget,
    # instead of allowing the whole minute's budget in one burst.
    burst = max(1, min(burst_cap, int(rpm)))
    return AsyncLimiter(burst, 60 * burst / rpm)


def _get(role: str) -> tuple[AsyncLimiter, asyncio.Semaphore]:
    key = (role, id(asyncio.get_running_loop()))
    if key not in _limiters:
        cfg = get_settings().model(role)
        _limiters[key] = (_bucket(cfg.max_in_flight, budget_rpm(role)), asyncio.Semaphore(cfg.max_in_flight))
    return _limiters[key]


def _get_global() -> AsyncLimiter:
    key = id(asyncio.get_running_loop())
    if key not in _global_limiters:
        # Burst = the largest max_in_flight of any role, capped at the rpm budget.
        burst_cap = max((m.max_in_flight for m in get_settings().models.values()), default=1)
        _global_limiters[key] = _bucket(burst_cap, global_budget_rpm())
    return _global_limiters[key]


@asynccontextmanager
async def slot(role: str) -> AsyncIterator[None]:
    """`async with limiter.slot("chat"):` waits for a free request slot for that model role.

    Order: the role's in-flight semaphore first (so no global token is wasted while waiting for it),
    then the global rate limiter, then the role's rate limiter.
    """
    _refresh()
    rate, in_flight = _get(role)
    async with in_flight:
        await _get_global().acquire()
        await rate.acquire()
        yield
