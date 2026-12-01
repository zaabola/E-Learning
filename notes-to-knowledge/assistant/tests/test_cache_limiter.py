import asyncio
import time

from assistant.core.config import get_settings
from assistant.core.runtime import limiter, metrics
from assistant.core.runtime.cache import SqliteCallCache, cached_call, make_key


def test_cache_round_trip_with_french_text():
    cache = SqliteCallCache()
    key = make_key("llm", "m", "v1", {"q": "Qu'est-ce que la photosynthèse ? « œ »"})
    assert cache.get(key) is None
    cache.set(key, {"a": "énergie lumineuse"}, kind="llm", model="m", version="v1")
    assert cache.get(key) == {"a": "énergie lumineuse"}


def test_version_changes_the_key():
    assert make_key("llm", "m", "v1", "x") != make_key("llm", "m", "v2", "x")
    assert make_key("llm", "m", "v1", {"a": 1, "b": 2}) == make_key("llm", "m", "v1", {"b": 2, "a": 1})


async def test_cached_call_runs_once():
    calls = 0

    async def fn():
        nonlocal calls
        calls += 1
        return [1, 2, 3]

    assert await cached_call("test", "m", "v1", "p", fn) == [1, 2, 3]
    assert await cached_call("test", "m", "v1", "p", fn) == [1, 2, 3]
    assert calls == 1
    stages = {r["stage"]: r for r in metrics.summary()}
    assert stages["test"]["cache_hit_%"] == 50.0


def _lift_global_limit(monkeypatch):
    """Tests of the per-role limiter must not be slowed down by the global limiter."""
    monkeypatch.setitem(get_settings().section("limits"), "global_rpm", 60000)


async def test_limiter_bounds_calls_in_flight(monkeypatch):
    _lift_global_limit(monkeypatch)
    cfg = get_settings().model("fast")
    monkeypatch.setattr(cfg, "max_in_flight", 2)
    monkeypatch.setattr(cfg, "rpm", 6000)
    limiter.configure("worker")
    current = peak = 0

    async def call():
        nonlocal current, peak
        async with limiter.slot("fast"):
            current += 1
            peak = max(peak, current)
            await asyncio.sleep(0.02)
            current -= 1

    await asyncio.gather(*(call() for _ in range(10)))
    assert peak == 2


async def test_limiter_respects_rpm(monkeypatch):
    _lift_global_limit(monkeypatch)
    cfg = get_settings().model("fast")
    monkeypatch.setattr(cfg, "max_in_flight", 1)
    monkeypatch.setattr(cfg, "rpm", 600)  # worker budget 480/min = one call every 0.125 s
    limiter.configure("worker")
    t0 = time.perf_counter()
    for _ in range(5):
        async with limiter.slot("fast"):
            pass
    assert time.perf_counter() - t0 >= 0.4


def _ingest_job(status: str = "running", heartbeat_age_s: float = 0) -> str:
    from datetime import datetime, timedelta, timezone

    from assistant.core.db import connect
    from assistant.core.runtime.queue import get_queue

    job_id = get_queue().enqueue("ingest_file", {"doc_id": "d"})
    beat = (datetime.now(timezone.utc) - timedelta(seconds=heartbeat_age_s)).isoformat()
    connect().execute("UPDATE jobs SET status=?, heartbeat_at=? WHERE id=?", (status, beat, job_id))
    return job_id


def _ui_now() -> None:
    limiter.configure("ui")
    limiter._refresh()


def test_budget_split_between_worker_and_ui():
    """P1-T22: the UI gets the whole budget, except while an ingestion runs (then 1 - background_share)."""
    rpm = get_settings().model("chat").rpm
    share = get_settings().section("limits")["background_share"]
    limiter.configure("worker")
    assert limiter.budget_rpm("chat") == rpm * share
    _ui_now()
    assert limiter.budget_rpm("chat") == rpm * 1.0                       # no ingestion: limits.ui_share_idle
    _ingest_job()
    _ui_now()
    assert abs(limiter.budget_rpm("chat") - rpm * (1 - share)) < 1e-9   # ingestion running: shared
    limiter.configure("worker")
    assert limiter.budget_rpm("chat") == rpm * share                     # the worker never changes


def test_ui_ignores_queued_jobs_and_dead_workers():
    _ingest_job(status="queued")
    _ingest_job(status="running", heartbeat_age_s=600)                  # its worker died long ago
    _ui_now()
    assert limiter.ui_share() == 1.0 and not limiter.ingestion_running()


async def test_ui_limiters_rebuilt_when_an_ingestion_starts(monkeypatch):
    monkeypatch.setitem(get_settings().section("limits"), "ingest_check_s", 0)
    limiter.configure("ui")
    async with limiter.slot("chat"):
        pass
    before = limiter._get("chat")[0]
    assert before.max_rate == min(get_settings().model("chat").max_in_flight, int(get_settings().model("chat").rpm))
    _ingest_job()
    async with limiter.slot("chat"):
        pass
    assert limiter._get("chat")[0] is not before and limiter.ui_share() < 1.0


async def test_ui_rechecks_at_most_every_ingest_check_s(monkeypatch):
    monkeypatch.setitem(get_settings().section("limits"), "ingest_check_s", 3600)
    limiter.configure("ui")
    async with limiter.slot("chat"):
        pass
    _ingest_job()                                                       # not seen before the next check
    async with limiter.slot("chat"):
        pass
    assert limiter.ui_share() == 1.0


async def test_global_limiter_is_shared_between_roles(monkeypatch):
    # Global budget: 60 rpm × share 1.0 = 1 call/s, burst 2 (largest max_in_flight).
    # Each role alone would allow 6000 rpm, so only the global limiter can slow the calls down.
    limits = get_settings().section("limits")
    monkeypatch.setitem(limits, "global_rpm", 60)
    monkeypatch.setitem(limits, "background_share", 1.0)
    for m in get_settings().models.values():
        monkeypatch.setattr(m, "max_in_flight", 2)
        monkeypatch.setattr(m, "rpm", 6000)
    limiter.configure("worker")
    assert limiter.global_budget_rpm() == 60

    starts: list[float] = []
    t0 = time.perf_counter()

    async def call(role: str):
        async with limiter.slot(role):
            starts.append(time.perf_counter() - t0)

    # 2 chat + 2 fast at the same time: 2 pass at once (burst), then 1 per second.
    await asyncio.gather(*(call(r) for r in ("chat", "fast", "chat", "fast")))
    starts.sort()
    assert len(starts) == 4
    assert starts[1] < 0.5                  # the burst of 2 goes through immediately
    assert starts[3] >= 1.8                 # the other 2 wait for the shared global budget
    assert time.perf_counter() - t0 < 5


def test_global_rpm_defaults_to_32(monkeypatch):
    monkeypatch.delitem(get_settings().section("limits"), "global_rpm")
    limiter.configure("worker")
    assert abs(limiter.global_budget_rpm() - 32 * 0.8) < 1e-9
    _ui_now()
    assert abs(limiter.global_budget_rpm() - 32 * 1.0) < 1e-9           # no ingestion: whole budget
    _ingest_job()
    _ui_now()
    assert abs(limiter.global_budget_rpm() - 32 * 0.2) < 1e-9
