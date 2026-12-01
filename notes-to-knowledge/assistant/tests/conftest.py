import pytest

from assistant.core import db
from assistant.core.config import get_settings
from assistant.core.providers import base
from assistant.core.runtime import limiter, metrics


@pytest.fixture(autouse=True)
def tmp_settings(request, tmp_path, monkeypatch):
    """Every test gets its own data directory and database, a fake API key, fresh limiters and an in-memory
    Qdrant index (qdrant.url ":memory:"). Tests marked `live` keep the real key from .env."""
    monkeypatch.setenv("ASSISTANT_DATA_DIR", str(tmp_path / "data"))
    if request.node.get_closest_marker("live") is None:
        monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test-key")
    monkeypatch.setattr(base, "RETRY_WAIT_MULTIPLIER", 0)
    monkeypatch.setattr(base, "RETRY_WAIT_MAX", 0)
    monkeypatch.delenv("QDRANT_URL", raising=False)
    get_settings.cache_clear()
    metrics.flush()
    db.close_all()
    limiter.reset()
    base._openai_clients.clear()
    base._http_clients.clear()
    db.init_db()
    settings = get_settings()
    settings.raw["qdrant"]["url"] = ":memory:"      # P1-T19: in-process index, no test touches a real Qdrant
    _reset_store()
    yield settings
    metrics.flush()
    db.close_all()
    _reset_store()
    get_settings.cache_clear()


def _reset_store() -> None:
    from assistant.core.indexing import store

    store.reset_store()


@pytest.fixture
def text_layer_mode(tmp_settings):
    """Legacy pdfplumber route (decision 004), kept disabled since decision 007: its tests run it explicitly."""
    tmp_settings.raw["pdf"]["extraction_mode"] = "text_layer"
    return tmp_settings
