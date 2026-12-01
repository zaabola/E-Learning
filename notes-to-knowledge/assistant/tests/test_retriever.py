"""P1-T21 (decision 009): retriever = hybrid search + rerank. In-memory Qdrant (conftest), fake embeddings (from
test_store) and a fake rerank HTTP endpoint behind the real provider, so the real cache and limiter are used.
Live test: python -m pytest -m live -k retriever."""

import asyncio

import httpx
import pytest

from assistant.core.chat.retriever import retrieve
from assistant.core.indexing.store import get_store
from assistant.core.providers import rerank as rerank_provider
from assistant.tests.test_store import COURSE, SECRET, _chunks, fake_embed  # noqa: F401 (fixture)


class FakeRerankHttp:
    """Scores a passage by how many query words it contains (+ a tiny length tie-break). Can fail with a status."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.fail: int | None = None
        self.delay = 0.0
        self.offset = 0.0                               # added to every logit (P1-T22: "not found" threshold tests)

    async def post(self, url, json):
        self.calls.append(json)
        if self.delay:
            await asyncio.sleep(self.delay)
        req = httpx.Request("POST", url)
        if self.fail:
            return httpx.Response(self.fail, json={"detail": "boom"}, request=req)
        words = {w.strip("?.,").lower() for w in json["query"]["text"].split() if len(w) > 3}
        rankings = [{"index": i, "logit": sum(w in p["text"].lower() for w in words) - len(p["text"]) / 10_000 + self.offset}
                    for i, p in enumerate(json["passages"])]
        return httpx.Response(200, json={"rankings": rankings}, request=req)


@pytest.fixture
def fake_rerank(monkeypatch):
    http = FakeRerankHttp()
    monkeypatch.setattr(rerank_provider, "http_client", lambda: http)
    return http


def _index(tmp_settings, doc_id="docA", paragraphs=COURSE):
    asyncio.run(get_store().upsert_chunks(_chunks(doc_id, "nb1", paragraphs, tmp_settings)))


def test_top_follows_the_rerank(fake_embed, fake_rerank, tmp_settings):
    _index(tmp_settings)
    res = asyncio.run(retrieve("nb1", "Dans quelles mitochondries la respiration dégrade le glucose ?"))
    assert res.reranked and res.note is None
    assert "mitochondries" in res.top[0].chunk.text and res.top[0].rerank_score is not None
    scores = [c.rerank_score for c in res.top]
    assert scores == sorted(scores, reverse=True)
    assert {c.chunk.id for c in res.top} <= {c.chunk.id for c in res.candidates}
    assert set(res.timings_ms) == {"search", "rerank", "total"}


def test_rerank_receives_chunk_text_only(fake_embed, fake_rerank, tmp_settings):
    _index(tmp_settings)
    res = asyncio.run(retrieve("nb1", "code secret"))
    [call] = fake_rerank.calls
    texts = [p["text"] for p in call["passages"]]
    assert texts == [c.chunk.text for c in res.candidates]
    assert not any(t.startswith("[Cours:") for t in texts)                  # never embed_text
    assert not any(SECRET in t for t in texts)                              # never Block.debug
    assert call["truncate"] == "END" and call["model"] == "nvidia/nemotron-3.5-rerank-8b"


def test_top_k_and_top_n_from_config(fake_embed, fake_rerank, tmp_settings):
    tmp_settings.raw["retrieval"].update(top_k=3, rerank_top_n=2)
    _index(tmp_settings)
    res = asyncio.run(retrieve("nb1", "glucose"))
    assert len(res.candidates) == 3 and len(res.top) == 2
    assert len(fake_rerank.calls[0]["passages"]) == 3
    res = asyncio.run(retrieve("nb1", "glucose", top_k=10, top_n=1))
    assert len(res.candidates) == 4 and len(res.top) == 1                    # fewer candidates than top_k


def test_rerank_failure_keeps_the_fusion_order(fake_embed, fake_rerank, tmp_settings):
    _index(tmp_settings)
    fake_rerank.fail = 500                                                   # retried, then gives up
    res = asyncio.run(retrieve("nb1", "code secret"))
    assert not res.reranked and res.note.startswith("rerank en échec (")
    assert [c.chunk.id for c in res.top] == [c.chunk.id for c in res.candidates][:8]
    assert all(c.rerank_score is None for c in res.top) and "ZEBRA-42" in res.top[0].chunk.text
    assert len(fake_rerank.calls) > 1                                        # the provider retried


def test_slow_rerank_keeps_the_fusion_order(fake_embed, fake_rerank, tmp_settings):
    tmp_settings.raw["retrieval"]["rerank_timeout_s"] = 0.2
    _index(tmp_settings)
    fake_rerank.delay = 2.0
    res = asyncio.run(retrieve("nb1", "code secret"))
    assert not res.reranked and res.note == "rerank trop lent (plus de 0.2 s) : ordre de la fusion gardé"
    assert [c.chunk.id for c in res.top] == [c.chunk.id for c in res.candidates][:8]
    assert res.timings_ms["rerank"] < 1500
    fake_rerank.delay = 0.0
    assert asyncio.run(retrieve("nb1", "code secret")).reranked              # not cached: the next call reranks


def test_no_rerank_call_without_question_or_candidates(fake_embed, fake_rerank, tmp_settings):
    res = asyncio.run(retrieve("nb1", "glucose"))                           # empty index
    assert res.candidates == [] and res.top == [] and not res.reranked
    _index(tmp_settings)
    res = asyncio.run(retrieve("nb1", "   "))
    assert res.top == [] and fake_rerank.calls == []


def test_document_filter(fake_embed, fake_rerank, tmp_settings):
    _index(tmp_settings, "docA")
    _index(tmp_settings, "docB", ["Le code secret du TP est ZEBRA-42 aussi."])
    res = asyncio.run(retrieve("nb1", "code secret", doc_ids=["docB"]))
    assert {c.chunk.doc_id for c in res.candidates} == {"docB"}
    assert {c.chunk.doc_id for c in res.top} == {"docB"}


def test_same_question_twice_comes_from_the_rerank_cache(fake_embed, fake_rerank, tmp_settings):
    _index(tmp_settings)
    a = asyncio.run(retrieve("nb1", "cycle de Calvin"))
    b = asyncio.run(retrieve("nb1", "cycle de Calvin"))
    assert len(fake_rerank.calls) == 1
    assert [c.chunk.id for c in a.top] == [c.chunk.id for c in b.top]


# --- live (python -m pytest -m live -k retriever) ---------------------------------------------------------

@pytest.mark.live
def test_live_real_embeddings_and_rerank(tmp_settings):
    tmp_settings.raw["retrieval"]["rerank_timeout_s"] = None    # this test checks the real rerank: wait for it
    _index(tmp_settings)
    res = asyncio.run(retrieve("nb1", "Quel est le code secret ?"))
    assert res.reranked and "ZEBRA-42" in res.top[0].chunk.text
    res = asyncio.run(retrieve("nb1", "Où les plantes fixent-elles le dioxyde de carbone pour fabriquer du sucre ?"))
    assert res.reranked
    assert any(w in " ".join(c.chunk.text for c in res.top[:2]) for w in ("Calvin", "chlorophylle"))
