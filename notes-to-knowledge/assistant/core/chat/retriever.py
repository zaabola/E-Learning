"""Retriever (P1-T21, decision 009): hybrid search (dense + BM25, RRF fusion, P1-T19), then rerank.

- `retrieval.top_k` candidates from `Store.hybrid_search` (in one notebook, optionally in some documents);
- the reranker (Nemotron Rerank 8B, provider with cache + limiter + retries) scores **chunk.text** (never
  embed_text; a chunk never contains Block.debug) and `retrieval.rerank_top_n` chunks are kept;
- the rerank failing, or taking more than `retrieval.rerank_timeout_s`, never breaks or blocks the chat: the first
  rerank_top_n chunks of the fusion are kept, with a note.

Measured 2026-11-29: the reranker accepts passages of 14 000 tokens; chunks are ≤ ~800 tokens, so they are never
cut (`truncate: END` stays as a safety).
"""

import asyncio
import logging
import time

from pydantic import BaseModel

from assistant.core.config import get_settings
from assistant.core.indexing.store import ScoredChunk, Store, get_store
from assistant.core.ingestion.cleanup import MODEL_ERRORS
from assistant.core.providers import rerank as rerank_provider
from assistant.core.runtime import metrics

log = logging.getLogger(__name__)


class RetrievalResult(BaseModel):
    query: str
    candidates: list[ScoredChunk] = []           # after the fusion (debug), fusion order
    top: list[ScoredChunk] = []                  # after the rerank (or the fusion order when it failed)
    reranked: bool = False
    note: str | None = None                      # why the rerank was not used
    timings_ms: dict[str, int] = {}


async def retrieve(notebook_id: str, query: str, *, doc_ids: list[str] | None = None, top_k: int | None = None,
                   top_n: int | None = None, store: Store | None = None, job_id: str | None = None) -> RetrievalResult:
    """Hybrid search (top_k) then rerank (top_n). Never raises on a rerank failure."""
    cfg = get_settings().section("retrieval")
    top_k = int(top_k or cfg["top_k"])
    top_n = int(top_n or cfg["rerank_top_n"])
    store = store or get_store()
    res = RetrievalResult(query=query)
    t0 = time.perf_counter()
    if not query.strip():
        return res
    res.candidates = await store.hybrid_search(notebook_id, query, limit=top_k, doc_ids=doc_ids)
    t1 = time.perf_counter()
    res.timings_ms["search"] = int((t1 - t0) * 1000)
    if res.candidates:
        timeout = cfg.get("rerank_timeout_s")
        try:
            hits = await asyncio.wait_for(
                rerank_provider.rerank(query, [c.chunk.text for c in res.candidates], top_n=top_n, job_id=job_id),
                timeout=float(timeout) if timeout else None)
            res.top = [res.candidates[h.index].model_copy(update={"rerank_score": h.score}) for h in hits]
            res.reranked = True
        except TimeoutError:
            # the NVIDIA rerank endpoint can take 7-27 s (measured 2026-11-29): the chat must not wait for it
            log.warning("rerank slower than %s s: fusion order kept", timeout)
            res.top = [c.model_copy() for c in res.candidates[:top_n]]
            res.note = f"rerank trop lent (plus de {float(timeout):g} s) : ordre de la fusion gardé"
        except MODEL_ERRORS as e:
            log.warning("rerank failed (%s): fusion order kept", type(e).__name__)
            res.top = [c.model_copy() for c in res.candidates[:top_n]]
            res.note = f"rerank en échec ({type(e).__name__}) : ordre de la fusion gardé"
        res.timings_ms["rerank"] = int((time.perf_counter() - t1) * 1000)
    res.timings_ms["total"] = int((time.perf_counter() - t0) * 1000)
    metrics.record("retrieval", duration_ms=res.timings_ms["total"], job_id=job_id)
    return res
