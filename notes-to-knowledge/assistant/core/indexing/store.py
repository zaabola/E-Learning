"""Qdrant hybrid store (P1-T19, decision 009): dense vectors (Nemotron Embed) + BM25 sparse vectors (our tokenizer),
RRF fusion.

- One collection (`qdrant.collection`) with the named vectors "dense" (cosine) and "bm25" (sparse, Modifier.IDF).
- Points: one per chunk, id = Chunk.id, payload = the Chunk **without embed_text** (a chunk never contains
  Block.debug). The full chunk is also kept in the SQLite `chunks` table when its document row exists (P1-T20).
- Embeddings go through the providers (cache + limiter): unchanged chunks cost no API call when re-indexed.
- `qdrant.url` (or QDRANT_URL) may be ":memory:": in-process index for the tests and the dev UI test mode.
- The client is synchronous: its calls run in a thread (`asyncio.to_thread`) from async code.
"""

import asyncio
import logging
import time

from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client import models as qm

from assistant.core.config import get_settings
from assistant.core.db import connect
from assistant.core.indexing import bm25
from assistant.core.models import Chunk
from assistant.core.providers import embeddings
from assistant.core.runtime import metrics

log = logging.getLogger(__name__)

PAYLOAD_EXCLUDE = {"embed_text"}
_KEYWORD_INDEXES = ("notebook_id", "doc_id", "kind", "language")


class ScoredChunk(BaseModel):
    chunk: Chunk
    fusion_score: float
    rerank_score: float | None = None            # filled by the retriever (P1-T21)


class RankedHit(BaseModel):
    """One chunk in explain_search: its rank (1-based) and score in each branch, None if absent."""
    chunk: Chunk
    dense_rank: int | None = None
    dense_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None
    fusion_rank: int | None = None
    fusion_score: float | None = None


class SearchExplain(BaseModel):
    query: str
    tokens: list[str]                             # BM25 tokens of the query
    hits: list[RankedHit]                         # fused order first, then chunks found by one branch only
    timings_ms: dict[str, int]


class DimensionMismatch(RuntimeError):
    """The collection exists with another vector size (embedding model changed): it must be emptied first."""


def _cfg() -> dict:
    return get_settings().section("indexing")


def _sparse(pair: tuple[list[int], list[float]]) -> qm.SparseVector:
    return qm.SparseVector(indices=pair[0], values=pair[1])


def _chunk(payload: dict) -> Chunk:
    return Chunk.model_validate({**payload, "embed_text": ""})


class Store:
    def __init__(self, client: QdrantClient | None = None, collection: str | None = None, *,
                 local: bool | None = None):
        """`local`: in-process client (no payload indexes). Default: qdrant.url is ":memory:" and no client given."""
        s = get_settings()
        url = s.qdrant_url
        self.client = client or (QdrantClient(location=":memory:") if url == ":memory:" else QdrantClient(url=url))
        self.collection = collection or s.section("qdrant")["collection"]
        self.local = local if local is not None else (url == ":memory:" and client is None)

    def reachable(self) -> bool:
        """True when the Qdrant server (or the in-process index) answers."""
        try:
            self.client.get_collections()
            return True
        except Exception:  # noqa: BLE001 - any connection error means "not reachable"
            return False

    # --- collection -------------------------------------------------------------------------------------

    def exists(self) -> bool:
        return self.client.collection_exists(self.collection)

    def ensure_collection(self, dim: int) -> None:
        if self.exists():
            info = self.client.get_collection(self.collection)
            vectors = info.config.params.vectors
            size = vectors["dense"].size if isinstance(vectors, dict) else None  # type: ignore[index]
            if size != dim:
                raise DimensionMismatch(f"collection {self.collection!r} has dense size {size}, embeddings have {dim}: "
                                        "empty the collection after an embedding model change")
            return
        self.client.create_collection(
            self.collection,
            vectors_config={"dense": qm.VectorParams(size=dim, distance=qm.Distance.COSINE)},
            sparse_vectors_config={"bm25": qm.SparseVectorParams(modifier=qm.Modifier.IDF)},
        )
        if not self.local:                        # payload indexes only exist on a real server
            for key in _KEYWORD_INDEXES:
                self.client.create_payload_index(self.collection, key, qm.PayloadSchemaType.KEYWORD)
            self.client.create_payload_index(self.collection, "important", qm.PayloadSchemaType.BOOL)
        log.info("collection %s created (dense %d + bm25)", self.collection, dim)

    # --- write ------------------------------------------------------------------------------------------

    async def upsert_chunks(self, chunks: list[Chunk], *, job_id: str | None = None) -> int:
        """Embed (cache + limiter) and write the chunks. Returns the number of points written."""
        if not chunks:
            return 0
        t0 = time.perf_counter()
        dense = await embeddings.embed_passages([c.embed_text for c in chunks], job_id=job_id)
        await asyncio.to_thread(self.ensure_collection, len(dense[0]))
        points = [qm.PointStruct(id=c.id, vector={"dense": d, "bm25": _sparse(bm25.sparse_doc(c.embed_text))},
                                 payload=c.model_dump(exclude=PAYLOAD_EXCLUDE))
                  for c, d in zip(chunks, dense)]
        batch = int(_cfg()["upsert_batch"])
        for i in range(0, len(points), batch):
            await asyncio.to_thread(self.client.upsert, self.collection, points[i:i + batch])
        self._save_rows(chunks)
        metrics.record("index.upsert", duration_ms=int((time.perf_counter() - t0) * 1000), job_id=job_id)
        return len(points)

    def _save_rows(self, chunks: list[Chunk]) -> None:
        """Full chunks in the SQLite `chunks` table, only for documents that exist there (foreign key)."""
        conn = connect()
        for doc_id in {c.doc_id for c in chunks}:
            if conn.execute("SELECT 1 FROM documents WHERE id=?", (doc_id,)).fetchone() is None:
                continue
            rows = [(c.id, c.doc_id, c.notebook_id, c.order, c.model_dump_json()) for c in chunks if c.doc_id == doc_id]
            conn.execute("BEGIN")
            conn.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
            conn.executemany("INSERT INTO chunks (id, doc_id, notebook_id, ord, json) VALUES (?, ?, ?, ?, ?)", rows)
            conn.execute("COMMIT")

    async def replace_doc(self, doc_id: str, chunks: list[Chunk], *, job_id: str | None = None) -> int:
        """Index waves (P1-T20): write the new chunks FIRST, then delete this document's points that are not in
        them, so a search never sees the document empty."""
        n = await self.upsert_chunks(chunks, job_id=job_id)
        if self.exists():
            keep = [c.id for c in chunks]
            flt = qm.Filter(must=[qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=doc_id))],
                            must_not=[qm.HasIdCondition(has_id=keep)] if keep else None)
            await asyncio.to_thread(self.client.delete, self.collection, points_selector=qm.FilterSelector(filter=flt))
        if not chunks:
            self._delete_rows(doc_id)
        return n

    def delete_doc(self, doc_id: str) -> None:
        """Delete the document's points (Qdrant) and chunk rows (SQLite). No collection: nothing to do.
        Qdrant unreachable: raises (upload.delete_source then deletes nothing, and can be retried)."""
        if self.exists():
            self.client.delete(self.collection, points_selector=qm.FilterSelector(filter=qm.Filter(must=[
                qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=doc_id))])))
        self._delete_rows(doc_id)

    def _delete_rows(self, doc_id: str) -> None:
        connect().execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))

    # --- read -------------------------------------------------------------------------------------------

    def documents(self, notebook_id: str | None = None) -> dict[str, dict]:
        """{doc_id: {"filename", "chunks"}} of the indexed documents (optionally in one notebook)."""
        if not self.exists():
            return {}
        flt = (qm.Filter(must=[qm.FieldCondition(key="notebook_id", match=qm.MatchValue(value=notebook_id))])
               if notebook_id else None)
        out: dict[str, dict] = {}
        offset = None
        while True:
            points, offset = self.client.scroll(self.collection, scroll_filter=flt, limit=256, offset=offset,
                                                with_payload=["doc_id", "filename"], with_vectors=False)
            for p in points:
                doc = out.setdefault(p.payload["doc_id"], {"filename": p.payload.get("filename"), "chunks": 0})  # type: ignore[index,union-attr]
                doc["chunks"] += 1
            if offset is None:
                return out

    def counts(self, notebook_id: str | None = None) -> dict[str, int]:
        """Points per document (optionally in one notebook)."""
        return {doc_id: d["chunks"] for doc_id, d in self.documents(notebook_id).items()}

    @staticmethod
    def _filter(notebook_id: str, doc_ids: list[str] | None) -> qm.Filter:
        must: list = [qm.FieldCondition(key="notebook_id", match=qm.MatchValue(value=notebook_id))]
        if doc_ids is not None:
            must.append(qm.FieldCondition(key="doc_id", match=qm.MatchAny(any=list(doc_ids))))
        return qm.Filter(must=must)

    async def hybrid_search(self, notebook_id: str, query: str, limit: int, *,
                            doc_ids: list[str] | None = None) -> list[ScoredChunk]:
        """Dense + BM25 candidates (indexing.prefetch_limit each), fused by RRF, in one notebook (and documents)."""
        if not query.strip() or not await asyncio.to_thread(self.exists):
            return []
        qv = await embeddings.embed_query(query)
        flt = self._filter(notebook_id, doc_ids)
        prefetch = max(int(_cfg()["prefetch_limit"]), limit)
        res = await asyncio.to_thread(
            self.client.query_points, self.collection, limit=limit, with_payload=True, query_filter=flt,
            prefetch=[qm.Prefetch(query=qv, using="dense", limit=prefetch, filter=flt),
                      qm.Prefetch(query=_sparse(bm25.sparse_query(query)), using="bm25", limit=prefetch, filter=flt)],
            query=qm.FusionQuery(fusion=qm.Fusion.RRF))
        return [ScoredChunk(chunk=_chunk(p.payload or {}), fusion_score=p.score) for p in res.points]

    async def explain_search(self, notebook_id: str, query: str, limit: int, *,
                             doc_ids: list[str] | None = None) -> SearchExplain:
        """Dev UI: the rank and score of each chunk in the dense branch, the BM25 branch and the fusion."""
        timings: dict[str, int] = {}
        out = SearchExplain(query=query, tokens=bm25.tokenize(query), hits=[], timings_ms=timings)
        if not query.strip() or not await asyncio.to_thread(self.exists):
            return out
        t0 = time.perf_counter()
        qv = await embeddings.embed_query(query)
        timings["embed"] = int((time.perf_counter() - t0) * 1000)
        flt = self._filter(notebook_id, doc_ids)
        prefetch = max(int(_cfg()["prefetch_limit"]), limit)

        def run(**kw):
            t = time.perf_counter()
            r = self.client.query_points(self.collection, with_payload=True, query_filter=flt, **kw).points
            return r, int((time.perf_counter() - t) * 1000)

        dense, timings["dense"] = await asyncio.to_thread(run, query=qv, using="dense", limit=prefetch)
        sparse, timings["bm25"] = await asyncio.to_thread(run, query=_sparse(bm25.sparse_query(query)), using="bm25",
                                                          limit=prefetch)
        fused, timings["fusion"] = await asyncio.to_thread(
            run, limit=limit, query=qm.FusionQuery(fusion=qm.Fusion.RRF),
            prefetch=[qm.Prefetch(query=qv, using="dense", limit=prefetch, filter=flt),
                      qm.Prefetch(query=_sparse(bm25.sparse_query(query)), using="bm25", limit=prefetch, filter=flt)])
        hits: dict[str, RankedHit] = {}

        def hit(p) -> RankedHit:
            key = str(p.id)
            if key not in hits:
                hits[key] = RankedHit(chunk=_chunk(p.payload or {}))
            return hits[key]

        for rank, p in enumerate(fused, start=1):
            h = hit(p)
            h.fusion_rank, h.fusion_score = rank, round(p.score, 4)
        for rank, p in enumerate(dense, start=1):
            h = hit(p)
            h.dense_rank, h.dense_score = rank, round(p.score, 4)
        for rank, p in enumerate(sparse, start=1):
            h = hit(p)
            h.bm25_rank, h.bm25_score = rank, round(p.score, 4)
        out.hits = sorted(hits.values(), key=lambda h: (h.fusion_rank or 10**6, h.dense_rank or 10**6,
                                                        h.bm25_rank or 10**6))
        out.timings_ms = timings                  # pydantic copied the dict at creation: set the filled one
        return out


_store: Store | None = None
_store_key: tuple | None = None


def get_store() -> Store:
    """One Store per process and per (url, collection). Tests reset it with reset_store()."""
    global _store, _store_key
    s = get_settings()
    key = (s.qdrant_url, s.section("qdrant")["collection"])
    if _store is None or _store_key != key:
        _store, _store_key = Store(), key
    return _store


def reset_store() -> None:
    global _store, _store_key
    _store, _store_key = None, None
