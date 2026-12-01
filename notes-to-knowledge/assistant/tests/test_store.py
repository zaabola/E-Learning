"""P1-T19: Qdrant hybrid store (decision 009) on qdrant-client's in-memory mode (conftest: qdrant.url ":memory:"),
with fake deterministic embeddings. Live tests: python -m pytest -m live -k store."""

import asyncio
import urllib.request

import pytest

from assistant.core.db import connect, now
from assistant.core.indexing import store as store_mod
from assistant.core.indexing.chunker import chunk_document
from assistant.core.indexing.store import DimensionMismatch, Store, get_store
from assistant.core.ingestion import upload
from assistant.core.models import Block, Chunk, DocumentIR
from assistant.core.notebooks import create_notebook

SECRET = "SECRET-DEBUG-5d1e"
# Fake "meaning": words of one concept share a dense dimension, so a paraphrase without common words is close.
CONCEPTS = [
    {"calvin", "co2", "fixe", "fixer", "fixation", "dioxyde", "carbone", "stroma", "glucose"},
    {"chlorophylle", "lumiere", "lumineuse", "thylakoides", "photons", "capte", "capter"},
    {"code", "secret", "zebra", "42"},
    {"respiration", "mitochondries", "atp", "degrade"},
]


def fake_vector(text: str) -> list[float]:
    from assistant.core.indexing.bm25 import tokenize

    toks = tokenize(text)
    v = [float(sum(t in c for t in toks)) for c in CONCEPTS] + [0.01 * (len(toks) % 7) + 0.01]
    return v


@pytest.fixture
def fake_embed(monkeypatch):
    calls = {"passages": 0, "queries": 0}

    async def passages(texts, *, job_id=None):
        calls["passages"] += len(texts)
        return [fake_vector(t) for t in texts]

    async def query(text):
        calls["queries"] += 1
        return fake_vector(text)

    monkeypatch.setattr(store_mod.embeddings, "embed_passages", passages)
    monkeypatch.setattr(store_mod.embeddings, "embed_query", query)
    return calls


def _ir(doc_id: str, notebook_id: str, paragraphs: list[str]) -> DocumentIR:
    blocks = [Block(id=f"{doc_id}:p1:b0", type="heading", text="Chapitre 1", level=2, page=1, extractor="vlm",
                    section_path=["Chapitre 1"], language="fr", debug={"raw": SECRET})]
    blocks += [Block(id=f"{doc_id}:p{i + 1}:b1", type="paragraph", text=t, page=i + 1, extractor="vlm",
                     section_path=["Chapitre 1"], language="fr", debug={"raw": SECRET}) for i, t in enumerate(paragraphs)]
    return DocumentIR(doc_id=doc_id, notebook_id=notebook_id, filename=f"{doc_id}.pdf", kind="pdf",
                      title="Biologie", blocks=blocks)


def _chunks(doc_id: str, notebook_id: str, paragraphs: list[str], tmp_settings) -> list[Chunk]:
    tmp_settings.raw["chunking"].update(target_tokens=1, max_tokens=60)     # one paragraph per chunk
    return chunk_document(_ir(doc_id, notebook_id, paragraphs), "Bio L2")


COURSE = ["Le cycle de Calvin fixe le CO2 dans le stroma et produit du glucose.",
          "La chlorophylle des thylakoïdes capte la lumière.",
          "Le code secret est ZEBRA-42.",
          "La respiration cellulaire dégrade le glucose dans les mitochondries."]


def _index(tmp_settings, doc_id="docA", notebook="nb1", paragraphs=COURSE) -> list[Chunk]:
    chunks = _chunks(doc_id, notebook, paragraphs, tmp_settings)
    asyncio.run(get_store().upsert_chunks(chunks))
    return chunks


def test_exact_term_found_by_bm25_and_paraphrase_by_dense(fake_embed, tmp_settings):
    _index(tmp_settings)
    s = get_store()
    top = asyncio.run(s.hybrid_search("nb1", "ZEBRA-42 ?", limit=3))
    assert "ZEBRA-42" in top[0].chunk.text and top[0].fusion_score > 0
    ex = asyncio.run(s.explain_search("nb1", "Où se fait la fixation du dioxyde de carbone ?", limit=3))
    first = ex.hits[0]
    assert "cycle de Calvin" in first.chunk.text
    assert first.dense_rank == 1 and first.bm25_rank is None                  # no common word: dense only
    assert first.fusion_rank == 1 and ex.tokens == ["fixation", "dioxyde", "carbone"]   # "fait": stop word
    assert set(ex.timings_ms) == {"embed", "dense", "bm25", "fusion"}


def test_notebook_and_document_filters(fake_embed, tmp_settings):
    _index(tmp_settings, "docA", "nb1")
    _index(tmp_settings, "docB", "nb1", ["Le code secret du TP est ZEBRA-42 aussi."])
    _index(tmp_settings, "docC", "nb2", ["Le code secret est ZEBRA-42 dans un autre carnet."])
    s = get_store()
    assert {h.chunk.notebook_id for h in asyncio.run(s.hybrid_search("nb1", "code secret", limit=10))} == {"nb1"}
    only_b = asyncio.run(s.hybrid_search("nb1", "code secret", limit=10, doc_ids=["docB"]))
    assert {h.chunk.doc_id for h in only_b} == {"docB"}
    assert asyncio.run(s.hybrid_search("nb1", "code secret", limit=10, doc_ids=[])) == []
    assert s.counts("nb1") == {"docA": 4, "docB": 1} and s.counts() == {"docA": 4, "docB": 1, "docC": 1}


def test_payload_has_no_embed_text_and_no_debug(fake_embed, tmp_settings):
    chunks = _index(tmp_settings)
    s = get_store()
    points, _ = s.client.scroll(s.collection, limit=100, with_payload=True)
    for p in points:
        assert "embed_text" not in p.payload and SECRET not in str(p.payload)
    assert {str(p.id) for p in points} == {c.id for c in chunks}
    hit = asyncio.run(s.hybrid_search("nb1", "chlorophylle", limit=1))[0]
    assert hit.chunk.embed_text == "" and hit.chunk.section_path == ["Chapitre 1"]


def test_replace_doc_keeps_new_and_removes_old(fake_embed, tmp_settings):
    _index(tmp_settings)
    s = get_store()
    new = _chunks("docA", "nb1", ["Le code secret est ZEBRA-42.", "La photosynthèse produit du dioxygène."],
                  tmp_settings)
    asyncio.run(s.replace_doc("docA", new))
    points, _ = s.client.scroll(s.collection, limit=100, with_payload=True)
    assert {str(p.id) for p in points} == {c.id for c in new}
    assert fake_embed["passages"] == 4 + 2                                    # (cache is faked: every text embedded)
    asyncio.run(s.replace_doc("docA", []))
    assert s.counts() == {}


def test_delete_doc_and_upload_delete_source(fake_embed, tmp_settings):
    nb = create_notebook("Bio L2")
    conn = connect()
    conn.execute("INSERT INTO documents (id, notebook_id, filename, sha256, kind, path, status, created_at, updated_at)"
                 " VALUES ('docA', ?, 'cours.pdf', 'abc', 'pdf', 'files/abc.pdf', 'indexed', ?, ?)",
                 (nb.id, now(), now()))
    chunks = _chunks("docA", nb.id, COURSE, tmp_settings)
    asyncio.run(get_store().upsert_chunks(chunks))
    assert conn.execute("SELECT COUNT(*) FROM chunks WHERE doc_id='docA'").fetchone()[0] == len(chunks)
    upload.delete_source("docA")
    assert get_store().counts() == {}
    assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0


def test_chunk_rows_only_for_known_documents(fake_embed, tmp_settings):
    _index(tmp_settings, "unknown-doc")                                       # no documents row (dev UI, tests)
    assert connect().execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0
    assert get_store().counts() == {"unknown-doc": 4}


def test_dimension_mismatch_and_empty_cases(fake_embed, tmp_settings):
    s = get_store()
    assert asyncio.run(s.hybrid_search("nb1", "glucose", limit=5)) == []      # no collection yet
    assert s.counts() == {} and asyncio.run(s.upsert_chunks([])) == 0
    s.delete_doc("nothing")                                                   # no collection: nothing to do
    _index(tmp_settings)
    with pytest.raises(DimensionMismatch):
        s.ensure_collection(1024)
    assert asyncio.run(s.hybrid_search("nb1", "   ", limit=5)) == []


def test_store_is_one_per_url(tmp_settings):
    a, b = get_store(), get_store()
    assert a is b and a.local and isinstance(a, Store)


# --- live (python -m pytest -m live -k store) -------------------------------------------------------------

@pytest.mark.live
def test_live_real_embeddings_in_memory(tmp_settings):
    chunks = _chunks("cours", "nb1", COURSE, tmp_settings)
    s = get_store()
    asyncio.run(s.upsert_chunks(chunks))
    top = asyncio.run(s.hybrid_search("nb1", "Quel est le code secret ?", limit=2))
    assert "ZEBRA-42" in top[0].chunk.text
    top = asyncio.run(s.hybrid_search("nb1", "Où les plantes fixent-elles le dioxyde de carbone ?", limit=2))
    assert "Calvin" in top[0].chunk.text


@pytest.mark.live
def test_live_real_qdrant_server(tmp_settings):
    url = "http://localhost:6333"
    try:
        urllib.request.urlopen(url, timeout=3)
    except OSError:
        pytest.skip("Qdrant does not answer on localhost:6333 (docker compose up -d)")
    tmp_settings.raw["qdrant"].update(url=url, collection="test_p1t19")
    s = get_store()
    try:
        asyncio.run(s.upsert_chunks(_chunks("cours", "nb1", COURSE, tmp_settings)))
        top = asyncio.run(s.hybrid_search("nb1", "Quel est le code secret ?", limit=2))
        assert "ZEBRA-42" in top[0].chunk.text
    finally:
        s.client.delete_collection("test_p1t19")
