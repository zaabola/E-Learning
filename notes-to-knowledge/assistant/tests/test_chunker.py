"""P1-T18 (decision 009): chunker. No API: hand-built IRs, French text (accents, ’, « »)."""

import pytest

from assistant.core.indexing.chunker import approx_tokens, chunk_document, chunk_id, split_sentences
from assistant.core.ingestion.text import extract_text_file
from assistant.core.models import Block, DocumentIR

SECRET = "SECRET-DEBUG-91c2"
SENT = "La photosynthèse transforme l’énergie lumineuse en énergie chimique dans les chloroplastes des feuilles."


def _b(n: int, type_: str, text: str, *, page: int = 1, level=None, path=(), important=False, image=None,
       confidence=None, lang="fr") -> Block:
    return Block(id=f"d:p{page}:b{n}", type=type_, text=text, level=level, page=page, extractor="vlm",
                 section_path=list(path), important=important, image_path=image, confidence=confidence,
                 language=lang, debug={"raw": SECRET, "labels": SECRET, "model": "super-vl"})


def _ir(blocks: list[Block], title: str | None = "Biologie végétale") -> DocumentIR:
    return DocumentIR(doc_id="d", notebook_id="nb", filename="cours.pdf", kind="pdf", title=title, blocks=blocks)


def _para(n: int, sentences: int, *, page=1, path=("Chapitre 1",)) -> Block:
    return _b(n, "paragraph", " ".join(f"{SENT[:-1]} numéro {n}.{k}." for k in range(sentences)), page=page, path=path)


@pytest.fixture
def small(tmp_settings):
    """Small sizes so that a few sentences fill a chunk."""
    c = tmp_settings.raw["chunking"]
    c.update(target_tokens=60, max_tokens=100, overlap_ratio=0.6, chars_per_token=3.5)   # overlap budget 36 tokens
    return c


def test_split_sentences_french():
    text = ("M. Dupont explique le cycle. Il cite la p. 3 et la fig. 2, etc. Ensuite « Le stroma » est décrit. "
            "J. Martin conclut ! Puis 2 ATP sont produits.")
    assert split_sentences(text) == ["M. Dupont explique le cycle.", "Il cite la p. 3 et la fig. 2, etc. Ensuite « Le stroma » est décrit.",
                                     "J. Martin conclut !", "Puis 2 ATP sont produits."]
    assert split_sentences("Le cycle 2.1 commence ici.") == ["Le cycle 2.1 commence ici."]


def test_size_limits_and_overlap_in_one_section(small):
    blocks = [_b(0, "heading", "Chapitre 1", level=2, path=["Chapitre 1"])] + [_para(i, 2) for i in range(1, 6)]
    chunks = chunk_document(_ir(blocks), "Bio L2")
    assert len(chunks) > 1
    assert all(approx_tokens(c.text) <= small["max_tokens"] for c in chunks)
    # every chunk after the first starts with the last sentence(s) of the previous paragraph (same section)
    for prev, cur in zip(chunks, chunks[1:]):
        last_sentence = split_sentences(prev.text.split("\n\n")[-1])[-1]
        assert cur.text.startswith(last_sentence)
    assert chunks[0].text.startswith("## Chapitre 1\n\n")


def test_overlap_dropped_when_it_would_exceed_max_tokens(small):
    small["max_tokens"] = 70                    # last sentence (~30) + next paragraph (~60) would be 90 > 70
    blocks = [_b(0, "heading", "Chapitre 1", level=2, path=["Chapitre 1"])] + [_para(i, 2) for i in range(1, 4)]
    chunks = chunk_document(_ir(blocks), "Bio L2")
    assert all(approx_tokens(c.text) <= 70 for c in chunks)
    assert all(c.text.startswith(("## Chapitre 1", "La photosynthèse")) for c in chunks)
    assert chunks[1].text.count("numéro") == 2                            # no overlap sentence added


def test_new_chunk_at_each_chapter_no_overlap_across(small):
    blocks = [_b(0, "heading", "Chapitre 1", level=2, path=["Chapitre 1"]), _para(1, 1),
              _b(2, "heading", "Chapitre 2", level=2, path=["Chapitre 2"], page=2),
              _para(3, 1, page=2, path=["Chapitre 2"])]
    chunks = chunk_document(_ir(blocks), "Bio L2")
    assert [c.section_path for c in chunks] == [["Chapitre 1"], ["Chapitre 2"]]
    assert chunks[1].text.startswith("## Chapitre 2") and "numéro 1" not in chunks[1].text
    assert [(c.page_start, c.page_end) for c in chunks] == [(1, 1), (2, 2)]


def test_sub_heading_stays_in_chapter_chunk_and_never_ends_a_chunk(small):
    blocks = [_b(0, "heading", "Chapitre 1", level=2, path=["Chapitre 1"]), _para(1, 2),
              _b(2, "heading", "1.1 Où ?", level=3, path=["Chapitre 1", "1.1 Où ?"]),
              _para(3, 3, path=["Chapitre 1", "1.1 Où ?"])]
    chunks = chunk_document(_ir(blocks), "Bio L2")
    for c in chunks:
        assert not c.text.rstrip().split("\n\n")[-1].startswith("#")     # a heading never ends a chunk
    sub = next(c for c in chunks if "### 1.1 Où ?" in c.text)
    assert sub.text.startswith("### 1.1 Où ?") and sub.section_path == ["Chapitre 1", "1.1 Où ?"]
    assert "numéro 1." not in sub.text.split("### 1.1")[0]              # no overlap across sub-sections


def test_atomic_blocks_never_split_even_when_too_big(small):
    table = "| Étape | Lieu |\n|---|---|\n" + "\n".join(f"| Phase {i} lumineuse | Thylakoïdes du chloroplaste |"
                                                     for i in range(12))
    figure = "« Acteur » → « Modèle du monde » : flèche pleine. " * 12
    blocks = [_b(0, "heading", "Chapitre 1", level=2, path=["Chapitre 1"]), _para(1, 1),
              _b(2, "table", table, path=["Chapitre 1"]),
              _b(3, "figure_description", figure, path=["Chapitre 1"], image="data/pages/d/p1/zone_02_figure_300dpi.png"),
              _para(4, 1)]
    chunks = chunk_document(_ir(blocks), "Bio L2")
    with_table = [c for c in chunks if "| Étape | Lieu |" in c.text]
    assert len(with_table) == 1 and with_table[0].text.count("| Phase") == 12
    assert approx_tokens(with_table[0].text) > small["max_tokens"]       # alone, too big, not split by rows
    with_fig = [c for c in chunks if "Acteur" in c.text]
    assert len(with_fig) == 1 and with_fig[0].image_paths == ["data/pages/d/p1/zone_02_figure_300dpi.png"]
    assert with_fig[0].block_ids == ["d:p1:b3"]


def test_long_paragraph_split_at_sentences(small):
    chunks = chunk_document(_ir([_para(0, 12)]), "Bio L2")
    assert len(chunks) > 2 and all(approx_tokens(c.text) <= small["max_tokens"] for c in chunks)
    assert all(c.block_ids == ["d:p1:b0"] for c in chunks)
    assert all(c.text.rstrip().endswith(".") for c in chunks)            # whole sentences


def test_metadata_carried_to_the_chunk(tmp_settings):
    blocks = [_b(0, "paragraph", "**A retenir** : la chlorophylle capte la lumière.", important=True, confidence=0.9,
                 path=["Chapitre 1"]),
              _b(1, "paragraph", "Le cycle de Calvin fixe le CO2.", page=2, confidence=0.7, path=["Chapitre 1"]),
              _b(2, "paragraph", "The Calvin cycle fixes carbon.", page=2, lang="en", path=["Chapitre 1"])]
    [c] = chunk_document(_ir(blocks), "Bio L2")
    assert c.important and c.min_confidence == 0.7 and (c.page_start, c.page_end) == (1, 2)
    assert c.language == "fr" and c.block_ids == ["d:p1:b0", "d:p2:b1", "d:p2:b2"]
    assert c.key == "d:c0" and c.notebook_id == "nb" and c.kind == "pdf" and c.image_paths == []
    assert c.embed_text == ("[Cours: Bio L2] [Fichier: cours.pdf] [Titre: Biologie végétale] [Section: Chapitre 1]\n"
                            + c.text)


def test_ids_stable_and_change_with_text(tmp_settings):
    ir = _ir([_para(0, 1)])
    a, b = chunk_document(ir, "X"), chunk_document(ir, "X")
    assert a[0].id == b[0].id == chunk_id("d:c0", a[0].text)
    ir.blocks[0].text += " Ajout."
    assert chunk_document(ir, "X")[0].id != a[0].id


def test_debug_never_reaches_text_or_embed_text(small):
    blocks = [_b(0, "heading", "Chapitre 1", level=2, path=["Chapitre 1"])] + [_para(i, 3) for i in range(1, 5)]
    for c in chunk_document(_ir(blocks), "Bio L2"):
        assert SECRET not in c.text and SECRET not in c.embed_text
        assert SECRET not in c.model_dump_json()


def test_markdown_title_removed_from_section_path(tmp_settings):
    md = "# Biologie végétale\n\n## Chapitre 1\n\nLa chlorophylle capte la lumière.\n\n### 1.1 Où ?\n\nDans les chloroplastes.\n"
    ir = extract_text_file("md1", "nb", "cours.md", md.encode("utf-8"), "markdown")
    assert ir.blocks[2].section_path[0] == "Biologie végétale"                # text.py keeps the title...
    chunks = chunk_document(ir, "Bio L2")
    assert [c.section_path for c in chunks] == [["Chapitre 1"]]                # ...the chunker removes it
    assert chunks[0].text.startswith("# Biologie végétale\n\n## Chapitre 1")    # the title joins the first chapter
    assert "[Titre: Biologie végétale]" in chunks[0].embed_text and "[Section: Chapitre 1]" in chunks[0].embed_text


def test_document_title_alone_is_never_a_chunk(tmp_settings):
    """cours.pdf: '# Biologie végétale' then '## Chapitre 1' made a 10-token chunk with the title only."""
    blocks = [_b(0, "heading", "Biologie végétale", level=1, path=["Biologie végétale"]),
              _b(1, "heading", "Chapitre 1", level=2, path=["Chapitre 1"]), _para(2, 1),
              _b(3, "heading", "Chapitre 2", level=2, path=["Chapitre 2"]), _para(4, 1, path=["Chapitre 2"])]
    chunks = chunk_document(_ir(blocks), "Bio L2")
    assert [c.text.split("\n\n")[:2] for c in chunks][0] == ["# Biologie végétale", "## Chapitre 1"]
    assert len(chunks) == 2 and chunks[0].section_path == ["Chapitre 1"]


def test_empty_document(tmp_settings):
    assert chunk_document(_ir([]), "X") == []
