"""P1-T04: IR store + block IDs (no API calls)."""

import pytest

from assistant.core.ingestion import ir_store, upload
from assistant.core.ingestion.ir_store import IRNotFound, block_id, load_ir, save_ir
from assistant.core.models import Block, DocumentIR, PageReport
from assistant.core.notebooks import create_notebook

TITLE = "Chapitre 2 : la photosynthèse"
TEXT = "L’élève répond : « La chlorophylle capte la lumière » — très bien !"
FORMULA = r"$6CO_2 + 6H_2O \rightarrow C_6H_{12}O_6 + 6O_2$"


def _ir(doc_id: str = "doc1", notebook_id: str = "nb1") -> DocumentIR:
    return DocumentIR(
        doc_id=doc_id, notebook_id=notebook_id, filename="cours-été.pdf", kind="pdf", language="fr", title=TITLE,
        blocks=[
            Block(id=block_id(doc_id, 1, 0), type="heading", text=TITLE, level=1, page=1, extractor="pymupdf",
                  language="fr", section_path=[TITLE]),
            Block(id=block_id(doc_id, 1, 1), type="paragraph", text=TEXT, page=1, bbox=(10.0, 20.5, 300.0, 80.0),
                  extractor="pymupdf", confidence=0.98, language="fr", section_path=[TITLE]),
            Block(id=block_id(doc_id, 2, 0), type="formula", text=FORMULA, page=2, extractor="vlm",
                  verified_by=["nemotron-ocr"], important=True),
        ],
        page_reports=[PageReport(page=1, page_class="TEXT", text_chars=120, warnings=["page 1 : aucun problème"])],
        warnings=["page 2 : formule à vérifier « dans ton cours »"],
    )


def test_round_trip_keeps_everything():
    ir = _ir()
    path = save_ir(ir)
    assert path == ir_store.ir_path("doc1") and path.name == "doc1.json"
    assert load_ir("doc1") == ir


def test_file_is_utf8_with_readable_accents():
    raw = save_ir(_ir()).read_bytes().decode("utf-8")
    for s in ("photosynthèse", "L’élève", "« La chlorophylle", "été", "\\rightarrow"):
        assert s in raw
    assert "\\u00e8" not in raw and "\\u2019" not in raw


def test_save_twice_replaces_without_temp_files():
    save_ir(_ir())
    ir = _ir()
    ir.title = "Chapitre 3 : la respiration"
    path = save_ir(ir)
    assert load_ir("doc1").title == "Chapitre 3 : la respiration"
    assert [p.name for p in path.parent.iterdir()] == ["doc1.json"]


def test_load_missing_ir_is_a_clear_error():
    with pytest.raises(IRNotFound, match="No IR for document absent") as exc:
        load_ir("absent")
    assert isinstance(exc.value, FileNotFoundError)


def test_block_id_formats():
    assert block_id("abc", 3, 7) == "abc:p3:b7"
    assert block_id("abc", None, 7) == "abc:b7"


@pytest.mark.parametrize("bad", ["", "../etc", "a/b", "a\\b"])
def test_doc_id_cannot_leave_ir_folder(bad):
    with pytest.raises(ValueError):
        ir_store.ir_path(bad)


def test_delete_source_removes_the_ir_file():
    nb = create_notebook("Biologie — S1")
    res = upload.add_source(nb.id, "cours.md", "# Cours\n\nLa photosynthèse.\n".encode("utf-8"))
    path = save_ir(_ir(res.doc_id, nb.id))
    assert path.exists()
    upload.delete_source(res.doc_id)
    assert not path.exists()
