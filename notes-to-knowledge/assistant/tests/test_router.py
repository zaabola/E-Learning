"""P1-T03: upload router (no API calls, files built in memory)."""

import io

from PIL import Image

from assistant.core.config import get_settings
from assistant.core.ingestion import router

PDF = b"%PDF-1.4\n1 0 obj << /Type /Catalog >> endobj\ntrailer << /Root 1 0 R >>\n%%EOF\n"
FRENCH = ("Chapitre 2 : la photosynthèse. Le cœur de l’élève bat plus vite à l’approche de l’examen. "
          "« Très bien ! » dit le professeur. Les chloroplastes captent l’énergie lumineuse ; "
          "ensuite, la plante fabrique du glucose et libère du dioxygène.\n") * 3


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), "white").save(buf, format="PNG")
    return buf.getvalue()


def test_pdf_renamed_txt_is_pdf():
    assert router.detect("notes.txt", PDF) == "pdf"
    assert router.route("notes.txt", PDF).accepted


def test_binary_renamed_md_is_refused():
    with_nul = bytes(range(256)) * 8
    assert router.detect("cours.md", with_nul) is None
    # Binary without any NUL byte: caught by the control-character check.
    no_nul = bytes(b for b in range(1, 32) if chr(b) not in "\t\n\r\f") * 64
    assert router.detect("cours.md", no_nul) is None
    res = router.route("cours.md", with_nul)
    assert not res.accepted and "non reconnu" in res.reason


def test_french_cp1252_text_is_text():
    data = FRENCH.encode("cp1252")
    assert router.detect("cours.txt", data) == "text"
    assert router.route("cours.txt", data).accepted


def test_utf16_with_bom_is_text():
    data = FRENCH.encode("utf-16")            # Windows Notepad "Unicode": BOM + NUL bytes
    assert data.startswith((b"\xff\xfe", b"\xfe\xff")) and b"\x00" in data
    assert router.detect("cours.txt", data) == "text"
    assert router.detect("cours.txt", FRENCH.encode("utf-32")) == "text"


def test_markdown_extension_gives_markdown():
    data = "# Chapitre 2\n\n- La **photosynthèse** produit du glucose.\n".encode("utf-8")
    assert router.detect("résumé.md", data) == "markdown"
    assert router.detect("RÉSUMÉ.MARKDOWN", data) == "markdown"
    assert router.detect("résumé.txt", data) == "text"


def test_too_big_file_is_refused(monkeypatch):
    monkeypatch.setitem(get_settings().section("upload"), "max_file_mb", 1)
    data = b"a" * int(1.5 * 1024 * 1024)
    res = router.route("gros.txt", data)
    assert not res.accepted and res.kind is None
    assert res.reason == "Le fichier fait 1,5 Mo ; la limite est de 1 Mo."


def test_kind_not_allowed_is_refused_with_message():
    data = _png()
    assert router.detect("schema.png", data) == "image"
    res = router.route("schema.png", data)
    assert not res.accepted and res.kind == "image"
    assert res.reason == "Les images seront prises en charge bientôt."


def test_empty_file_is_refused():
    res = router.route("vide.txt", b"")
    assert not res.accepted and res.reason == "Le fichier est vide."
