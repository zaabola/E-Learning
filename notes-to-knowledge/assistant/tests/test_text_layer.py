"""P1-T14: text-layer extraction (pdfplumber) on PDFs built with reportlab, plus the real course PDF.

Fast and offline: no CLIP (the vector figures here are clear cases decided by the code), no API.
"""

from pathlib import Path

import pytest
from reportlab.pdfgen import canvas

from assistant.core.config import ROOT
from assistant.core.ingestion.pdf.analyze import analyze_pdf
from assistant.core.ingestion.pdf.classify import classify_pdf
from assistant.core.ingestion.pdf.text_layer import (
    TextParams, Word, extract_text_layer, is_formula, render, table_markdown, words_to_lines,
)

# Legacy text_layer route (pdfplumber, decision 004), disabled by default since decision 007.
pytestmark = pytest.mark.usefixtures("text_layer_mode")

W, H = 595.0, 842.0
BODY = 11
LEAD = 14                                  # line spacing inside a paragraph (gap ≈ 0.27 × size)
COURSE = ROOT / "data" / "samples" / "cours_modeles_du_monde.pdf"


@pytest.fixture(autouse=True)
def no_clip(monkeypatch, tmp_settings):
    from assistant.core.ingestion import layout

    tmp_settings.raw["layout"]["enabled"] = False         # P1-T14 does not depend on the switch

    def boom(*a, **k):
        raise AssertionError("SigLIP 2 must not be called")

    monkeypatch.setattr(layout, "classify_regions", boom)


def _extract(tmp_path: Path, pages: list, name: str = "t.pdf"):
    path = tmp_path / name
    c = canvas.Canvas(str(path), pagesize=(W, H))
    for draw in pages:
        draw(c)
        c.showPage()
    c.save()
    analysis = analyze_pdf(path, tmp_path / "previews", parallel=False)
    classification = classify_pdf(path, analysis)
    return extract_text_layer(path, analysis, classification, doc_id="doc", parallel=False), classification


def _lines(c, x: float, y: float, lines: list[str], font: str = "Helvetica", size: float = BODY,
           lead: float = LEAD) -> float:
    c.setFont(font, size)
    for i, line in enumerate(lines):
        c.drawString(x, y - lead * i, line)
    return y - lead * len(lines)


def _filler(c, y: float = 200) -> None:
    """Body text so that the body size is BODY on every page."""
    _lines(c, 60, y, ["Texte de remplissage pour fixer la taille du corps du document entier, page après page."] * 3)


def _by_type(tl, type_: str) -> list:
    return [b for b in tl.blocks if b.type == type_]


# --- headings, paragraphs, bold, French ---------------------------------------------------------------

def page_headings_1(c):
    _lines(c, 60, 780, ["Chapitre 1 : La photosynthèse"], "Helvetica-Bold", 20)
    _lines(c, 60, 740, ["La photosynthèse transforme l’énergie lumineuse en énergie chimique dans les",
                        "chloroplastes des cellules végétales, grâce à la chlorophylle et à l’eau puisée",
                        "par les racines."])
    _lines(c, 60, 680, ["Un second paragraphe commence ici, séparé du premier par un grand écart, et il",
                        "continue sur une deuxième ligne."])
    _lines(c, 60, 630, ["1.1 La phase claire"], "Helvetica-Bold", 14)
    _lines(c, 60, 600, ["Elle a lieu dans les thylakoïdes « en présence de lumière » et libère l’oxygène."])
    c.setFont("Helvetica", BODY)
    t = c.beginText(60, 570)
    t.textOut("La ")
    t.setFont("Helvetica-Bold", BODY)
    t.textOut("chlorophylle")
    t.setFont("Helvetica", BODY)
    t.textOut(" absorbe la lumière rouge et bleue.")
    c.drawText(t)
    _filler(c)


def page_headings_2(c):
    _lines(c, 60, 780, ["Chapitre 2 : Le cycle de Calvin"], "Helvetica-Bold", 20)
    _lines(c, 60, 740, ["Le cycle de Calvin fixe le dioxyde de carbone dans le stroma du chloroplaste."])
    _lines(c, 60, 700, ["2.1 Les enzymes"], "Helvetica-Bold", 14)
    _filler(c, 650)


def test_headings_paragraphs_bold_french(tmp_path):
    tl, _ = _extract(tmp_path, [page_headings_1, page_headings_2])
    assert tl.body_size == BODY and tl.heading_sizes == [20, 14]
    heads = [(b.page, b.level, b.text) for b in _by_type(tl, "heading")]
    assert heads == [(1, 1, "Chapitre 1 : La photosynthèse"), (1, 2, "1.1 La phase claire"),
                     (2, 1, "Chapitre 2 : Le cycle de Calvin"), (2, 2, "2.1 Les enzymes")]
    paras = [b.text for b in _by_type(tl, "paragraph") if b.page == 1]
    assert paras[0] == ("La photosynthèse transforme l'énergie lumineuse en énergie chimique dans les "
                        "chloroplastes des cellules végétales, grâce à la chlorophylle et à l'eau puisée par les racines.")
    assert paras[1].startswith("Un second paragraphe") and paras[1].endswith("deuxième ligne.")
    assert "« en présence de lumière »" in paras[2] and "l'oxygène" in paras[2]       # ’ → ' (P1-T05)
    assert paras[3] == "La **chlorophylle** absorbe la lumière rouge et bleue."
    first = _by_type(tl, "paragraph")[0]
    assert first.extractor == "pdfplumber" and first.confidence == 1.0 and first.page == 1
    assert first.language == "fr" and first.section_path == ["Chapitre 1 : La photosynthèse"]
    assert first.bbox and 60 <= first.bbox[0] < 61 and 90 < first.bbox[1] < 100    # points, top-left origin
    p2 = [b for b in tl.blocks if b.page == 2]
    assert p2[1].section_path == ["Chapitre 2 : Le cycle de Calvin"]
    assert [b.id for b in p2[:2]] == ["doc:p2:b0", "doc:p2:b1"]


# --- lists, formula, hyphen ---------------------------------------------------------------------------

def _vera() -> str:
    """Bitstream Vera (shipped with reportlab): its '•' has a Unicode mapping, Helvetica's comes out as
    '(cid:127)' in pdfplumber."""
    import os

    import reportlab
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    if "Vera" not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont("Vera", os.path.join(os.path.dirname(reportlab.__file__), "fonts", "Vera.ttf")))
    return "Vera"


def page_lists(c):
    font = _vera()
    _lines(c, 60, 780, ["Les étapes à connaître :"], font)
    _lines(c, 60, 755, ["• Absorption de la lumière par les pigments", "– Photolyse de l’eau"], font)
    _lines(c, 60, 700, ["1. Fixation du CO2", "2. Réduction en sucres", "a) cas des plantes C4"], font)
    _lines(c, 60, 630, ["E = m × c^2 + a ÷ b"], font)
    _lines(c, 60, 600, ["Cette relation est une simple illustration de la formule écrite au-dessus, rien de",
                        "plus. La connais-", "sance des étapes suffit pour l’examen."], font)
    _lines(c, 60, 400, ["Texte de remplissage pour fixer la taille du corps du document entier."] * 3, font)


def test_lists_formula_hyphen(tmp_path):
    tl, _ = _extract(tmp_path, [page_lists])
    lists = [b.text for b in _by_type(tl, "list")]
    assert lists == ["- Absorption de la lumière par les pigments\n- Photolyse de l'eau",
                     "1. Fixation du CO2\n2. Réduction en sucres\na) cas des plantes C4"]
    assert [b.text for b in _by_type(tl, "formula")] == ["E = m × c^2 + a ÷ b"]
    para = next(b.text for b in _by_type(tl, "paragraph") if b.text.startswith("Cette relation"))
    assert "La connais-sance des étapes" in para                                    # hyphen kept (P1-T17)


def test_greek_formula(tmp_path):
    font = Path("C:/Windows/Fonts/arial.ttf")
    if not font.exists():
        pytest.skip("Arial (Greek glyphs) not available")
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    pdfmetrics.registerFont(TTFont("ArialTest", str(font)))

    def page(c):
        _lines(c, 60, 780, ["Le rendement s’écrit ainsi :"], "ArialTest")
        _lines(c, 60, 750, ["η = Σ α_i · β_i ≤ 1"], "ArialTest")
        _lines(c, 60, 400, ["Texte de remplissage pour fixer la taille du corps du document entier."] * 3, "ArialTest")

    tl, _ = _extract(tmp_path, [page])
    assert [b.text for b in _by_type(tl, "formula")] == ["η = Σ α_i · β_i ≤ 1"]


# --- tables -------------------------------------------------------------------------------------------

def page_table(c):
    _lines(c, 60, 780, ["Le tableau suivant résume les deux phases :"])
    x0, x1, x2, x3 = 60, 200, 340, 480
    ys = [760, 738, 716, 694]
    c.setFont("Helvetica-Bold", 10)
    for x, t in zip((x0, x1, x2), ("Étape", "Lieu", "Produit")):
        c.drawString(x + 5, ys[0] - 15, t)
    c.setFont("Helvetica", 10)
    for x, t in zip((x0, x1, x2), ("Phase claire", "Thylakoïdes", "ATP | NADPH")):
        c.drawString(x + 5, ys[1] - 15, t)
    c.drawString(x0 + 5, ys[2] - 15, "Commun aux deux phases")   # merged over the first two columns
    c.drawString(x2 + 5, ys[2] - 15, "Glucose")
    for y in ys:
        c.line(x0, y, x3, y)
    for x in (x0, x2, x3):
        c.line(x, ys[0], x, ys[3])
    c.line(x1, ys[0], x1, ys[2])                                   # no column line in the last row
    _filler(c, 600)


def test_table_markdown_with_header_and_merged_cell(tmp_path):
    tl, _ = _extract(tmp_path, [page_table])
    tables = _by_type(tl, "table")
    assert len(tables) == 1
    assert tables[0].text == ("| **Étape** | **Lieu** | **Produit** |\n"
                              "| --- | --- | --- |\n"
                              "| Phase claire | Thylakoïdes | ATP \\| NADPH |\n"
                              "| Commun aux deux phases | Commun aux deux phases | Glucose |")
    assert tables[0].bbox and tables[0].bbox[0] == pytest.approx(60, abs=1)
    assert not any("Thylakoïdes" in b.text for b in tl.blocks if b.type != "table")   # not read twice


def test_table_markdown_vertical_merge():
    words = [Word(text=t, x0=x + 2, x1=x + 30, top=y + 2, bottom=y + 12, size=10, bold=False)
             for t, x, y in [("A", 0, 0), ("B", 100, 0), ("Haut", 0, 20), ("c", 100, 20), ("d", 100, 40)]]
    cells = [(0, 0, 100, 20), (100, 0, 200, 20), (0, 20, 100, 60), (100, 20, 200, 40), (100, 40, 200, 60)]
    assert table_markdown(cells, words, TextParams()) == "| A | B |\n| --- | --- |\n| Haut | c |\n| Haut | d |"


# --- figure zones, boxes, columns ---------------------------------------------------------------------

def page_figure_and_box(c):
    _lines(c, 60, 780, ["Le schéma ci-dessous relie la lumière, la chlorophylle et le glucose produit."])
    c.setFont("Helvetica", 9)
    for i, label in enumerate(["Lumière", "Chlorophylle", "Glucose"]):
        x = 70 + 170 * i
        c.rect(x, 640, 110, 50)
        c.drawString(x + 10, 662, label)
        if i:
            c.line(x - 60, 665, x - 2, 665)
    c.rect(240, 550, 110, 50)
    c.drawString(250, 572, "Stroma")
    c.line(295, 640, 295, 602)
    c.rect(60, 380, 460, 64)                                       # "À retenir" box
    _lines(c, 70, 426, ["À retenir"], "Helvetica-Bold", BODY)
    _lines(c, 70, 404, ["La chlorophylle absorbe le rouge et le bleu ; elle réfléchit le vert.",
                        "Le stroma accueille le cycle de Calvin."])
    _filler(c, 300)


def test_figure_labels_skipped_and_box_is_one_important_block(tmp_path):
    tl, classification = _extract(tmp_path, [page_figure_and_box])
    assert classification.pages[0].page_class == "MIXED" and len(classification.pages[0].figures) == 1
    text = "\n".join(b.text for b in tl.blocks)
    for label in ("Lumière", "Chlorophylle", "Glucose", "Stroma"):
        assert label not in text, label
    box = [b for b in tl.blocks if b.important]
    assert len(box) == 1 and box[0].type == "paragraph"
    assert box[0].text == ("**À retenir**\n\nLa chlorophylle absorbe le rouge et le bleu ; elle réfléchit le vert. "
                           "Le stroma accueille le cycle de Calvin.")
    assert not _by_type(tl, "heading")                              # the bold box title is not a heading


def page_columns(c):
    _lines(c, 60, 780, ["Deux colonnes"], "Helvetica-Bold", 16)
    _lines(c, 60, 740, ["gauche un texte de la", "gauche colonne qui", "gauche continue ici."])
    _lines(c, 320, 740, ["droite un autre texte", "droite dans la colonne", "droite qui finit là."])
    _filler(c, 400)


def test_two_columns_never_mixed(tmp_path):
    tl, _ = _extract(tmp_path, [page_columns])
    paras = [b.text for b in _by_type(tl, "paragraph") if "gauche" in b.text or "droite" in b.text]
    assert paras == ["gauche un texte de la gauche colonne qui gauche continue ici.",
                     "droite un autre texte droite dans la colonne droite qui finit là."]


def test_only_text_and_mixed_pages_are_read(tmp_path):
    def scanned(c):
        c.setFont("Helvetica", 11)
        c.drawString(60, 780, "Page 2")

    tl, classification = _extract(tmp_path, [page_headings_2, scanned])
    assert [p.page_class for p in classification.pages] == ["TEXT", "SCANNED"]
    assert tl.pages == [1] and all(b.page == 1 for b in tl.blocks)


# --- units --------------------------------------------------------------------------------------------

def _w(text, x0, top, size=10, bold=False):
    return Word(text=text, x0=x0, x1=x0 + 6 * len(text), top=top, bottom=top + size, size=size, bold=bold)


def test_render_bold_runs_and_punctuation():
    words = [_w("C'est", 0, 0), _w("de", 40, 0), _w("la", 60, 0), _w("planification", 80, 0, bold=True),
             _w("par", 170, 0, bold=True), _w("modèle", 200, 0, bold=True)]
    line = words_to_lines(words + [Word(text=".", x0=236, x1=239, top=0, bottom=10, size=10, bold=False)],
                          TextParams())[0]
    assert render(line.words) == "C'est de la **planification par modèle**."


def test_sub_and_superscripts():
    words = [_w("z", 0, 100, 10.5), Word(text="t", x0=6.2, x1=8.5, top=107, bottom=115.5, size=8.5, bold=False),
             _w("et", 20, 100, 10.5), _w("x", 40, 200, 10.5),
             Word(text="2", x0=46.2, x1=50, top=196, bottom=204.5, size=8.5, bold=False)]
    lines = words_to_lines(words, TextParams())
    assert [render(l.words) for l in lines] == ["z_t et", "x^2"]


def test_is_formula():
    p = TextParams()
    assert is_formula("x² + y² = z²", p) and is_formula("∑ αᵢ ≤ 1", p)
    assert not is_formula("Le rendement est de 30 % = faible.", p)
    assert not is_formula("La photosynthèse produit du glucose.", p)


# --- the real course ----------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def course_pdf():
    if not COURSE.exists():
        pytest.skip(f"{COURSE} not found")
    return COURSE


def test_real_course_page_4(course_pdf, tmp_path):
    analysis = analyze_pdf(course_pdf, tmp_path / "previews", parallel=False)
    classification = classify_pdf(course_pdf, analysis)
    tl = extract_text_layer(course_pdf, analysis, classification, doc_id="cours", parallel=False)
    assert tl.body_size == 10.5
    p4 = [b for b in tl.blocks if b.page == 4]
    assert (p4[0].type, p4[0].level, p4[0].text) == ("heading", 2, "2. L'architecture de LeCun")
    assert p4[1].type == "paragraph" and p4[1].text.startswith("Dans sa vision d'une intelligence autonome")
    assert p4[1].text.endswith("composee de plusieurs modules.")
    table = next(b for b in p4 if b.type == "table")
    assert table.text.startswith("| **Module** | **Role** |\n| --- | --- |\n| Acteur | Propose des **sequences d'actions** candidates |")
    assert "| Perception, memoire, configurateur |" in table.text
    box = next(b for b in p4 if b.important)
    assert box.text.startswith("**A retenir**\n\nActeur propose, modele du monde predit")
    text = "\n".join(b.text for b in p4 if b.type != "table")
    for label in ("Perception", "etat initial s0", "on garde la sequence", "Memoire a court terme"):
        assert label not in text, label
    p7 = next(b for b in tl.blocks if b.page == 7 and b.type == "list")
    assert "discret z_t." in p7.text and "(h_t, z_t)" in p7.text
