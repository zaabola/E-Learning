"""P1-T06: text / Markdown → Document IR (no API calls)."""

from assistant.core.ingestion.text import extract_text_file, markdown_to_blocks

FORMULA = r"6CO_2 + 6H_2O \xrightarrow{\text{lumière}} C_6H_{12}O_6 + 6O_2"

COURS_MD = f"""# Biologie végétale

Introduction au cours : l’énergie « lumineuse » est captée par les feuilles.

## Chapitre 2 : la photosynthèse

### 2.1 Les étapes

- la lumière est captée par la **chlorophylle** ;
- l’eau est décomposée ;
  - libération de dioxygène
- le glucose est fabriqué.

La réaction s’écrit $C_6H_{{12}}O_6$ dans le texte.

$$
{FORMULA}
$$

### 2.2 Bilan

| Entrée | Sortie |
|--------|--------|
| CO₂ + eau | glucose + O₂ |

```python
energie  =  lumiere   # alignement gardé
```

## Chapitre 3 : la respiration

Les mitochondries libèrent l’énergie du glucose.
"""


def _md_ir():
    return extract_text_file("doc1", "nb1", "cours.md", COURS_MD.encode("utf-8"), "markdown")


def test_markdown_course_blocks_and_types():
    ir = _md_ir()
    types = [b.type for b in ir.blocks]
    assert types == ["heading", "paragraph", "heading", "heading", "list", "paragraph", "formula",
                     "heading", "table", "code", "heading", "paragraph"]
    assert [b.level for b in ir.blocks if b.type == "heading"] == [1, 2, 3, 3, 2]
    assert ir.title == "Biologie végétale" and ir.kind == "markdown" and ir.language == "fr"
    assert [b.id for b in ir.blocks[:3]] == ["doc1:b0", "doc1:b1", "doc1:b2"]


def test_markdown_whole_list_table_and_code():
    blocks = _md_ir().blocks
    lst = next(b for b in blocks if b.type == "list")
    assert lst.text.splitlines() == ["- la lumière est captée par la **chlorophylle** ;", "- l'eau est décomposée ;",
                                     "  - libération de dioxygène", "- le glucose est fabriqué."]
    table = next(b for b in blocks if b.type == "table")
    assert table.text.splitlines()[0] == "| Entrée | Sortie |" and "glucose + O₂" in table.text
    code = next(b for b in blocks if b.type == "code")
    assert code.text == "energie  =  lumiere   # alignement gardé"       # spaces not collapsed in code


def test_markdown_section_paths():
    by_text = {b.text: b for b in _md_ir().blocks}
    assert by_text["Biologie végétale"].section_path == ["Biologie végétale"]
    assert by_text["2.1 Les étapes"].section_path == \
        ["Biologie végétale", "Chapitre 2 : la photosynthèse", "2.1 Les étapes"]
    table = next(b for b in by_text.values() if b.type == "table")
    assert table.section_path == ["Biologie végétale", "Chapitre 2 : la photosynthèse", "2.2 Bilan"]
    last = by_text["Les mitochondries libèrent l'énergie du glucose."]
    assert last.section_path == ["Biologie végétale", "Chapitre 3 : la respiration"]


def test_latex_formula_kept_intact():
    blocks = _md_ir().blocks
    assert next(b for b in blocks if b.type == "formula").text == FORMULA
    inline = next(b for b in blocks if b.type == "paragraph" and "$" in b.text)
    assert "$C_6H_{12}O_6$" in inline.text


def test_markdown_to_blocks_for_a_vision_page():
    blocks = markdown_to_blocks("## 2.3 Suite\n\nLe cycle de Calvin fixe le CO₂.", doc_id="d", extractor="vlm",
                                page=4, section_path=["Biologie végétale", "Chapitre 2"])
    assert [b.id for b in blocks] == ["d:p4:b0", "d:p4:b1"]
    assert all(b.page == 4 and b.extractor == "vlm" for b in blocks)
    assert blocks[1].section_path == ["Biologie végétale", "2.3 Suite"]


TXT = """CHAPITRE 2

1.2 La photosynthèse

La photosynthèse transforme l’énergie lumineuse en énergie chimique. Elle a lieu dans les chloroplastes des cellules végétales.

Les étapes sont les suivantes :

- captage de la lumière
- fabrication du glucose

Définition :

La chlorophylle est le pigment vert des plantes.

Partie II

Le cœur de la cellule est le noyau.
"""


def test_plain_text_cp1252_accents():
    ir = extract_text_file("doc2", "nb1", "cours.txt", TXT.encode("cp1252"), "text")
    assert ir.kind == "text" and ir.language == "fr"
    joined = "\n".join(b.text for b in ir.blocks)
    for s in ("énergie chimique", "chloroplastes", "cellules végétales", "Le cœur de la cellule"):
        assert s in joined


def test_plain_text_utf16_with_bom():
    ir = extract_text_file("doc3", "nb1", "cours.txt", TXT.encode("utf-16"), "text")
    assert ir.blocks[2].text.startswith("La photosynthèse transforme l'énergie")


def test_plain_text_headings_and_paths():
    blocks = extract_text_file("doc2", "nb1", "cours.txt", TXT.encode("cp1252"), "text").blocks
    headings = [(b.text, b.level) for b in blocks if b.type == "heading"]
    assert headings == [("CHAPITRE 2", 1), ("1.2 La photosynthèse", 2), ("Définition :", 3), ("Partie II", 1)]
    para = blocks[2]
    assert para.type == "paragraph" and para.section_path == ["CHAPITRE 2", "1.2 La photosynthèse"]
    assert blocks[-1].section_path == ["Partie II"]
    assert next(b for b in blocks if b.type == "list").text == "- captage de la lumière\n- fabrication du glucose"


def test_long_sentence_ending_with_colon_stays_a_paragraph():
    blocks = extract_text_file("doc2", "nb1", "cours.txt", TXT.encode("cp1252"), "text").blocks
    b = next(b for b in blocks if b.text == "Les étapes sont les suivantes :")
    assert b.type == "paragraph"


def test_figure_quote_becomes_figure_description():
    md = ("## Schéma\n\n> **Figure :** deux boîtes « Entrée » et « Sortie » reliées par une flèche →.\n\n"
          "> **figure:** second schéma\n> sur deux lignes.\n\n> Une citation ordinaire.\n")
    blocks = markdown_to_blocks(md, doc_id="d", extractor="vlm")
    assert [b.type for b in blocks] == ["heading", "figure_description", "figure_description", "paragraph"]
    assert blocks[1].text == "deux boîtes « Entrée » et « Sortie » reliées par une flèche →."
    assert blocks[2].text == "second schéma\nsur deux lignes."
    assert blocks[1].section_path == ["Schéma"]
    assert blocks[3].text == "Une citation ordinaire."
