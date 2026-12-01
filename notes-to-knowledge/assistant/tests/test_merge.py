"""P1-T17 (light version, decision 008): merge of the blocks of all pages. No API: hand-built blocks, French text."""

import pytest

from assistant.core.ingestion.pdf.merge import (is_page_number, mark_important, merge_document, regular_level,
                                                repeat_key, starts_with_marker)
from assistant.core.models import Block

SECRET = "SECRET-DEBUG-7f3a"                    # put in every debug: must never reach any text


def _b(page: int, n: int, type_: str, text: str, level: int | None = None, *, bbox=None, lang="fr") -> Block:
    return Block(id=f"d:p{page}:b{n}", type=type_, text=text, level=level, page=page, bbox=bbox, extractor="vlm",
                 language=lang, debug={"model": "super-vl", "raw": SECRET, "labels": SECRET})


def _course() -> list[Block]:
    """3 pages as Super VL gives them: irregular heading levels, footers on some pages only, a paragraph split
    between pages 2 and 3, blocks without bbox."""
    return [
        _b(1, 0, "heading", "Biologie végétale – La photosynthèse", 1),
        _b(1, 1, "heading", "Chapitre 1 : Introduction", 2),
        _b(1, 2, "paragraph", "La **photosynthèse** transforme l’énergie lumineuse en énergie chimique."),
        _b(1, 3, "heading", "1.1 Où a lieu la photosynthèse ?", 3),
        _b(1, 4, "paragraph", "Dans les « chloroplastes » des cellules des feuilles."),
        _b(1, 5, "paragraph", "Université — Cours de biologie végétale page 1"),
        _b(2, 0, "heading", "Chapitre 2 : Les étapes en détail", 1),           # Super VL: # on this page
        _b(2, 1, "heading", "Diapo 7 : à retenir pour l'examen", 2),
        _b(2, 2, "heading", "2.1 La phase lumineuse", 2),
        _b(2, 3, "paragraph", "L’énergie lumineuse est captée par la chlorophylle, ce qui libère du dioxygène et"),
        _b(2, 4, "paragraph", "Université — Cours de biologie végétale page 2"),
        _b(3, 0, "paragraph", "produit de l’ATP et du NADPH utilisés ensuite par le cycle de Calvin."),
        _b(3, 1, "heading", "2.2 Le cycle de Calvin", 2),
        _b(3, 2, "paragraph", "Il fixe le CO2 de l’air."),
        _b(3, 3, "paragraph", "3 / 3"),
    ]


def test_headers_footers_removed_title_kept():
    res = merge_document(_course(), doc_id="d")
    removed = {r.id: r.reason for r in res.removed}
    assert removed == {"d:p1:b5": "numéro de page", "d:p2:b4": "numéro de page", "d:p3:b3": "numéro de page"}
    assert res.title == "Biologie végétale – La photosynthèse"
    assert res.blocks[0].text == "Biologie végétale – La photosynthèse" and res.blocks[0].level == 1
    assert not any("Université" in b.text for b in res.blocks)
    assert res.blocks_in == 15 and res.language == "fr"


def test_repeated_footer_without_page_number_removed_on_two_pages():
    blocks = [_b(1, 0, "heading", "Cours de biologie", 1), _b(1, 1, "paragraph", "Le stroma est un liquide."),
              _b(1, 2, "paragraph", "Université de Lyon — L2 SVT 2026"),
              _b(2, 0, "paragraph", "La chlorophylle capte la lumière."),
              _b(2, 1, "paragraph", "Université de Lyon — L2 SVT 2026")]
    res = merge_document(blocks, doc_id="d")
    assert [r.reason for r in res.removed] == ["en-tête ou pied de page répété sur 2 pages"] * 2
    assert [b.text for b in res.blocks] == ["Cours de biologie", "Le stroma est un liquide.",
                                            "La chlorophylle capte la lumière."]


def test_repeated_text_not_at_the_edge_is_kept(tmp_settings):
    tmp_settings.raw["merge"]["edge_blocks"] = 1
    same = "Voir la figure ci-dessus."
    blocks = [_b(p, k, "paragraph", t) for p in (1, 2)
              for k, t in enumerate([f"Début de la page {'un' if p == 1 else 'deux'}.", same,
                                     f"Fin de la page {'un' if p == 1 else 'deux'}."])]
    res = merge_document(blocks, doc_id="d")
    assert res.removed == [] and sum(b.text == same for b in res.blocks) == 2


def test_repeated_heading_is_never_removed_unless_it_is_the_title():
    blocks = [_b(1, 0, "heading", "Modèles du monde", 1), _b(1, 1, "paragraph", "Introduction du cours."),
              _b(1, 2, "heading", "A retenir", 2), _b(2, 0, "heading", "Modèles du monde", 1),
              _b(2, 1, "paragraph", "Un modèle prédit les conséquences."), _b(2, 2, "heading", "A retenir", 2)]
    res = merge_document(blocks, doc_id="d")
    assert [(r.id, r.reason) for r in res.removed] == [("d:p2:b0", "titre du document répété")]
    assert [b.text for b in res.blocks].count("A retenir") == 2


def test_blocks_without_bbox_use_their_position_only():
    blocks = [_b(1, 0, "paragraph", "Paragraphe 3", bbox=None), _b(1, 1, "paragraph", "→ Dreamer V3 soutient l’idée."),
              _b(1, 2, "paragraph", "page 1", bbox=(40.0, 30.0, 90.0, 40.0)),     # wrong bbox (top), but last block
              _b(2, 0, "paragraph", "→ Une comparaison avec JEPA."), _b(2, 1, "paragraph", "p. 2", bbox=None)]
    res = merge_document(blocks, doc_id="d")
    assert [r.text for r in res.removed] == ["page 1", "p. 2"]


def test_paragraph_split_between_pages_is_joined_text_only():
    res = merge_document(_course(), doc_id="d")
    [j] = res.joined
    assert (j.into, j.absorbed, j.pages) == ("d:p2:b3", "d:p3:b0", (2, 3))
    joined = next(b for b in res.blocks if b.debug.get("joined"))
    assert joined.text == ("L’énergie lumineuse est captée par la chlorophylle, ce qui libère du dioxygène et "
                           "produit de l’ATP et du NADPH utilisés ensuite par le cycle de Calvin.")
    assert joined.page == 2 and joined.debug["joined"] == {"from": "d:p3:b0", "page": 3}
    assert not any(b.debug.get("provisional_id") == "d:p3:b0" for b in res.blocks)


@pytest.mark.parametrize("first, second", [
    ("La photosynthèse a lieu dans les chloroplastes.", "puis le cycle de Calvin fixe le CO2."),   # ends a sentence
    ("Les deux étapes sont :", "la phase lumineuse et le cycle de Calvin."),                       # colon
    ("La photosynthèse a lieu dans les chloroplastes et", "Le cycle de Calvin fixe le CO2."),      # uppercase
])
def test_no_join_when_the_sentence_ends_or_the_next_page_starts_a_new_one(first, second):
    res = merge_document([_b(1, 0, "paragraph", first), _b(2, 0, "paragraph", second)], doc_id="d")
    assert res.joined == [] and len(res.blocks) == 2


def test_join_accented_lowercase_and_cut_word():
    res = merge_document([_b(1, 0, "paragraph", "La chlorophylle absorbe le rouge et"),
                          _b(2, 0, "paragraph", "« également » le bleu.")], doc_id="d")
    assert res.blocks[0].text == "La chlorophylle absorbe le rouge et « également » le bleu."
    res = merge_document([_b(1, 0, "paragraph", "La connais-"), _b(2, 0, "paragraph", "sance du cours.")], doc_id="d")
    assert res.blocks[0].text == "La connais-sance du cours."         # hyphen kept (decision 008: not seen in reality)


def test_regular_levels_and_section_paths_across_pages():
    res = merge_document(_course(), doc_id="d")
    heads = [(b.text, b.level, b.debug.get("model_level")) for b in res.blocks if b.type == "heading"]
    assert heads == [("Biologie végétale – La photosynthèse", 1, None), ("Chapitre 1 : Introduction", 2, 2),
                     ("1.1 Où a lieu la photosynthèse ?", 3, 3), ("Chapitre 2 : Les étapes en détail", 2, 1),
                     ("Diapo 7 : à retenir pour l'examen", 3, 2), ("2.1 La phase lumineuse", 3, 2),
                     ("2.2 Le cycle de Calvin", 3, 2)]
    path = {b.text[:20]: b.section_path for b in res.blocks}
    assert path["Biologie végétale – "] == ["Biologie végétale – La photosynthèse"]
    assert path["La **photosynthèse**"] == ["Chapitre 1 : Introduction"]               # title out of the path
    assert path["Dans les « chloropla"] == ["Chapitre 1 : Introduction", "1.1 Où a lieu la photosynthèse ?"]
    assert path["2.1 La phase lumineu"] == ["Chapitre 2 : Les étapes en détail", "2.1 La phase lumineuse"]
    assert path["Il fixe le CO2 de l’"] == ["Chapitre 2 : Les étapes en détail", "2.2 Le cycle de Calvin"]


def test_chapter_written_one_level_too_deep_is_not_nested_in_the_previous_chapter():
    """cours_modeles_du_monde.pdf with transcribe-v4: p. 3 chapter in #, p. 4 chapter in ##."""
    blocks = [_b(1, 0, "heading", "Modeles du monde", 1),
              _b(3, 0, "heading", "1. Modele du monde : le principe", 1), _b(3, 1, "heading", "Pourquoi c'est utile", 2),
              _b(4, 0, "heading", "2. L'architecture de LeCun", 2), _b(4, 1, "heading", "A retenir", 3),
              _b(4, 2, "paragraph", "Acteur propose, modèle prédit."),
              _b(8, 0, "heading", "5 (suite). Les techniques de robustesse", 1),
              _b(8, 1, "heading", "Acteur et critique", 2)]
    paths = [b.section_path for b in merge_document(blocks, doc_id="d").blocks]
    assert paths[1:] == [["1. Modele du monde : le principe"],
                         ["1. Modele du monde : le principe", "Pourquoi c'est utile"],
                         ["2. L'architecture de LeCun"], ["2. L'architecture de LeCun", "A retenir"],
                         ["2. L'architecture de LeCun", "A retenir"],
                         ["5 (suite). Les techniques de robustesse"],
                         ["5 (suite). Les techniques de robustesse", "Acteur et critique"]]


def test_regular_level_rules(tmp_settings):
    kw = {"chapitre", "partie", "td", "annexe", "module"}
    assert regular_level("Chapitre 3 : Bilan", 1, 1, kw) == 2
    assert regular_level("**TD n°3 : la respiration**", 1, 1, kw) == 2
    assert regular_level("Partie II", 3, 1, kw) == 2 and regular_level("Annexe A", 2, 1, kw) == 2
    assert regular_level("Module de cout", 1, 1, kw) == 2        # unnumbered: offset 0 from the page's smallest level
    assert regular_level("Module de cout", 2, 1, kw) == 3        # ...a keyword without a number is not a chapter
    assert regular_level("3.1 Équation bilan", 1, 1, kw) == 3 and regular_level("1.2.3 Détail", 1, 1, kw) == 4
    assert regular_level("2. L'architecture de LeCun", 3, 1, kw) == 2


def test_page_number_and_repeat_key():
    for t in ("3", "page 3", "Page 12", "p. 3", "3 / 13", "Cours - Modeles du monde : DreamerV3 et JEPA\nPage 7",
              "Université — Cours de biologie végétale page 2", "**12/40**"):
        assert is_page_number(t), t
    for t in ("Voir page 3.", "Exercice 2. Où se déroule la glycolyse ?", "6 CO2 + 6 H2O", "2 ATP contre 36 ATP", ""):
        assert not is_page_number(t), t
    assert repeat_key("Cours – Modèles du monde **Page 3**") == repeat_key("cours – modeles du monde page 12")


def test_final_ids_and_debug_never_in_text():
    res = merge_document(_course(), doc_id="d")
    assert [b.id for b in res.blocks if b.page == 3] == ["d:p3:b0", "d:p3:b1"]
    assert [b.id for b in res.blocks if b.page == 2][:2] == ["d:p2:b0", "d:p2:b1"]
    assert all(b.debug["provisional_id"].startswith("d:p") for b in res.blocks)
    assert all(SECRET not in b.text for b in res.blocks)
    assert all(SECRET not in " ".join(b.section_path) for b in res.blocks)
    assert SECRET not in (res.title or "") and all(SECRET not in r.text for r in res.removed)


def test_input_is_not_mutated_and_empty_input():
    blocks = _course()
    before = [b.model_dump() for b in blocks]
    merge_document(blocks, doc_id="d")
    assert [b.model_dump() for b in blocks] == before
    res = merge_document([], doc_id="d")
    assert res.blocks == [] and res.title is None and res.language == "unknown"


# --- important (decision 009) --------------------------------------------------------------------------

MARKERS = ["a retenir", "retenir", "a savoir", "definition", "point cle", "essentiel"]


def test_block_starting_with_a_marker_is_important():
    res = merge_document([_b(1, 0, "heading", "Modèles du monde", 1),
                          _b(1, 1, "paragraph", "**À retenir** : le modèle du monde prédit les conséquences."),
                          _b(1, 2, "paragraph", "**Point clé pour ce cours** : DreamerV3 reconstruit."),
                          _b(1, 3, "paragraph", "Définition : un autotrophe produit sa matière organique."),
                          _b(1, 4, "paragraph", "Attention : ne pas confondre photosynthèse et respiration."),
                          _b(1, 5, "paragraph", "Il faut retenir que la lumière est captée.")], doc_id="d")
    assert [b.important for b in res.blocks] == [False, True, True, True, False, False]
    assert res.blocks[1].debug["important_by"] == "a retenir" and res.blocks[2].debug["important_by"] == "point cle"


def test_marker_heading_makes_its_section_important_until_the_next_heading():
    blocks = [_b(1, 0, "heading", "2. L'architecture de LeCun", 2),
              _b(1, 1, "paragraph", "Fonctionnement : la perception donne l'état initial."),
              _b(1, 2, "heading", "A retenir", 3),
              _b(1, 3, "paragraph", "Acteur propose, modèle du monde prédit."),
              _b(1, 4, "list", "- coût intrinsèque\n- critique"),
              _b(1, 5, "heading", "3. JEPA", 2),
              _b(1, 6, "paragraph", "JEPA prédit des représentations.")]
    assert mark_important(blocks, MARKERS) == 3
    assert [b.important for b in blocks] == [False, False, True, True, True, False, False]
    assert blocks[3].debug["important_by"] == "section"


def test_starts_with_marker_folds_accents_and_markdown_and_needs_a_word_boundary():
    assert starts_with_marker("**À SAVOIR** — la chlorophylle", MARKERS) == "a savoir"
    assert starts_with_marker("Essentiel : retenir ceci", MARKERS) == "essentiel"
    assert starts_with_marker("Essentiellement, la plante…", MARKERS) is None
    assert starts_with_marker("La définition suivante", MARKERS) is None

