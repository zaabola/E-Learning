"""P1-T05: normalization, language detection, folding (no API calls)."""

from assistant.core.ingestion import normalize
from assistant.core.ingestion.normalize import detect_language, document_language, fold, normalize_text
from assistant.core.models import Block

FR = "La photosynthèse permet aux plantes de transformer l’énergie lumineuse en énergie chimique."
EN = "Photosynthesis allows plants to turn light energy into chemical energy stored as glucose."


def _block(text: str, lang="unknown") -> Block:
    return Block(id="d:b0", type="paragraph", text=text, extractor="test", language=lang)


def test_ligatures_expanded_but_oe_kept():
    assert normalize_text("la ﬁgure ﬂotte, ﬀ ﬃ ﬄ") == "la figure flotte, ff ffi ffl"
    assert normalize_text("le cœur et l’ex æquo") == "le cœur et l'ex æquo"


def test_non_breaking_spaces_become_spaces():
    assert normalize_text("Pourquoi ? Car : 10 000 €") == "Pourquoi ? Car : 10 000 €"


def test_quotes_and_apostrophes_unified():
    assert normalize_text("L’élève a dit “oui” ‘ok’") == "L'élève a dit \"oui\" 'ok'"
    assert normalize_text("« Très bien »") == "« Très bien »"           # French guillemets kept
    assert normalize_text("x − 1, auto‐école — fin") == "x - 1, auto-école — fin"


def test_newlines_kept_in_lists_and_tables():
    src = ("Chapitre 2\r\n\r\n\r\n\r\n- premier   point\n  - sous-point\t\tdétail   \n- second\n\n"
           "| a  |  b |\n|---|---|\n| 1 | 2 |")
    assert normalize_text(src) == ("Chapitre 2\n\n- premier point\n  - sous-point détail\n- second\n\n"
                                   "| a | b |\n|---|---|\n| 1 | 2 |")


def test_control_and_invisible_chars_removed():
    assert normalize_text("pho­to​syn\x07thèse﻿") == "photosynthèse"
    assert normalize_text("élève") == "élève"                        # NFC


def test_french_text_is_fr():
    assert detect_language(FR) == "fr"


def test_english_text_is_en():
    assert detect_language(EN) == "en"


def test_short_text_is_unknown():
    assert detect_language("Oui, d’accord.") == "unknown"
    assert detect_language("12 + 34 = 46 ; 7 × 8") == "unknown"


def test_document_language_majority_and_mixed():
    assert document_language([_block(FR), _block(FR), _block(EN[:20], "en")]) == "fr"
    assert document_language([_block(FR), _block(EN)]) == "mixed"
    assert document_language([_block(EN, "en")]) == "en"
    assert document_language([_block("ok")]) == "unknown"


def test_fold():
    assert fold("Élève à l’École") == "eleve a l'ecole"
    assert fold("Cœur, ÆQUO, Straße") == "coeur, aequo, strasse"
    assert fold("l’école") == fold("L'ÉCOLE")


def test_detector_built_once():
    normalize._detector.cache_clear()
    detect_language(FR)
    detect_language(EN)
    assert normalize._detector.cache_info().misses == 1
