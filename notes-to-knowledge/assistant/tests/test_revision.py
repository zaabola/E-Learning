"""Decision 011: revision sheet « mes notes vs le cours » (revision-v2), with fake models, fake embeddings and the
course fixture of test_resume. The live run is on the real « Mes cours » through the job (see decision 011)."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from assistant.core.revision.job import generate
from assistant.core.revision.sheet import (ChapterSheet, check_line, confirmed_reading, dedupe_checks, read_in_notes,
                                           same_reading, skipped_chapter)
from assistant.tests.test_resume import NOTE_OTHER, course  # noqa: F401 (fixture)

CH2 = {
    "essentiel": [{"text": "Le cycle de Calvin fixe le CO2 dans le stroma et produit du glucose [1]."},
                  {"text": "Calvin = fixation du CO2 dans le stroma [2]."},
                  {"text": "La photosynthèse a été découverte par Jan Ingenhousz en 1779 [1]."},    # unsupported
                  {"text": "Le stroma est important."}],                                            # no citation
    "noted": [1, 3],
    "added": [{"text": "Tes notes disent que c'est vu en TD [4]."},
              {"text": "La photosynthèse a été découverte par Jan Ingenhousz en 1779 [4]."},        # unsupported
              {"text": "Le cycle de Calvin fixe le CO2 dans le stroma [1]."}],                      # course only
    "to_check": [{"read": "stroma", "proposed": "Stroma ?", "why": "identique", "cite": 4},         # same word
                 {"read": "fabrique", "proposed": "produit", "why": "mot du cours", "cite": 4},     # confirmed
                 {"read": "TD", "proposed": "Minecraft", "why": "?", "cite": 4},                   # uncertain
                 {"read": "TimeCraft", "proposed": "Minecraft", "why": "", "cite": 4}]}            # not in notes
OTHER = {
    "La lumière": {"essentiel": [{"text": "La chlorophylle des thylakoïdes capte la lumière [1]."}]},
    "La respiration": {"essentiel": [{"text": "Le glucose est la source de toute vie [1]."}]},       # unsupported
}


def _text_of(content) -> str:
    return content if isinstance(content, str) else "\n".join(p["text"] for p in content if p["type"] == "text")


def _images_of(content) -> int:
    return 0 if isinstance(content, str) else sum(p["type"] == "image_url" for p in content)


@pytest.fixture
def rev(course, tmp_settings):  # noqa: F811
    """The notes are a real 1-page PDF (rendered for the vision call). The fake model answers JSON."""
    files = tmp_settings.data_dir / "files"
    files.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (400, 300), "white").save(files / "docN.pdf")
    tmp_settings.raw["revision"]["skip_chapter_keywords"] = []
    calls: list[dict] = []

    def reply(content) -> str:
        text = _text_of(content)
        calls.append({"text": text, "images": _images_of(content),
                      "labels": [] if isinstance(content, str) else
                      [p["text"] for p in content if p["type"] == "text" and p["text"].startswith("Image ")]})
        if "phase sombre" in text:
            return json.dumps(CH2)
        key = next((k for k in OTHER if k in text.split("SOURCES:")[0]), None)
        return json.dumps(OTHER[key] if key else {"essentiel": []})

    async def create(**kw):            # the JSON-schema instruction comes last: read every message
        contents = [m["content"] for m in kw["messages"]]
        rich = [c for c in contents if not isinstance(c, str)]
        content = rich[0] if rich else "\n".join(contents)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply(content)),
                                                        finish_reason="stop")],
                               usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50))

    course.llm.create = create
    return calls


# --- pure rules ------------------------------------------------------------------------------------------------

def test_confirmed_reading_only_if_the_word_is_in_the_course():
    course_text = "Le cycle de Calvin fixe le CO2 dans le stroma ; DreamerV3 obtient un diamant dans Minecraft."
    assert confirmed_reading("Minecraft", course_text) and not confirmed_reading("TimeCraft", course_text)
    assert check_line({"read": "TimeCraft", "proposed": "Minecraft", "confirmed": True, "why": "",
                       "citation": "[notes.pdf, p. 1]"}) == "« TimeCraft » → « Minecraft » ? [notes.pdf, p. 1]"
    assert check_line({"read": "domaine", "proposed": "dominé", "confirmed": False, "why": "",
                       "citation": "[notes.pdf, p. 1]"}).startswith("« domaine » : lecture incertaine")


def test_skip_keywords_folded_and_numbering_removed(tmp_settings):
    assert all(skipped_chapter(t) for t in ("Objectif du cours", "Plan du cours", "9. Fiche de synthese",
                                            "Corrigés du quiz", "Glossaire", "QUIZ final"))
    assert not any(skipped_chapter(t) for t in ("5 (suite). Les techniques de robustesse", "1. Modele du monde"))


def test_check_filters():
    assert same_reading("Stroma", "stroma ?") and not same_reading("TimeCraft", "Minecraft")
    notes = "→ Dreamer V3 obtient un domaine dans TimeCraft sans données humaines"
    assert read_in_notes("TimeCraft", notes) and read_in_notes("Dreamer V3", notes)
    assert not read_in_notes("Minecraft", notes) and not read_in_notes("", notes)


def test_a_misread_word_once_in_the_whole_sheet():
    def sh(key, reads):
        return ChapterSheet(key=key, title=key, to_check=[{"read": r, "proposed": "", "confirmed": False, "why": "",
                                                          "citation": ""} for r in reads])
    sheets = [sh("ch02", ["TimeCraft"]), sh("ch06", ["timecraft", "domaine"]), sh("ch07", ["Domaine"])]
    dedupe_checks(sheets)
    assert [[c["read"] for c in s.to_check] for s in sheets] == [["TimeCraft"], ["domaine"], []]


# --- the sheet ----------------------------------------------------------------------------------------------------

def test_only_supported_key_points_and_filtered_checks(course, rev):  # noqa: F811
    r = asyncio.run(generate(course.nb.id))
    c2 = next(c for c in r["chapters"] if c["title"] == "Chapitre 2 : La phase sombre")
    assert c2["role"] == "vision" and [i["label"] for i in c2["images"]] == ["notes.pdf p. 1", "schéma p. 2"]
    assert c2["images"][0]["path"].endswith("docN_p1_200dpi.png")
    assert c2["essentiel"] == ["Le cycle de Calvin fixe le CO2 dans le stroma et produit du glucose [cours.pdf, p. 2].",
                               "Calvin = fixation du CO2 dans le stroma [cours.pdf, p. 2]."]
    assert len(c2["essentiel_dropped"]) == 2                     # the unsupported point and the uncited one
    # the code decides (0.71 and 0.75 of the words in the notes), not the model (which said only point 1)
    assert c2["noted"] == c2["essentiel"] and c2["not_noted"] == [] and c2["model_noted"] == [c2["essentiel"][0]]
    assert c2["added"] == ["Tes notes disent que c'est vu en TD [notes.pdf, p. 1]."]
    assert [(c["read"], c["confirmed"]) for c in c2["to_check"]] == [("fabrique", True), ("TD", False)]
    md = r["markdown"]
    assert "« fabrique » → « produit » ?" in md and "« TD » : lecture incertaine" in md and "Ingenhousz" not in md


def test_chapter_without_supported_point_is_hidden(course, rev):  # noqa: F811
    r = asyncio.run(generate(course.nb.id))
    c3 = next(c for c in r["chapters"] if c["title"] == "Chapitre 3 : La respiration")
    assert c3["hidden"] and c3["essentiel"] == [] and c3["essentiel_dropped"]
    assert "## Chapitre 3" not in r["markdown"] and r["totals"]["hidden"] == 1 and r["totals"]["chapters"] == 2


def test_chapter_without_notes_or_figure_is_text_only_with_lightning(course, rev):  # noqa: F811
    r = asyncio.run(generate(course.nb.id))
    c1 = r["chapters"][0]
    assert c1["role"] == "chat" and c1["images"] == [] and not c1["has_notes"] and not c1["hidden"]
    assert c1["noted"] == c1["not_noted"] == c1["added"] == c1["to_check"] == []
    text_call = next(c for c in rev if "La lumière" in c["text"].split("SOURCES:")[0])
    assert text_call["images"] == 0 and "STUDENT NOTES" not in text_call["text"]


def test_noted_is_judged_against_all_the_notes(course, rev):  # noqa: F811
    asyncio.run(generate(course.nb.id))
    vision_call = next(c for c in rev if c["images"])
    tail = vision_call["text"].rsplit("ALL THE STUDENT'S NOTES", 1)[1]
    assert NOTE_OTHER in tail                    # a note attached elsewhere ("Notes complémentaires") is given too


def test_skipped_chapters_unless_they_have_notes(course, rev, tmp_settings):  # noqa: F811
    tmp_settings.raw["revision"]["skip_chapter_keywords"] = ["chapitre 1", "chapitre 2"]
    r = asyncio.run(generate(course.nb.id))
    assert [c["title"] for c in r["chapters"]] == ["Chapitre 2 : La phase sombre", "Chapitre 3 : La respiration"]
    assert r["skipped_chapters"] == ["Chapitre 1 : La lumière"]          # chapter 2 kept: it has notes


def test_cache_then_regenerate(course, rev):  # noqa: F811
    asyncio.run(generate(course.nb.id))
    n = len(rev)
    asyncio.run(generate(course.nb.id))
    assert len(rev) == n
    asyncio.run(generate(course.nb.id, refresh=True))
    assert len(rev) == 2 * n


def test_job_one_task_per_chapter(course, rev):  # noqa: F811
    import assistant.core.handlers  # noqa: F401
    from assistant.core.revision import job as revision_job
    from assistant.core.runtime.queue import get_queue, task_rows
    from assistant.worker import run_job

    job_id = revision_job.start(course.nb.id)
    asyncio.run(run_job(get_queue().claim("test")))
    assert [t["key"] for t in task_rows(job_id)] == ["chapter:ch01", "chapter:ch02", "chapter:ch03"]
    res = revision_job.latest(course.nb.id)
    assert res["totals"]["vision_calls"] == 1 and not res["failed_chapters"]


def test_images_capped_by_config(course, rev, tmp_settings):  # noqa: F811
    tmp_settings.raw["revision"]["max_figures"] = 0
    r = asyncio.run(generate(course.nb.id))
    c2 = next(c for c in r["chapters"] if c["title"] == "Chapitre 2 : La phase sombre")
    assert [i["label"] for i in c2["images"]] == ["notes.pdf p. 1"]


# --- 2026-12-01: ✅ / 🟡 / ❌ and ➕ decided by the code ----------------------------------------------------------

def _sheet(points, added=(), checks=()):
    return ChapterSheet(key="ch10", title="7. DreamerV3 vs JEPA", has_notes=True, essentiel=list(points),
                        noted=list(points[:1]), added=list(added), to_check=list(checks))


def test_classify_noted_partly_not_noted_with_the_real_measures(tmp_settings):
    from assistant.core.revision.sheet import classify

    notes = REAL_NOTES
    sh = _sheet(["Un modèle du monde améliore les décisions d'un agent [cours.pdf, p. 10].",
                 "DreamerV3 apprend avec des récompenses externes, alors que LeCun insiste sur des coûts intrinsèques "
                 "[cours.pdf, p. 10].",
                 "Une même configuration fonctionne sur plus de 150 tâches [cours.pdf, p. 9]."])
    classify([sh], notes, "cours")
    assert [len(sh.noted), len(sh.partly_noted), len(sh.not_noted)] == [1, 1, 1]
    assert sh.partly_noted[0].startswith("DreamerV3 apprend avec des récompenses externes")      # the ch. 7 case
    assert [c["support"] for c in sh.coverage][0] == 1.0 and sh.model_noted == sh.essentiel[:1]


def test_confirmed_readings_applied_to_the_notes_for_the_measure_only(tmp_settings):
    from assistant.core.revision.sheet import classify

    notes = "→ L'algorithme obtient un domaine dans TimeCraft sans données humaines"
    point = "Premier algorithme à obtenir un diamant dans Minecraft sans données humaines [cours.pdf, p. 9]."
    confirmed = {"read": "TimeCraft", "proposed": "Minecraft", "confirmed": True, "why": "", "citation": ""}
    also = {"read": "domaine", "proposed": "diamant", "confirmed": True, "why": "", "citation": ""}
    sh = _sheet([point], checks=[confirmed, also])
    classify([sh], notes, "cours")
    assert sh.noted == [point]
    sh2 = _sheet([point], checks=[{**confirmed, "confirmed": False}, {**also, "confirmed": False}])
    classify([sh2], notes, "cours")
    assert sh2.noted == [] and sh2.not_noted + sh2.partly_noted == [point]       # unconfirmed: notes unchanged


def test_added_line_already_in_the_whole_course_is_dropped(tmp_settings):
    from assistant.core.revision.sheet import classify

    course_all = "## 3. JEPA\nJEPA prédit les représentations abstraites, sans reconstruction des pixels."
    sh = _sheet(["x [cours.pdf, p. 4]."], added=["L'approche JEPA prédit les représentations abstraites "
                                                "[notes.pdf, p. 1].", "C'était vu en TD avec la prof [notes.pdf, p. 1]."])
    classify([sh], "notes", course_all)
    assert sh.added == ["C'était vu en TD avec la prof [notes.pdf, p. 1]."] and len(sh.added_dropped) == 1


# notes_manuscrites.pdf as transcribed (2026-11-30): the 5 passages
REAL_NOTES = """→ Dreamer V3 soutient l'idée de LeCun selon laquelle un modèle du monde améliore les décisions d'un agent, mais ses résultats valident seulement une partie de cette proposition
→ Le fait d'écrire une architecture où l'acteur propose des séquences d'actions, le modèle du monde prédit leurs conséquences et le module de coût évalue les états obtenus. Son approche JEPA prédit les représentations abstraites, tandis que des coûts intrinsèques orientent le comportement.
→ Chez Dreamer V3, l'acteur et le critique apprennent à partir de trajectoires imaginaires. L'algorithme obtient notamment un domaine dans TimeCraft sans données humaines, ce qui illustre l'utilité des prédictions pour apprendre une stratégie. Cependant, Dreamer V3 utilise des récompenses externes et reconstruit les observations pour entraîner sa représentation. Une ablation montre d'ailleurs que supprimer les gradients de reconstruction dégrade ses performances
→ Ce résultat souligne l'importance de la reconstruction dans cette architecture, sans établir sa nécessité "pour tout modèle du monde".
→ Une comparaison avec JEPA, à données et calcul comparables, permettrait de mieux évaluer les avantages respectifs des 2 approches."""
