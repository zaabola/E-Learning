"""Phase 5 light, version 1 (decision 010): structured course of a notebook. Fake LLM (non-streamed chat), fake
embeddings, in-memory Qdrant (conftest). Live test: python -m pytest -m live -k resume."""

import asyncio
import re
from types import SimpleNamespace

import pytest
from PIL import Image

from assistant.core.config import ROOT
from assistant.core.db import connect, now
from assistant.core.indexing.chunker import chunk_document
from assistant.core.indexing.store import get_store
from assistant.core.ingestion.ir_store import save_ir
from assistant.core.models import Block, DocumentIR
from assistant.core.notebooks import create_notebook
from assistant.core.providers import llm
from assistant.core.resume import job as resume_job
from assistant.core.resume import plan as plan_mod
from assistant.core.resume.job import generate
from assistant.core.resume.plan import build_plan
from assistant.core.resume.writer import box_text, figure_description, render_citations, Source
from assistant.tests.test_store import fake_vector

CALVIN = "Le cycle de Calvin fixe le CO2 dans le stroma et produit du glucose."
CHLORO = "La chlorophylle des thylakoïdes capte la lumière : c’est l’étape « photochimique »."
RESPI = "La respiration cellulaire dégrade le glucose dans les mitochondries et produit de l’ATP."
NOTE_CALVIN = "→ Calvin : le CO2 est fixé dans le stroma, ça fabrique du glucose (vu en TD)."
NOTE_OTHER = "→ Penser à réviser la méthode de dissertation pour l’examen de philosophie."


class FakeLLM:
    """chat.completions.create without stream. `reply(user_text)` gives the answer; every call is recorded."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.reply = self.default
        self.fail_on: str | None = None

    @staticmethod
    def default(user: str) -> str:
        heads = list(re.finditer(r"^\[(\d+)\] \((STUDENT NOTES — |COURSE — )?[^)]*\)$", user, re.MULTILINE))
        sources = []
        for h, nxt in zip(heads, heads[1:] + [None]):
            body = user[h.end():nxt.start() if nxt else len(user)]
            lines = [x for x in body.splitlines() if x.strip() and not x.lstrip().startswith(("#", "Write the", "«"))]
            sources.append((h.group(1), h.group(2), max(lines, key=len) if lines else "rien"))
        notes = [(n, t) for n, label, t in sources if label == "STUDENT NOTES — "]
        if notes:                                                    # the "✍️ Tes notes" call
            return "\n".join(f"- Tes notes disent : {t.lstrip('→ ').rstrip('.')} [{n}]." for n, t in notes)
        return "\n".join(f"{t.rstrip('.')} [{n}]." for n, _, t in sources)

    async def create(self, **kw):
        user = kw["messages"][-1]["content"]
        self.calls.append(user)
        if self.fail_on and self.fail_on in user:
            raise ValueError("panne simulée")
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply(user)),
                                                        finish_reason="stop")],
                               usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50))


def _block(doc: str, page: int, n: int, type_: str, text: str, section: list[str], **kw) -> Block:
    return Block(id=f"{doc}:p{page}:b{n}", type=type_, text=text, page=page, extractor="vlm", section_path=section,
                 language="fr", level=2 if type_ == "heading" else None, **kw)


def _add_doc(nb_id: str, doc_id: str, filename: str, blocks: list[Block], *, title: str | None = None) -> None:
    ts = now()
    connect().execute(
        "INSERT INTO documents (id, notebook_id, filename, sha256, kind, mime, size_bytes, path, status, language,"
        " created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (doc_id, nb_id, filename, doc_id, "pdf", "application/pdf", 1, f"files/{doc_id}.pdf", "indexed", "fr", ts, ts))
    ir = DocumentIR(doc_id=doc_id, notebook_id=nb_id, filename=filename, kind="pdf", language="fr", title=title,
                    blocks=blocks)
    save_ir(ir)
    asyncio.run(get_store().upsert_chunks(chunk_document(ir, "Bio L2")))


@pytest.fixture
def course(monkeypatch, tmp_settings, tmp_path):
    fake = FakeLLM()
    monkeypatch.setattr(llm, "openai_client", lambda: SimpleNamespace(chat=SimpleNamespace(completions=fake)))

    async def passages(texts, *, job_id=None):
        return [fake_vector(t) for t in texts]

    monkeypatch.setattr(plan_mod, "embed_passages", passages)
    from assistant.core.indexing import store as store_mod
    monkeypatch.setattr(store_mod.embeddings, "embed_passages", passages)
    tmp_settings.raw["chunking"].update(target_tokens=1, max_tokens=60)        # one paragraph per chunk
    r = tmp_settings.raw["resume"]
    r.update(min_chapter_chars=40, notes_attach_min_similarity=0.5, note_min_chars=20)
    crop = tmp_path / "zone_01_figure_300dpi.png"
    Image.new("RGB", (200, 100), "white").save(crop)
    nb = create_notebook("Bio L2")
    C = "docC"
    blocks = [
        _block(C, 1, 0, "paragraph", "Biologie : la lumière", []),                                # title page (short)
        _block(C, 1, 1, "heading", "Chapitre 1 : La lumière", ["Chapitre 1 : La lumière"]),
        _block(C, 1, 2, "paragraph", CHLORO, ["Chapitre 1 : La lumière"]),
        _block(C, 2, 0, "heading", "Chapitre 2 : La phase sombre", ["Chapitre 2 : La phase sombre"]),
        _block(C, 2, 1, "paragraph", CALVIN, ["Chapitre 2 : La phase sombre"]),
        _block(C, 2, 2, "heading", "A retenir", ["Chapitre 2 : La phase sombre", "A retenir"], important=True),
        _block(C, 2, 3, "paragraph", "Calvin = fixation du CO2 dans le stroma.", ["Chapitre 2 : La phase sombre",
                                                                                 "A retenir"], important=True),
        _block(C, 2, 4, "figure_description", "# Description de la figure\n\n« Stroma » → « Glucose », flèche pleine.",
               ["Chapitre 2 : La phase sombre"], image_path=str(crop)),
        _block(C, 3, 0, "heading", "Chapitre 3 : La respiration", ["Chapitre 3 : La respiration"]),
        _block(C, 3, 1, "paragraph", RESPI, ["Chapitre 3 : La respiration"]),
    ]
    _add_doc(nb.id, C, "cours.pdf", blocks, title="Biologie végétale")
    N = "docN"
    _add_doc(nb.id, N, "notes.pdf", [_block(N, 1, 0, "heading", "Mes notes", ["Mes notes"]),
                                     _block(N, 1, 1, "paragraph", NOTE_CALVIN, ["Mes notes"]),
                                     _block(N, 1, 2, "paragraph", NOTE_OTHER, ["Mes notes"])])
    return SimpleNamespace(nb=nb, llm=fake, crop=str(crop), settings=tmp_settings)


# --- plan --------------------------------------------------------------------------------------------------

def test_plan_chapters_title_page_merged_and_notes_attached(course):
    plan = asyncio.run(build_plan(course.nb.id))
    assert plan.main_filename == "cours.pdf" and plan.language == "fr"
    titles = [c.title for c in plan.chapters]
    assert titles == ["Chapitre 1 : La lumière", "Chapitre 2 : La phase sombre", "Chapitre 3 : La respiration",
                      "Notes complémentaires"]
    ch1, ch2, ch3, extra = plan.chapters
    assert ch1.chunks[0].text.startswith("Biologie : la lumière")              # the short title page went to chapter 1
    assert [p.text for p in ch2.notes] == [NOTE_CALVIN] and ch2.notes[0].similarity >= 0.5
    assert [p.text for p in extra.notes] == [NOTE_OTHER] and extra.key == "notes" and not extra.chunks
    assert len(ch2.important) == 1 and [b.type for b in ch2.important[0]] == ["heading", "paragraph"]
    assert [f.image_path for f in ch2.figures] == [course.crop] and not ch1.important and not ch3.figures


def test_plan_without_notes_has_no_extra_chapter(course):
    main = connect().execute("SELECT id FROM documents WHERE filename='cours.pdf'").fetchone()["id"]
    plan = asyncio.run(build_plan(course.nb.id, doc_ids=[main]))
    assert [c.key for c in plan.chapters] == ["ch01", "ch02", "ch03"] and all(not c.notes for c in plan.chapters)


# --- chapter writing ----------------------------------------------------------------------------------------

def test_course_citations_boxes_figures_and_notes(course):
    r = asyncio.run(generate(course.nb.id))
    ch = {c["key"]: c for c in r["chapters"]}
    assert ch["ch02"]["body"].startswith(f"{CALVIN[:-1]} [cours.pdf, p. 2].\n")
    assert ch["ch01"]["body"].endswith("« photochimique » [cours.pdf, p. 1].")
    assert ch["ch02"]["notes"].startswith("- Tes notes disent : Calvin") and "[notes.pdf, p. 1]" in ch["ch02"]["notes"]
    assert ch["ch02"]["important"] == [{"text": "Calvin = fixation du CO2 dans le stroma.",
                                        "citation": "[cours.pdf, p. 2]"}]
    assert ch["ch02"]["figures"][0]["image_path"] == course.crop
    assert ch["ch02"]["figures"][0]["description"] == "« Stroma » → « Glucose », flèche pleine."
    assert ch["notes"]["body"] == "" and "philosophie" in ch["notes"]["notes"]
    md = r["markdown"]
    assert "## Chapitre 2 : La phase sombre" in md and "> 📌 **À retenir** — Calvin = fixation" in md
    assert "> ✍️ **Tes notes** :" in md and f"]({course.crop})" in md and "## Notes complémentaires" in md
    t = r["totals"]
    assert t["cited_ratio"] == 1.0 and t["important_boxes"] == 1 and t["figures"] == 1 and t["fixed"] == 0
    notes_prompt = next(u for u in course.llm.calls if "STUDENT NOTES" in u and "Calvin" in u)
    assert "[1] (STUDENT NOTES — notes.pdf, p. 1)" in notes_prompt and "[2] (COURSE — cours.pdf, p. 2)" in notes_prompt
    assert sum("STUDENT NOTES" in u for u in course.llm.calls) == 2           # ch02 + the additional notes
    assert not any("STUDENT NOTES" in u for u in course.llm.calls if "Write the chapter" in u)


def test_wrong_citation_fixed_unsupported_marked_uncited_counted(course):
    def reply(user: str) -> str:
        if "phase sombre" in user and "STUDENT NOTES" not in user:
            return ("Le cycle de Calvin fixe le CO2 dans le stroma et produit du glucose [2].\n\n"
                    "La photosynthèse a été découverte par Jan Ingenhousz en 1779 [1].\n\n"
                    "Le stroma est un compartiment du chloroplaste.")
        return FakeLLM.default(user)

    course.llm.reply = reply
    r = asyncio.run(generate(course.nb.id))
    ch2 = next(c for c in r["chapters"] if c["key"] == "ch02")
    assert ch2["citations_fixed"][0]["from"] == [2] and ch2["citations_fixed"][0]["to"] == 1
    assert ch2["body"].startswith("Le cycle de Calvin fixe le CO2 dans le stroma et produit du glucose [cours.pdf, p. 2].")
    assert "en 1779 [cours.pdf, p. 2] ⚠️." in ch2["body"] and len(ch2["citations_unsupported"]) == 1
    assert ch2["stats"]["parts"] == 4 and ch2["stats"]["uncited"] == 1 and ch2["stats"]["cited_ratio"] == 0.75


def test_notes_shown_as_they_are_when_the_model_forgets_them(course):
    course.llm.reply = lambda user: "Rien de plus." if "STUDENT NOTES" in user else FakeLLM.default(user)
    r = asyncio.run(generate(course.nb.id))
    ch2 = next(c for c in r["chapters"] if c["key"] == "ch02")
    assert ch2["notes_fallback"] and ch2["notes"] == f"- « {NOTE_CALVIN} » [notes.pdf, p. 1]"
    assert r["totals"]["notes_fallback"] == 2                          # ch02 and the additional notes


def test_cache_then_regenerate(course):
    asyncio.run(generate(course.nb.id))
    first = len(course.llm.calls)
    assert first == 5                       # 3 chapters + the notes of ch02 + the additional notes
    asyncio.run(generate(course.nb.id))
    assert len(course.llm.calls) == first                               # everything from the cache
    course.llm.reply = lambda user: "Nouveau texte sur le glucose et le stroma du cycle [1]."
    r = asyncio.run(generate(course.nb.id, refresh=True))
    assert len(course.llm.calls) == 2 * first and "Nouveau texte" in r["chapters"][0]["body"]
    r = asyncio.run(generate(course.nb.id))                             # the regenerated text replaced the cache
    assert len(course.llm.calls) == 2 * first and "Nouveau texte" in r["chapters"][0]["body"]


def test_long_chapter_is_written_in_parts(course):
    course.settings.raw["resume"]["max_chapter_chars"] = 40
    course.settings.raw["resume"]["min_chapter_chars"] = 0
    r = asyncio.run(generate(course.nb.id, doc_ids=[connect().execute(
        "SELECT id FROM documents WHERE filename='cours.pdf'").fetchone()["id"]]))
    ch2 = next(c for c in r["chapters"] if c["title"] == "Chapitre 2 : La phase sombre")
    assert ch2["stats"]["calls"] >= 2
    assert {s["call"] for s in ch2["sources"]} == {f"cours {i}" for i in range(1, ch2["stats"]["calls"] + 1)}
    assert any("part 1 of" in u for u in course.llm.calls)


def test_english_course(course):
    r = asyncio.run(generate(course.nb.id, language="en"))
    assert r["language"] == "en" and "## Additional notes" in r["markdown"] and "Your notes" in r["markdown"]


def test_notes_part_keeps_only_the_lines_citing_the_notes(course):
    def reply(user: str) -> str:
        if "STUDENT NOTES" in user and "Calvin" in user:
            return ("- Tes notes disent que le CO2 est fixé dans le stroma (vu en TD) [1].\n"
                    "- Le cycle de Calvin fixe le CO2 dans le stroma et produit du glucose [2].")
        return FakeLLM.default(user)

    course.llm.reply = reply
    r = asyncio.run(generate(course.nb.id))
    ch2 = next(c for c in r["chapters"] if c["key"] == "ch02")
    assert ch2["notes"] == "- Tes notes disent que le CO2 est fixé dans le stroma (vu en TD) [notes.pdf, p. 1]."
    assert ch2["stats"]["notes_lines_dropped"] == 1 and not ch2["notes_fallback"]


def test_missing_citation_added_by_the_code_only_when_a_source_covers_the_sentence(course):
    course.llm.reply = lambda user: (
        "## Chapitre 2 : La phase sombre\n\nLe cycle de Calvin fixe le CO2 dans le stroma et produit du glucose.\n"
        "- Le stroma est un compartiment du chloroplaste.") if 'Write the chapter "Chapitre 2' in user \
        else FakeLLM.default(user)
    r = asyncio.run(generate(course.nb.id))
    ch2 = next(c for c in r["chapters"] if c["key"] == "ch02")
    assert ch2["body"] == ("Le cycle de Calvin fixe le CO2 dans le stroma et produit du glucose [cours.pdf, p. 2].\n"
                           "- Le stroma est un compartiment du chloroplaste.")        # title removed, 2nd unsupported
    assert ch2["citations_added"][0]["to"] == 1 and ch2["citations_added"][0]["support"] == 1.0
    s = ch2["stats"]
    assert (s["parts"], s["cited_by_model"], s["added_by_code"], s["uncited"]) == (3, 1, 1, 1)   # + the notes bullet
    t = r["totals"]
    assert t["added_by_code"] == 1 and t["cited_by_model"] == t["fact_sentences"] - 2


# --- job -----------------------------------------------------------------------------------------------------

def test_job_progress_result_latest_and_hash(course):
    import assistant.core.handlers  # noqa: F401
    from assistant.core.runtime.queue import get_queue, task_rows
    from assistant.worker import run_job

    course.llm.fail_on = "La respiration"
    job_id = resume_job.start(course.nb.id)
    asyncio.run(run_job(get_queue().claim("test")))
    j = resume_job.jobs_of(course.nb.id)[0]
    assert j["id"] == job_id and j["status"] == "done"
    rows = {t["key"]: t["status"] for t in task_rows(job_id)}
    assert rows == {"chapter:ch01": "done", "chapter:ch02": "done", "chapter:ch03": "failed", "chapter:notes": "done"}
    res = resume_job.latest(course.nb.id)
    assert list(res["failed_chapters"]) == ["chapter:ch03"] and len(res["chapters"]) == 3
    assert res["content_hash"] == resume_job.current_hash(course.nb.id)
    connect().execute("UPDATE chunks SET json = replace(json, 'stroma', 'stroma (modifié)')")
    assert resume_job.current_hash(course.nb.id) != res["content_hash"]


# --- pure helpers --------------------------------------------------------------------------------------------

def test_render_citations():
    srcs = [Source(n=1, kind="course", filename="cours.pdf", page_start=2, page_end=3, text="", ref="a"),
            Source(n=2, kind="course", filename="cours.pdf", page_start=2, page_end=3, text="", ref="b"),
            Source(n=3, kind="notes", filename="notes.pdf", page_start=None, text="", ref="c")]
    assert render_citations("A [1][2]. B [3] ⚠️. C [9].", srcs) == \
        "A [cours.pdf, p. 2-3]. B [notes.pdf] ⚠️. C."


def test_box_text_removes_only_the_marker():
    def b(type_, text):
        return Block(id="x", type=type_, text=text, extractor="vlm")

    markers = ["a retenir", "point cle"]
    assert box_text([b("paragraph", "**A retenir**\n\nJEPA : prédiction des représentations.")], markers) == \
        "JEPA : prédiction des représentations."
    assert box_text([b("paragraph", "**Point clé pour ce cours** : DreamerV3 reconstruit.")], markers) == \
        "DreamerV3 reconstruit."
    assert box_text([b("heading", "À retenir"), b("paragraph", "Acteur propose.")], markers) == "Acteur propose."
    assert box_text([b("paragraph", "Le module de coût évalue.")], markers) == "Le module de coût évalue."


def test_strip_title_only_when_it_repeats_the_chapter():
    from assistant.core.resume.writer import strip_title

    title = "8. Lien avec les notes (paragraphe 3)"
    assert strip_title("8. Lien avec les notes (paragraphe 3) [1]\n\nTexte [1].", title) == "Texte [1]."
    assert strip_title("### 8. Lien avec les notes\nTexte [1].", title) == "Texte [1]."
    assert strip_title("8. Lien avec les notes : une phrase du cours [1].", title).startswith("8. Lien")
    assert strip_title("## Autre partie\nTexte.", title).startswith("## Autre partie")


def test_figure_description_cut_at_a_line_end():
    text = "# Description de la figure\n\n" + "\n".join(f"- élément {i} ’«»’" for i in range(40))
    out = figure_description(text, 120)
    assert out.endswith("\n…") and len(out) <= 125 and not out.startswith("#") and "élément 0" in out
    out = figure_description("# Description de la figure\n\n## Éléments visibles\n\n### Boîtes\n- « Acteur »", 500)
    assert out == "**Éléments visibles**\n\n**Boîtes**\n- « Acteur »"


# --- live (python -m pytest -m live -k resume) ---------------------------------------------------------------

LIVE_MIN_CITED_RATIO = 0.85     # share of fact sentences with a citation (model + code); measured 0.93 on 2026-11-30


@pytest.fixture
def real_cache(tmp_settings):
    real = ROOT / "data" / "app.db"
    if real.exists():
        conn = connect()
        conn.execute("ATTACH DATABASE ? AS real", (str(real),))
        conn.execute("INSERT OR IGNORE INTO call_cache SELECT * FROM real.call_cache")
        conn.execute("DETACH DATABASE real")


@pytest.mark.live
@pytest.mark.local_models
def test_live_course_test_prof(real_cache):
    from assistant.tests.test_chat_engine import _ingest

    nb = create_notebook("Test prof (test)")
    _ingest(nb.id, "cours_modeles_du_monde.pdf")
    _ingest(nb.id, "notes_manuscrites.pdf")
    r = asyncio.run(generate(nb.id, refresh=True))         # real Lightning calls (the copied cache is not used)
    t = r["totals"]
    print("\nTOTAUX", t, "\nRATTACHEMENT", [(a["chapter"], [p["similarity"] for p in a["passages"]])
                                            for a in r["notes_attachment"]])
    assert not r["failed_chapters"] and t["chapters"] == 14                   # 13 chapters + "Notes complémentaires"
    assert t["cited_ratio"] >= LIVE_MIN_CITED_RATIO
    assert t["figures"] == 2 and t["important_boxes"] == 6
    attached = {a["chapter"]: len(a["passages"]) for a in r["notes_attachment"]}
    assert attached == {"2. L'architecture de LeCun": 1, "6. Resultats et ablation": 1, "7. DreamerV3 vs JEPA": 1,
                        "8. Lien avec les notes (paragraphe 3)": 1, "Notes complémentaires": 1}
    with_notes = [c for c in r["chapters"] if c["notes"]]
    assert len(with_notes) == 5 and all("[notes_manuscrites.pdf, p. 1]" in line
                                        for c in with_notes for line in c["notes"].splitlines())
    assert not any("notes_manuscrites" in c["body"] for c in r["chapters"])    # the notes never enter the summary
    assert all("[cours_modeles_du_monde.pdf, p." in c["body"] for c in r["chapters"] if c["key"] != "notes")
    assert "\n## " not in "\n".join(f["description"] for c in r["chapters"] for f in c["figures"])


# --- 2026-12-01: skipped chapters, no duplicated « À retenir », self-contained .md ------------------------------

def test_course_skips_objective_like_chapters_unless_they_have_notes(course):
    course.settings.raw["revision"]["skip_chapter_keywords"] = ["chapitre 1", "chapitre 2"]
    r = asyncio.run(generate(course.nb.id))
    titles = [c["title"] for c in r["chapters"]]
    assert "Chapitre 1 : La lumière" not in titles and "Chapitre 2 : La phase sombre" in titles     # ch. 2 has notes
    assert r["skipped_chapters"] == ["Chapitre 1 : La lumière"]


def test_rewritten_box_removed_only_the_copied_box_stays(course):
    def reply(user: str) -> str:
        if 'Write the chapter "Chapitre 2' in user:
            return ("Le cycle de Calvin fixe le CO2 dans le stroma et produit du glucose [1].\n\n"
                    "**À retenir**\nCalvin = fixation du CO2 dans le stroma [2].\n\n"
                    "**Point clé** : le stroma [1].")
        return FakeLLM.default(user)

    course.llm.reply = reply
    r = asyncio.run(generate(course.nb.id))
    ch2 = next(c for c in r["chapters"] if c["key"] == "ch02")
    assert ch2["body"] == "Le cycle de Calvin fixe le CO2 dans le stroma et produit du glucose [cours.pdf, p. 2]."
    assert ch2["stats"]["boxes_removed"] == 2 and len(ch2["important"]) == 1
    assert r["markdown"].count("Calvin = fixation du CO2 dans le stroma") == 1                   # the 📌 box only


def test_downloaded_markdown_has_its_images_inside(course):
    from assistant.core.resume.job import markdown_with_images

    r = asyncio.run(generate(course.nb.id))
    md = markdown_with_images(r["markdown"])
    assert "](data:image/png;base64," in md and course.crop not in md
    assert markdown_with_images("![x](C:/absent.png)") == "![x](C:/absent.png)"
