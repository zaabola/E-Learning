"""P1-UI (decision 009 f) and P5L-UI: the student interface's backend in real mode (fake chat model, fake
embeddings and rerank, in-memory Qdrant) and the interface itself with Streamlit's AppTest (real and demo modes)."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from assistant.app import student_backend as backend
from assistant.core.config import ROOT
from assistant.core.db import connect
from assistant.core.providers import llm
from assistant.core.runtime.queue import get_queue
from assistant.tests.test_chat_engine import FakeStream
from assistant.tests.test_resume import _add_doc, _block
from assistant.tests.test_retriever import fake_rerank  # noqa: F401 (fixture)
from assistant.tests.test_store import fake_embed  # noqa: F401 (fixture)

APP = str(ROOT / "assistant" / "app" / "student_app.py")


def _run_jobs() -> None:
    import assistant.core.handlers  # noqa: F401
    from assistant.worker import run_job

    while (job := get_queue().claim("test")) is not None:
        asyncio.run(run_job(job))


@pytest.fixture
def student(monkeypatch, fake_embed, fake_rerank, tmp_settings, tmp_path):  # noqa: F811
    stream = FakeStream()
    monkeypatch.setattr(llm, "openai_client", lambda: SimpleNamespace(chat=SimpleNamespace(completions=stream)))
    from assistant.core.resume import plan as plan_mod
    from assistant.tests.test_store import fake_vector

    async def passages(texts, *, job_id=None):
        return [fake_vector(t) for t in texts]

    monkeypatch.setattr(plan_mod, "embed_passages", passages)
    tmp_settings.raw["chunking"].update(target_tokens=1, max_tokens=60)
    tmp_settings.raw["resume"]["min_chapter_chars"] = 0                    # tiny test chapters are kept
    state = backend.new_state()
    return SimpleNamespace(state=state, stream=stream, tmp=tmp_path)


def _course_pdf(state, tmp_path) -> None:
    """A read PDF in the student notebook: p. 2 the secret code, p. 3 Calvin with a figure crop."""
    from PIL import Image

    crop = tmp_path / "zone_01_figure_300dpi.png"
    Image.new("RGB", (120, 60), "white").save(crop)
    D = "docS"
    _add_doc(state.notebook_id, D, "cours.pdf", [
        _block(D, 2, 0, "heading", "Chapitre 2 : Les étapes", ["Chapitre 2 : Les étapes"]),
        _block(D, 2, 1, "paragraph", "Le code secret est ZEBRA-42, c’est « important ».", ["Chapitre 2 : Les étapes"]),
        _block(D, 3, 0, "heading", "Chapitre 3 : Calvin", ["Chapitre 3 : Calvin"]),
        _block(D, 3, 1, "figure_description", "Schéma : le cycle de Calvin fixe le CO2 dans le stroma.",
               ["Chapitre 3 : Calvin"], image_path=str(crop)),
    ])
    backend.refresh_sources(state)


# --- notebook, sources ----------------------------------------------------------------------------------------

def test_real_mode_one_notebook_from_config(student, tmp_settings):
    assert student.state.live and student.state.title == tmp_settings.section("student")["notebook_name"]
    assert backend.new_state().notebook_id == student.state.notebook_id                     # created once
    assert backend.studio_items(student.state) == ("resume", "revision")


def test_demo_mode_without_key(monkeypatch):
    monkeypatch.setattr(backend, "live_llm_available", lambda: False)
    st = backend.new_state()
    assert not st.live and st.title == backend.demo.NOTEBOOK_TITLE and backend.studio_items(st) is None
    assert backend.resume_markdown() == backend.demo.RESUME_MD


def test_upload_status_then_ready(student):
    st = student.state
    msg = backend.add_upload(st, "notes.md", "# Mes notes\n\nLa chlorophylle capte la lumière (c’est « clé »).".encode())
    assert msg == "notes.md ajouté : lecture en cours."
    assert [(s.name, s.status, s.ready, s.meta) for s in st.sources] == [("notes.md", "queued", False, "en file")]
    assert backend.sources_active(st)
    assert backend.add_upload(st, "notes.md", "# Mes notes\n\nLa chlorophylle capte la lumière (c’est « clé »).".encode()) \
        == "notes.md est déjà dans tes sources."
    assert backend.add_upload(st, "vide.txt", b"").startswith("vide.txt refusé :")
    _run_jobs()
    backend.refresh_sources(st)
    assert [(s.status, s.ready, s.selected, s.meta) for s in st.sources] == [("indexed", True, True, "prêt")]
    assert not backend.sources_active(st)


def test_pdf_progress_while_reading(student):
    st = student.state
    connect().execute("INSERT INTO documents (id, notebook_id, filename, sha256, kind, mime, size_bytes, path, status,"
                      " page_count, created_at, updated_at) VALUES ('d1', ?, 'c.pdf', 'x', 'pdf', 'application/pdf', 1,"
                      " 'f', 'extracting', 4, '2026-11-30', '2026-11-30')", (st.notebook_id,))
    connect().execute("INSERT INTO pages (doc_id, page_no, status) VALUES ('d1', 1, 'read')")
    backend.refresh_sources(st)
    s = st.sources[0]
    assert (s.status, s.ready, s.progress, s.meta) == ("extracting", False, 0.25, "en lecture · 1/4 pages lues")


# --- chat ------------------------------------------------------------------------------------------------------

def _ask(st, q: str):
    tokens, citations_for = backend.answer(st, q, [], "auto")
    text = "".join(tokens)
    cites = citations_for(text)
    return backend.final_text(st, text), cites


def test_answer_real_engine_with_file_page_citations_and_figure_crop(student):
    _course_pdf(student.state, student.tmp)
    student.stream.reply = "Le code secret est ZEBRA-42 [1]."
    text, cites = _ask(student.state, "Quel est le code secret ?")
    assert text == "Le code secret est ZEBRA-42 [cours.pdf, p. 2]."
    assert [(c.source_name, c.page, c.image_path) for c in cites] == [("cours.pdf, p. 2", 2, None)]
    student.stream.reply = "Le schéma montre le cycle de Calvin qui fixe le CO2 dans le stroma [1][2]."
    text, cites = _ask(student.state, "Que montre le schéma du cycle de Calvin ?")
    figure = [c for c in cites if c.page == 3]
    assert figure and figure[0].image_path.endswith("zone_01_figure_300dpi.png")
    assert "[cours.pdf, p. 3]" in text


def test_not_found_sentence_as_is(student):
    _course_pdf(student.state, student.tmp)
    student.stream.reply = "Je ne trouve pas ça dans tes notes."
    text, cites = _ask(student.state, "Quel est le code secret ?")
    assert text == "Je ne trouve pas ça dans tes notes." and cites == []


def test_chat_never_crashes(student, monkeypatch):
    from assistant.core.chat import engine

    _course_pdf(student.state, student.tmp)

    async def broken(*a, **kw):
        raise RuntimeError("panne simulée")

    monkeypatch.setattr(engine, "prepare", broken)
    text, cites = _ask(student.state, "Quel est le code secret ?")
    assert text == backend.MODEL_DOWN and cites == []
    empty = backend.new_state()
    connect().execute("DELETE FROM documents")
    backend.refresh_sources(empty)
    assert _ask(empty, "Bonjour ?")[0].startswith("Ajoute un PDF")


# --- course (P5L-UI) ---------------------------------------------------------------------------------------------

def test_course_start_progress_and_result(student):
    st = student.state
    assert backend.resume_course(st.notebook_id) is None and backend.resume_markdown() == ""
    assert backend.resume_start(st) == "Ajoute d'abord un document prêt dans le panneau Sources."
    _course_pdf(st, student.tmp)
    student.stream.rewrite = "Le code secret est ZEBRA-42 [1]."           # every non-streamed call (the chapters)
    assert backend.resume_start(st) == "Génération du cours lancée."
    assert backend.resume_progress(st)["status"] == "queued"
    _run_jobs()
    assert backend.resume_progress(st) is None
    course = backend.resume_course(st.notebook_id)
    assert [c["title"] for c in course["chapters"]] == ["Chapitre 2 : Les étapes", "Chapitre 3 : Calvin"]
    assert "## Chapitre 3 : Calvin" in backend.resume_markdown() and backend.resume_is_fresh(course)
    assert [r["Chapitre"] for r in backend.resume_report()] == ["Chapitre 2 : Les étapes", "Chapitre 3 : Calvin"]
    assert backend.resume_steps()[0] == "Chapitre 2 : Les étapes : écrit"


# --- the interface (AppTest) ----------------------------------------------------------------------------------

def test_student_app_real_mode_runs_and_shows_only_the_course(student):
    _course_pdf(student.state, student.tmp)
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    labels = [b.label for b in at.button]
    assert "Résumé d'examen" in labels and "Fiche de révision" in labels and "Quiz" not in labels
    assert any("cours.pdf" in m.value for m in at.markdown)              # chat welcome lists the ready document
    next(b for b in at.button if b.label == "Résumé d'examen").click().run()
    assert not at.exception and any(b.label == "Générer le cours" for b in at.button)


def test_student_app_demo_mode_unchanged(monkeypatch):
    monkeypatch.setattr(backend, "live_llm_available", lambda: False)
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    labels = [b.label for b in at.button]
    assert {"Résumé d'examen", "Podcast audio", "Quiz", "Flashcards", "Carte mentale", "Ma progression"} <= set(labels)


@pytest.mark.parametrize("live", [True, False])
def test_back_to_the_chat_from_the_studio(student, monkeypatch, live):
    if not live:
        monkeypatch.setattr(backend, "live_llm_available", lambda: False)
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    for back_key in ("back_to_chat", "studio_back_to_chat"):
        next(b for b in at.button if b.label == "Résumé d'examen").click().run()
        assert at.session_state.view == "resume" and not at.exception
        at.button(key=back_key).click().run()
        assert at.session_state.view == "chat" and not at.exception and len(at.chat_input) == 1
        assert not any(b.label == "Retour à la discussion" for b in at.button)


def test_revision_studio_button_real_mode_only(student, monkeypatch):
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    next(b for b in at.button if b.label == "Fiche de révision").click().run()
    assert at.session_state.view == "revision" and not at.exception
    assert any(b.label == "Générer la fiche" for b in at.button)
    at.button(key="back_to_chat").click().run()
    assert at.session_state.view == "chat"
    monkeypatch.setattr(backend, "live_llm_available", lambda: False)
    demo = AppTest.from_file(APP, default_timeout=60)
    demo.run()
    assert not demo.exception and not any(b.label == "Fiche de révision" for b in demo.button)


def test_big_discussion_button_on_top_of_the_course_and_the_sheet(student):
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    for view, key in (("Résumé d'examen", "resume_back"), ("Fiche de révision", "revision_back")):
        next(b for b in at.button if b.label == view).click().run()
        assert at.button(key=key).label == "Discussion"
        at.button(key=key).click().run()
        assert at.session_state.view == "chat" and not at.exception


# --- D (2026-12-01): subjects per student, delete a source, automatic course + sheet ---------------------------

def test_students_never_see_each_other_subjects(student, tmp_settings):
    a, b = backend.new_state("a"), backend.new_state("b")
    assert a.owner_id == "a" and b.owner_id == "b" and a.notebook_id != b.notebook_id
    assert backend.new_subject(a, "Histoire") == "Matière « Histoire » créée." and a.title == "Histoire"
    assert [n for _, n in backend.student_notebooks("a")] == ["Mes cours", "Histoire"]
    assert [n for _, n in backend.student_notebooks("b")] == ["Mes cours"]
    assert not backend.select_subject(b, a.notebook_id)                     # b cannot open a's subject
    assert backend.new_state("pas valide !").owner_id == tmp_settings.section("student")["default_owner"]
    assert backend.new_subject(a, "  histoire ") == "La matière « histoire » existe déjà."
    default = tmp_settings.section("student")["default_owner"]
    assert student.state.notebook_id in [i for i, _ in backend.student_notebooks(default)]      # owner NULL = default


def test_student_app_subjects_isolated_by_url(student):
    at = AppTest.from_file(APP, default_timeout=60)
    at.query_params["etudiant"] = "a"
    at.run()
    at.text_input(key="new_subject_name").input("Physique")
    at.button(key="new_subject_go").click().run()
    assert not at.exception and "Physique" in next(s for s in at.selectbox if s.label == "Matière").options
    other = AppTest.from_file(APP, default_timeout=60)
    other.query_params["etudiant"] = "b"
    other.run()
    assert not other.exception and "Physique" not in next(s for s in other.selectbox if s.label == "Matière").options


def test_delete_a_source(student):
    st = student.state
    backend.add_upload(st, "notes.md", "# Notes\n\nLa chlorophylle capte la lumière.".encode())
    _run_jobs()
    backend.refresh_sources(st)
    assert backend.delete_source(st, st.sources[0].id) == "notes.md supprimé." and st.sources == []
    assert backend.delete_source(st, "inconnu") == "Source introuvable."


def test_course_then_sheet_started_once_when_every_source_is_ready(student):
    st = student.state
    assert backend.auto_generate(st) is None                                 # no source yet
    _course_pdf(st, student.tmp)
    student.stream.rewrite = "Le code secret est ZEBRA-42 [1]."
    assert backend.auto_generate(st).startswith("Toutes tes sources sont prêtes")
    assert backend.auto_generate(st) is None                                 # course queued: not twice
    assert backend.auto_status(st)[0][1].startswith("en préparation")
    _run_jobs()
    assert backend.auto_generate(st).startswith("Cours prêt")                # then the revision sheet
    assert backend.auto_generate(st) is None
    student.stream.rewrite = json.dumps({"essentiel": [{"text": "Le code secret est ZEBRA-42 [1]."}]})
    _run_jobs()
    assert [s for _, s in backend.auto_status(st)] == ["prêt", "prêt"] and backend.auto_generate(st) is None
    connect().execute("INSERT INTO documents (id, notebook_id, filename, sha256, kind, mime, size_bytes, path, status,"
                      " created_at, updated_at) VALUES ('d2', ?, 'x.pdf', 'y', 'pdf', 'application/pdf', 1, 'f',"
                      " 'queued', '2026-12-01', '2026-12-01')", (st.notebook_id,))
    backend.refresh_sources(st)
    assert backend.auto_generate(st) is None                                 # a source is not ready yet
