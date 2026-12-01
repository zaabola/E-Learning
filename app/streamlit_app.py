"""AI Oral Presentation Coach: prepared speech comparison + English speaking feedback.

    .venv/Scripts/python -m streamlit run app/streamlit_app.py

Everything runs on this computer (no cloud APIs). Three ways to give the audio, ONE pipeline:
  1. Record with a live transcript preview (default: this computer's microphone, raw signal)
  2. Record in the browser (the browser applies echo cancellation, noise suppression and
     automatic gain control; Streamlit's st.audio_input cannot turn them off)
  3. Upload an audio file
The comparison is multimodal: the transcript path (Whisper + NLI) and the audio path (a local
audio-language model that hears the recording itself) label every script idea.
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from psa.config import Settings  # noqa: E402
from psa.pipeline import Pipeline  # noqa: E402
from psa.schemas import (ADHERENCE_FRAMING_NOTE, CaptureMode, MatchLabel,  # noqa: E402
                         PipelineStatus, Tone)
from psa.stages.asr import retime_transcript  # noqa: E402
from psa.stages.ideas import RuleBasedIdeaExtractor  # noqa: E402
from psa.stages.script import load_script  # noqa: E402
from psa.storage import cleanup_old, delete_session, new_session_dir  # noqa: E402

st.set_page_config(page_title="Presentation Coach", page_icon="🎤", layout="wide")
S = st.session_state
SETTINGS = Settings()

LABEL_ICON = {MatchLabel.EQUIVALENT: "✅ communicated", MatchLabel.PARTIAL: "🟡 partly",
              MatchLabel.CONTRADICTION: "⚠️ different meaning",
              MatchLabel.NOT_DETECTED: "⬜ not detected", MatchLabel.UNCERTAIN: "❔ uncertain",
              MatchLabel.ADDITIONAL: "➕ your own idea"}


def ts(t):
    if t is None:
        return ""
    m, s = divmod(int(round(t)), 60)
    return f"{m:02d}:{s:02d}"


@st.cache_resource(show_spinner=False)
def get_pipeline(use_llm: bool, use_audio_lm: bool) -> Pipeline:
    return Pipeline(SETTINGS, use_llm=use_llm, use_audio_lm=use_audio_lm)


@st.cache_resource(show_spinner=False)
def startup_cleanup() -> int:
    return cleanup_old(SETTINGS.storage)


def session_dir() -> Path:
    if "session_dir" not in S or not Path(S.session_dir).exists():
        S.session_dir = str(new_session_dir(SETTINGS.storage))
    return Path(S.session_dir)


def reset_audio():
    for k in ("audio_path", "capture_mode", "result", "live"):
        S.pop(k, None)


startup_cleanup()

# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    style = st.radio("Report style", ["Neutral", "Playful"], horizontal=True,
                     help="The assessment is identical in both styles. Playful humour is only "
                          "used when every result is reliable.")
    use_llm = st.toggle("Use the local language model", value=True,
                        help="Writes the report and checks ambiguous idea matches. If it is off "
                             "or unavailable, a fixed template report is used.")
    use_audio_lm = st.toggle("Let the audio model listen too", value=SETTINGS.crossmodal.enabled,
                             help="A local audio-language model hears your recording directly "
                                  "and checks every script idea, independently of the "
                                  "transcript. Adds about one minute per minute of speech.")
    st.divider()
    st.markdown(
        "**Privacy**  \n"
        "- Everything is processed **on this computer**. No audio or text is sent to any "
        "online service.  \n"
        "- The microphone opens only when you press *Record*, and stops when you press *Stop*.  \n"
        f"- Recordings are kept in this computer's `{SETTINGS.storage.uploads_dir}` folder and "
        f"deleted when you press *Delete my recording*, or automatically after "
        f"{SETTINGS.storage.retention_hours:g} hours.")
    if "session_dir" in S and st.button("🗑️ Delete my recording", use_container_width=True):
        delete_session(S.session_dir, SETTINGS.storage)
        reset_audio()
        S.pop("session_dir", None)
        st.success("Your recording and its analysis were deleted.")

st.title("Presentation Coach")
st.caption("Compare your talk with your prepared script, and get friendly feedback on your "
           "spoken English.")

# --------------------------------------------------------------------------- step 1: script
st.subheader("1 · Your prepared script")
title = st.text_input("Topic or title (optional)", key="title")
tab_paste, tab_file = st.tabs(["Paste text", "Upload a file (TXT, DOCX, PDF)"])
with tab_paste:
    pasted = st.text_area("Script", height=160, key="script_text",
                          placeholder="Paste the text you prepared for your presentation…")
with tab_file:
    up = st.file_uploader("Script file", type=["txt", "docx", "pdf", "md"], key="script_file")

script = None
try:
    if up is not None:
        script = load_script(filename=up.name, data=up.getvalue())
    elif pasted.strip():
        script = load_script(text=pasted)
except Exception as exc:  # unreadable document
    st.error(f"The script could not be read: {exc}")
if script is not None:
    _ex = RuleBasedIdeaExtractor()
    _all = _ex.from_script(script.paragraphs)
    ideas = [u for u in _all if u.weight > 0]
    for w in script.warnings:
        st.warning(w)
    _st = _ex.last_structure
    if _st.get("structured"):
        n_head = sum(1 for u in _all if u.weight == 0)
        st.caption(f"Structured document: {len(_st.get('sections', []))} sections; "
                   f"{n_head} heading(s) shown but not counted; table rows read as one idea each.")
    with st.expander(f"Your script has {len(ideas)} ideas"):
        for u in ideas:
            st.markdown(f"**{u.id}** · {u.text}")

# --------------------------------------------------------------------------- step 2: audio
st.subheader("2 · Your presentation audio")
mode = st.radio("How do you want to give your talk?",
                ["Record with live transcript", "Upload an audio file"],
                horizontal=True, key="audio_mode", on_change=reset_audio)



if mode == "Record with live transcript":
    st.caption("Uses this computer's microphone. While you speak, a quick preview of the "
               "transcript appears. The preview is **not** used for feedback: after Stop, the "
               "whole recording is transcribed again with the more accurate model.")
    live = S.get("live")
    c1, c2, c3 = st.columns(3)
    if live is None or not live.recording:
        if c1.button(" Start recording", type="primary", use_container_width=True):
            from psa.live import LiveTranscriber

            try:
                S.live = LiveTranscriber(SETTINGS.asr,
                                         max_duration_s=SETTINGS.quality.max_duration_s)
                S.live.start()
                S.pop("audio_path", None)
                st.rerun()
            except Exception as exc:
                st.error(f"The microphone could not be opened: {exc}")
    else:
        if c1.button("Stop", type="primary", use_container_width=True):
            p = live.stop(session_dir() / "recording_live.wav")
            S.audio_path, S.capture_mode = str(p), CaptureMode.MICROPHONE
            st.rerun()
        if c2.button("Discard", use_container_width=True):
            live.discard()
            reset_audio()
            st.rerun()

    @st.fragment(run_every=0.5)
    def live_panel():
        lv = S.get("live")
        if lv is None:
            return
        if lv.recording:
            el = lv.recorder.elapsed_s
            lvl = max(0.0, min(1.0, (lv.recorder.level_dbfs + 60) / 60))
            st.markdown(f"**Recording** · {int(el // 60):02d}:{int(el % 60):02d}")
            st.progress(lvl, text="Microphone level")
        elif "audio_path" not in S and lv.recorder.elapsed_s > 0:
            st.rerun()  # stopped by the maximum duration
        txt = lv.live
        if txt.text or lv.recording:
            st.markdown("**Live preview (not scored)**")
            st.markdown(f"{txt.committed} <span style='opacity:.55'>{txt.tentative}</span>",
                        unsafe_allow_html=True)
        for e in txt.errors[-1:]:
            st.caption(f"Preview unavailable: {e}")

    live_panel()

else:
    st.caption("Accepted: WAV, MP3, M4A, FLAC, OGG, WEBM. It goes through exactly the same "
               "analysis as a recording.")
    f = st.file_uploader("Audio file", type=["wav", "mp3", "m4a", "flac", "ogg", "webm", "aac", "mp4"],
                         key="audio_file")
    if f is not None:
        p = session_dir() / f"upload{Path(f.name).suffix.lower()}"
        p.write_bytes(f.getvalue())
        S.audio_path, S.capture_mode = str(p), CaptureMode.UPLOAD

if S.get("audio_path") and Path(S.audio_path).exists() and mode != "Record in the browser":
    st.audio(S.audio_path)
    if st.button("Record or choose again"):
        reset_audio()
        st.rerun()

# --------------------------------------------------------------------------- step 3: analyse
st.subheader("3 · Analyse")
FOCUS = {"Automatic ": None}
focus_choice = st.radio(
    "Comparison focus", list(FOCUS), horizontal=True, key="focus",
    help="A pitch summarises a longer presentation, so its details are not expected. "
         "Automatic compares the script's speaking time with your recording and chooses "
         "pitch mode when the script is much longer.")
ready = script is not None and S.get("audio_path") and Path(S.audio_path).exists()
if not ready:
    st.info("Add your script and your audio to continue.")


class FinishJob:
    """Progressive results: runs Pipeline.finish() (audio model, then the LLM report) in a
    background thread while the first results are already on screen. No st.* calls here."""

    def __init__(self, pipe, res, out_path: Path):
        self.stage = ("The audio model is listening to your recording" if "audio" in res.pending
                      else "Writing your full report")
        self.result, self.error, self.started = None, None, time.time()
        self.thread = threading.Thread(target=self._run, args=(pipe, res, out_path), daemon=True)
        self.thread.start()

    def _run(self, pipe, res, out_path: Path) -> None:
        try:
            def prog(name, frac):
                self.stage = name
            out = pipe.finish(res, progress=prog)
            if out_path.parent.exists():         # the user may have deleted the session
                out_path.write_text(out.model_dump_json(indent=1), encoding="utf-8")
            self.result = out
        except Exception as exc:  # first results stay valid; say what failed
            self.error = f"{type(exc).__name__}: {exc}"


def analyse(transcript=None):
    pipe = get_pipeline(use_llm, use_audio_lm)
    tone = Tone.PLAYFUL if style == "Playful" else Tone.NEUTRAL
    with st.status("Analysing your presentation…", expanded=True) as box:
        bar = st.progress(0.0)
        line = st.empty()

        def progress(name, frac):
            bar.progress(min(frac, 1.0))
            line.markdown(f"**{name}…**")

        t0 = time.time()
        res = pipe.run(script=script, audio_path=S.audio_path, capture_mode=S.capture_mode,
                       tone=tone, title=title or None, transcript=transcript, progress=progress,
                       work_dir=session_dir(), focus=FOCUS[focus_choice], defer=True)
        box.update(label=(f"First results in {time.time() - t0:.0f} s" if res.pending
                          else f"Finished in {time.time() - t0:.0f} s"), state="complete",
                   expanded=False)
    S.result = res
    out = session_dir() / "result.json"
    out.write_text(res.model_dump_json(indent=1), encoding="utf-8")
    S.job = FinishJob(pipe, res, out) if res.pending else None


if ready and st.button("Analyse my presentation", type="primary"):
    analyse()

# --------------------------------------------------------------------------- results
@st.fragment(run_every=2)
def finish_status():
    job = S.get("job")
    if job is None:
        return
    if job.error:
        st.warning("The audio check or the full report could not be completed "
                   f"({job.error}). The results below stay valid.")
        S.job = None
        return
    if job.result is not None:
        S.result, S.job = job.result, None
        st.rerun()
    el = int(time.time() - job.started)
    st.info(f"⏳ **{job.stage}…** ({el // 60}:{el % 60:02d}). Your first results are below; "
            "they will update automatically when this finishes.")


res = S.get("result")
if res is not None:
    st.divider()
    finish_status()
    if res.status == PipelineStatus.INSUFFICIENT:
        st.error("We could not analyse this recording reliably, so no scores are shown.")
        for w in res.warnings:
            st.warning(w)
        st.stop()
    for w in res.warnings:
        st.warning(w)
    for n in res.notes:
        st.info(n)

    t_rep, t_cmp, t_speak, t_tr, t_tech = st.tabs(
        ["Report", "Script comparison", "Speaking", "Transcript", "Details"])

    with t_rep:
        if "report" in res.pending:
            st.caption("This is a quick summary. Your full written report is being prepared and "
                       "will replace it automatically.")
        st.markdown(res.report_markdown or "", unsafe_allow_html=True)
        st.download_button("Download report (Markdown)", res.report_markdown or "",
                           file_name="presentation_report.md")

    with t_cmp:
        a = res.adherence
        pc = res.pitch
        if pc is not None:
            ICON = {"covered": "covered", "partly": "partly", "contradicted": "different meaning",
                    "uncertain": "❔ uncertain", "not_covered": "not covered"}
            st.markdown(f"### {pc.label}")
            st.caption(pc.framing_note + " " + ADHERENCE_FRAMING_NOTE)
            c = st.columns(5)
            c[0].metric("Sections covered", f"{pc.covered} / {pc.n_sections}")
            c[1].metric("Partly", pc.partly)
            c[2].metric("Different meaning", pc.contradicted)
            c[3].metric("Not covered", pc.not_covered)
            c[4].metric("Uncertain", pc.uncertain)
            stext_all = {u.id: u.text for u in res.script_ideas}
            st.dataframe([{"Section": s_.title, "Result": ICON.get(s_.status, s_.status),
                           "Ideas in section": s_.n_ideas,
                           "What matched": "; ".join(stext_all.get(i, i)[:60] for i in s_.matched_ids[:3])}
                          for s_ in pc.sections], use_container_width=True, hide_index=True)
            detail = st.expander("Idea-by-idea details (details are not expected in a pitch)")
        else:
            detail = st.container()
    with t_cmp, detail:
        if pc is None:
            st.markdown(f"### {a.adherence_label.value}")
            st.caption(ADHERENCE_FRAMING_NOTE)
        c = st.columns(5)
        c[0].metric("Communicated", f"{a.label_counts.get('equivalent', 0)} / {a.n_script_ideas}")
        c[1].metric("Partly", a.label_counts.get("partial", 0))
        c[2].metric("Not detected", a.label_counts.get("not_detected", 0))
        c[3].metric("Different meaning", a.label_counts.get("contradiction", 0))
        c[4].metric("Your own ideas", a.additional_count)
        st.caption(f"Order of ideas: {a.organisation.value} · uncertain: "
                   f"{a.label_counts.get('uncertain', 0)}")
        xm = res.crossmodal
        if "audio" in res.pending:
            st.info("The audio model is still listening to your recording. Its check will be "
                    "added here automatically; ideas marked uncertain may then be decided.")
        if xm is not None and xm.scope == "priority":
            n_unc = sum(1 for m in res.matches if m.script_id and m.text_label == MatchLabel.UNCERTAIN)
            st.info(f"**Two checks.** Your script has {xm.n_ideas} ideas. The audio model "
                    f"listened to your recording itself and checked {xm.n_checked} of them: the "
                    f"{n_unc} the transcript check could not decide, plus "
                    f"{xm.n_checked - n_unc} others as a cross-check (for long scripts it checks "
                    "a selection, to keep the analysis fast).")
        elif xm is not None:
            st.info(f"**Two independent checks.** The transcript check and the audio model "
                    f"(which listened to your recording itself) agree on {xm.n_agree} of "
                    f"{xm.n_checked} script ideas. Where the transcript check was unsure, the "
                    "audio model decided.")
        elif use_audio_lm and "audio" not in res.pending:
            st.caption("The audio model was not used: " + res.models.get("audio_comparison", "off"))
        stext = {u.id: u.text for u in res.script_ideas}
        sp = {u.id: u for u in res.spoken_ideas}
        heard = {j.script_id: j for j in res.audio_judgements}
        rows = []
        for m in res.matches:
            units = [sp[i] for i in m.spoken_ids if i in sp]
            row = {"Script idea": stext.get(m.script_id, "—"),
                   "Result": LABEL_ICON.get(m.label, m.label.value),
                   "What you said": " ".join(u.text for u in units),
                   "Time": (f"{ts(units[0].start)}–{ts(units[-1].end)}" if units else "")}
            if xm is not None:
                j = heard.get(m.script_id)
                tl = m.text_label or m.label
                row["Transcript check"] = LABEL_ICON.get(tl, tl.value) if m.script_id else ""
                row["Audio model"] = LABEL_ICON.get(j.label, j.label.value) if j else ""
                row["Audio model heard"] = j.heard if j else ""
            row["Why"] = m.rationale
            rows.append(row)
        st.dataframe(rows, use_container_width=True, hide_index=True)
        if res.audio:
            starts = [(f"{ts(u.start)} · {u.text[:50]}", u.start) for u in res.spoken_ideas
                      if u.start is not None]
            if starts:
                pick = st.selectbox("Listen from a spoken idea", starts, format_func=lambda x: x[0])
                st.audio(res.audio.path, start_time=int(pick[1]))

    with t_speak:
        ev = {e.id: e for e in res.evidence}
        names = {"fluency": "Fluency", "grammar_accuracy": "Grammar and accuracy",
                 "vocabulary_range": "Vocabulary and range",
                 "coherence_organisation": "Coherence and organisation",
                 "pronunciation_intelligibility": "Pronunciation and intelligibility"}
        for d in res.dimensions:
            band = f"band {d.band} · {d.band_label}" if d.band else "not scored"
            with st.expander(f"**{names[d.dimension.value]}** — {band} · reliability: "
                             f"{d.reliability.value}", expanded=d.band is not None):
                for n in d.notes:
                    st.caption(n)
                for e in [x for x in res.evidence if x.dimension == d.dimension]:
                    when = f" ({ts(e.start)}–{ts(e.end)})" if e.start is not None else ""
                    flag = " · needs checking" if (e.uncertain or e.human_review) else ""
                    val = f" — {e.value:g} {e.unit}" if e.value is not None and e.unit else ""
                    st.markdown(f"- **{e.id}** {e.description}{val}{when}{flag}"
                                + (f"  \n  > {e.excerpt}" if e.excerpt else ""))

    with t_tr:
        st.caption("If the speech recogniser misheard something, correct it here and re-run. "
                   "Timestamps are kept for the words you did not change.")
        edited = st.text_area("Transcript", res.transcript.text, height=220, key="tr_edit")
        low = [w for w in res.transcript.words if w.raw_probability is not None
               and w.raw_probability < SETTINGS.quality.low_word_prob and not w.is_filler]
        if low:
            st.caption("Words the recogniser was unsure about: "
                       + ", ".join(f"{w.text} ({ts(w.start)})" for w in low[:15]))
        if st.button("Re-run with my corrections", disabled=edited.strip() == res.transcript.text):
            analyse(transcript=retime_transcript(res.transcript, edited))
            st.rerun()

    with t_tech:
        st.json({"status": res.status.value, "capture_mode": res.audio.capture_mode.value,
                 "timings_s": res.timings_s, "models": res.models,
                 "crossmodal": res.crossmodal.model_dump() if res.crossmodal else None,
                 "focus": res.focus.model_dump() if res.focus else None,
                 "script_structure": res.script_structure,
                 "audio": res.audio.model_dump(exclude={"speech_segments"}),
                 "report_generation": res.report_info})
        st.download_button("Download full result (JSON)", res.model_dump_json(indent=1),
                           file_name="presentation_result.json")
