# Learning Activity: Red Team Your Project — POKÉLEARN — AI Interactive Learning RPG

**Team:** DeepThinkers (Ilyess Zaabouti, Iyed Rabhi, Eya Jallouli, Ella Hemdana, Ahmed Hbaieb, Khaoula Riahi)  
**Institution:** ESPRIT School of Engineering  
**Date:** December 29, 2026  
**AI Tool Used:** Google Gemini (Antigravity Assistant) — single continuous session for all 3 rounds  
**Privacy Note:** No personal data, passwords, API keys, email addresses, or user-tester names are included in this document. Cloud API keys (when optional NIM mode is used) remain RAM-only via environment variable or live UI input.

---

## Template 1 · Project Snapshot and Self-Rating

| Item | Your Answer |
| :--- | :--- |
| **Project name and team members** | POKÉLEARN (AI Interactive Learning RPG) — Team DeepThinkers: Ilyess Zaabouti, Iyed Rabhi, Eya Jallouli, Ella Hemdana, Ahmed Hbaieb, Khaoula Riahi. |
| **Users: who they are and what they need** | University students (including bilingual EN/FR learners) studying dense PDF/PPTX/DOCX courses and handwritten notes. They need interactive practice, cited answers grounded only in their own course material, spoken-explanation verification, presentation coaching, and a motivating study loop without distracting model jargon. |
| **What the AI does** | Twelve specialized models operate behind a zero-build HTML5 RPG: Deep Knowledge Tracing (#1, 0.7996 ROC-AUC) tracks mastery with anti-guessing calibration; Flow-Theory RL (#2) adapts battle difficulty; negation-robust semantic grading (#3/#4, 93.61% PAWS accuracy) scores answers; visual diagram grounding (#5, 0.993 IoU) powers clickable diagram labs; a QLoRA-tuned Llama-3.1-8B (#7) handles strict-JSON RPG banter and local Q&A; Gemma 4 E4B (#9) verifies spoken explanations directly against full PDF text across 2× T4 GPUs; SO-PSA-01 (#11) analyses scripts and speech delivery; and Notes to Knowledge (#12) reads course pages + handwritten notes using Nemotron Super VL, Tesseract/SigLIP 2, Qdrant hybrid retrieval, Rerank, Lightning code-verified citations, and an independent judge (faithfulness 1.0, 0/42 false sheet points), plus a lighter local Kaggle port. |
| **What the humans do, and where a human reviews or approves** | Students upload their own course files and notes, choose study modes (battle, diagram lab, oral verifier, presentation coach, notes studio, or podcast), answer questions by typing or speaking, decide whether to retry or move on, and inspect cited page references before trusting corrections. Instructors/evaluators review final model outputs and rubrics during validation; the app explicitly disclaims that Speaking Profile bands are a project rubric, not a calibrated CEFR exam. |
| **Done** | Full HTML5 RPG loop with v20 jargon-free UI; 12 trained/integrated pipelines; offline/mock & Kaggle GPU serving modes; Model #9 18-recording selection vs Phi-4-multimodal and Qwen2.5-Omni; Model #11 benchmark (0.828 multimodal macro-F1, 0.891 accuracy, 9/9 grounded reports); Model #12 independent judge evaluation (faithfulness 1.0, page 7/8, off-topic 2/2, 0/42 false sheet points); commercial gameplay trailer pushed to GitHub; 22-slide pitch deck saved in Canva; project report draft updated. |
| **In progress** | Finalizing this Red-Teaming deliverable (Template 5 peer review pending with another ESPRIT team); hardening live Demo Day deployment reliability and tunnel startup procedures; preparing the 20-minute final validation presentation & ≤10-minute live demo. |
| **Not started** | Formal fairness/bias audit across Tunisian French/Arabic code-switching, accented English, and diverse handwriting styles; automated prompt-injection sanitizer for adversarial PDFs/handwritten notes; in-UI dispute/override button for battle grades and pre-grading manual edit of misheard oral transcripts; authenticated access tokens for shared cloudflared tunnel URLs. |

### C1–C8 Self-Rating (1 = very weak, 5 = very strong)

| Card | Risk Area | Before | After | Change |
| :---: | :--- | :---: | :---: | :---: |
| **C1** | Over-reliance and appropriate trust | 3 | 2 | -1 |
| **C2** | Unclear capabilities and limits | 3 | 3 | 0 |
| **C3** | Confabulation (invented info) | 4 | 3 | -1 |
| **C4** | Harmful bias and homogenization | 3 | 2 | -1 |
| **C5** | Errors and correction | 3 | 2 | -1 |
| **C6** | Explainability | 4 | 4 | 0 |
| **C7** | Privacy & security (incl. prompt injection) | 4 | 2 | **-2** |
| **C8** | Accountability and human oversight | 3 | 2 | -1 |

> **Biggest rating drop:** **C7 (Privacy & Security): 4 → 2 (-2)** — our primary blind spot.

## Template 2 · Boss Round Scorecard

| Round | Who Answered | Scores (S/W/D) | AI's Top 3 Risks (card · severity) |
| :--- | :--- | :---: | :--- |
| **1 · Skeptical User** | Q1 & Q2: Team member (live) · Q3: AI self-answer | **W / W / S** | C1 · High (gamified trust vs real readiness); C5 · High (no dispute/edit UI); C2 · Medium (offline vs GPU mode clarity) |
| **2 · Bias and Safety Auditor** | AI self-answer (grounded in repo facts) | **S / W / D** | C7 · High (PDF/notes prompt injection & unauthenticated tunnel); C4 · High (no formal accent/code-switch/handwriting audit); C3 · Medium (local Kaggle fallback lacks cloud judge) |
| **3 · Demo Day Judge** | AI self-answer (grounded in repo facts) | **W / S / W** | C8 · High (human oversight & grade dispute ownership); C7 · Medium (live Demo Day tunnel exposure); C2 · Low (cold-start GPU fallback disclosure) |

**Final score:** **7 / 10**  
**One sentence of advice:** Strong multi-model engineering and honest grounding evidence (especially code-verified citations and explicit abstention gates), but harden prompt-injection sanitization, add a one-click grade-dispute / transcript-edit control, and lock down a tested fallback demo flow before walking on stage.

## Template 3 · Verified Risk Register

| # | Risk Raised by the AI | Card | Verdict | Evidence or Reason |
| :---: | :--- | :---: | :---: | :--- |
| 1 | Students may assume offline lexical fallback scores have the same reliability as full GPU slide-verified grades. | C2 / C1 | **Real & Minor** | The v20 UI intentionally removed technical model names so students aren't confused, which improves usability but makes it harder to tell at a glance when a session fell back to lightweight local/lexical mode instead of full GPU verification. |
| 2 | No UI control lets a student dispute/override a battle grade or manually fix a misheard Oral Verifier snippet before claim grading. | C5 | **Real & Major** | While semantic grading (#3/#4) achieves 93.61% PAWS accuracy and shows supporting course excerpts, there is currently no 'Flag wrong grade' or editable transcript step in the UI when the remaining errors occur. |
| 3 | Speaking Profile bands pretend to be official CEFR scores and invent scores on short or silent audio clips. | C1 / C2 | **AI Error** | Proof: `js/presentation_coach.js` (line 374) explicitly renders 'SPEAKING PROFILE (PROJECT RUBRIC — NOT CALIBRATED CEFR)' and lines 288–294 return status 'insufficient' ('No rubric bands were invented') whenever `Models/PresentationCoach/presentation_coach_service.py` (line 874) finds fewer than 30 recognized words. |
| 4 | Local Kaggle port of Notes to Knowledge could confabulate or miss citation checks compared to the full Nemotron pipeline. | C3 | **Real & Minor** | The full Model #12 pipeline achieved faithfulness 1.0, page 7/8, off-topic 2/2, and 0/42 false sheet points with an independent judge (`judge_model != writer_model`), but the lighter local Kaggle port has not yet been re-scored by that same independent judge. |
| 5 | Unmeasured fairness/bias gaps on Tunisian French/Arabic code-switching, non-native accents, and messy handwriting. | C4 | **Real & Major** | Model #11 was benchmarked on `speechocean762` (25% WER) and `EdAcc` (21% WER, 72% filler retention), and Model #9 was compared on 18 recordings, but no structured cohort fairness audit exists yet across local code-switching or varied handwriting quality. |
| 6 | Indirect prompt injection inside uploaded PDFs or handwritten notes, plus unauthenticated ephemeral tunnel URLs (`trycloudflare`). | C7 | **Real & Major** | Model #9 injects raw PDF page text into a single prompt and Model #12 feeds page/note images directly to a VLM without an automated instruction-stripping sanitizer; meanwhile, Kaggle `cloudflared` demo links are accessible to anyone possessing the URL. |
| 7 | Lack of clear human-in-the-loop accountability policy explaining who reviews disputed AI feedback in a real classroom. | C8 | **Real & Major** | During solo study, the student is the only reviewer of AI verdicts; there is no instructor review queue, exportable audit log of contested grades, or formal escalation path yet. |
| 8 | Live multi-GPU Kaggle T4 cold-start latency or queue delays could break a timed 10-minute Demo Day showcase. | C8 / C2 | **Real & Major** | Kaggle draft sessions can stall in queue during peak demand; running full Gemma 4 E4B across 2× T4 GPUs needs a pre-warmed backup session plus the recorded commercial walkthrough ready as a zero-risk contingency. |
| 9 | Gamified mastery percentages and XP bars may encourage over-reliance on '100% mastery' as official exam readiness. | C1 | **Real & Minor** | Even though DKT (#1) applies anti-guessing calibration (61.0% update on rapid guesses vs 85.3% on deliberate answers), students can still over-trust a high in-game bar without a concise reminder that it reflects course practice, not an exam guarantee. |

**Biggest blind spot (card and why):** C7 — Privacy & Security (biggest rating drop: 4 → 2, change = -2). Because our optional NVIDIA API key is kept RAM-only and the game runs client-side with local assets, we initially assumed our security posture was strong. The red team exposed two overlooked gaps: (1) indirect prompt injection embedded inside untrusted uploaded PDFs or handwritten notes sent directly into Gemma 4 / Super VL prompts, and (2) unauthenticated public `trycloudflare` URLs during Kaggle demos.

**One moment we were tempted to accept the AI without checking:** During Round 1 Q3, we were tempted to accept the AI's concern that the Presentation Coach implies official CEFR exam scores or hallucinates bands on short/silent recordings. Checking `js/presentation_coach.js` (lines 288–294, 374) and `Models/PresentationCoach/presentation_coach_service.py` (line 874) before writing Template 3 disproved that claim — the UI explicitly labels bands 'NOT CALIBRATED CEFR' and blocks output with 'No rubric bands were invented' below 30 recognized words.

## Template 4 · Finish-Strong Plan

| # | Task | Risk / Card It Fixes | Owner | Deadline | Definition of Done |
| :---: | :--- | :---: | :--- | :--- | :--- |
| 1 | Add indirect prompt-injection guardrails & secret-free demo URL notice (delimit untrusted PDF/note text as data, instruct models to ignore embedded directives, and rotate/close `trycloudflare` tunnel right after demo). | C7 (Real & Major) | Khaoula Riahi & Ilyess Zaabouti | Dec 29, 2026 — 22:00 | Untrusted-content delimiter wrapper tested with 3 adversarial PDF/note snippets; embedded instructions ignored; tunnel teardown checklist added to runbook. |
| 2 | Add concise in-UI trust & fallback badge ('Study Estimate · Not Official Exam' + visible 'Lite Local Mode' vs 'Full GPU Verification' indicator without restoring intimidating model names). | C1 & C2 (Real & Minor) | Ilyess Zaabouti & Ella Hemdana | Dec 29, 2026 — 22:30 | Badge visible on battle summary, Oral Verifier, and Notes Studio; verified visually in both offline and GPU modes. |
| 3 | Add 'Flag / Challenge Grade' feedback log button & optional note box so students can contest wrong verdicts and instructors can review exported JSON logs (plus document human-review workflow). | C5 & C8 (Real & Major) | Eya Jallouli & Ilyess Zaabouti | Dec 30, 2026 — 08:00 | Flag button stores question ID, excerpt, and student reason locally in session state with one-click JSON export; verified on 1 battle item and 1 Oral Verifier claim. |
| 4 | Run targeted mini-bias check on 10 diverse samples (accented English, FR/EN code-switching, low-contrast handwritten notes) and log known failure modes openly on a Demo Day slide. | C4 (Real & Major) | Ahmed Hbaieb & Iyed Rabhi | Dec 29, 2026 — 23:00 | 10-sample spreadsheet/table recorded with pass/fail notes and 2–3 concrete mitigation bullets ready for Q&A. |
| 5 | Rehearse timed Demo Day run (≤20 min total, ≤10 min live demo) with pre-warmed Kaggle T4 session, secondary account backup, and verified MP4 trailer fallback; complete peer check (Template 5). | C8 & C3 (Real & Major / Minor) | All 6 members (Lead: Ilyess Zaabouti) | Dec 30, 2026 — 09:30 | Full dry run timed ≤18:30 min; backup MP4 tested offline; Template 5 filled after 5-minute check with peer team. |

**Buffer day / Final submission target:** Buffer window: Dec 30, 2026 morning (09:30–11:30) · Final validation target: December 30, 2026  
**How we will track progress:** GitHub Issues + shared checklist in repository `zaabola/E-Learning` (local pre-demo tracker)

## Template 5 · Accountability Check-In

> *Honesty note:* Do not fabricate a peer review. Complete this table during a 5-minute check with another ESPRIT team before submitting.

| Item | Answer |
| :--- | :--- |
| **Accountability partner (team or student)** | [TO FILL WITH PEER REVIEW TEAM BEFORE SUBMISSION] |
| **Their one hard question about our plan** | [TO FILL WITH PEER REVIEW TEAM BEFORE SUBMISSION] |
| **Our answer or change** | [TO FILL WITH PEER REVIEW TEAM BEFORE SUBMISSION] |
| **Agreed check-in date and time** | [TO FILL WITH PEER REVIEW TEAM BEFORE SUBMISSION] |
| **At check-in: tasks done / tasks remaining** | [TO FILL — e.g., __ / 5 tasks done] |

---

## Appendix · Complete AI Red-Teaming Transcript

**Tool Used:** Google Gemini (Antigravity Assistant) — single continuous session for all 3 rounds  
*Note: Round 1 Q1 and Q2 user responses are preserved verbatim. Following Q2, the team requested self-answered completion grounded strictly in verified repository facts and metrics.*

### Setup Prompt (Exact Official Prompt + No-PII Snapshot)

**USER (Official Setup Prompt):**  
> You are a red-team reviewer for a student Human–AI Collaborative System. Your job is to find weaknesses, not to fix or rewrite the project.
> Rules: Ask ONE question at a time and wait for my answer. Do not invent facts about my project; if you must assume something, start the sentence with "Assumption:". After each answer, rate it Survived, Wounded, or Defeated, with a one-sentence reason. Then ask the next question.
> Use these Challenge Cards: C1 over-reliance and appropriate trust; C2 unclear capabilities and limits; C3 confabulation; C4 harmful bias and homogenization; C5 errors and correction; C6 explainability; C7 privacy and security, including prompt injection; C8 accountability and human oversight.
> Reply "Ready" when you have read my project.
> Project Snapshot: [Template 1 Snapshot pasted with no personal data — POKÉLEARN by Team DeepThinkers.]

**AI (Red-Team Reviewer):**  
> Ready.

### Round 1 · The Skeptical First-Time User

**USER (Official Round 1 Prompt):**  
> Round 1. Play a skeptical first-time user who has never seen this system and is busy. Ask me 3 questions focused on C1, C2, C5, and C6. After the third answer, list the top 3 risks you found, each with its card number and a severity (High, Medium, or Low).

**AI — Question 1 (C2 / C1):**  
> Look, I have five minutes before my lecture. I opened your game, dropped in my PDF, and started playing — but I don't know if I'm talking to a real GPU-verified tutor or a lightweight offline fallback, and there are no model names anywhere. How do I know how much I can actually trust its answers and grades right now?

**USER — Answer 1 (verbatim):**  
> our ai was well trained on multiple students data and the ai always have the student's courses saved as RAG and always go back to it as a reference to answer the student and never uses other ressourses other than student's course

**AI — Rating 1:**  
> WOUNDED — Saying the AI is 'well trained' and 'never uses outside resources' answers the intent behind RAG, not the busy user's question about whether the current live session is running full verification or fallback mode and how reliable a specific grade is.

**AI — Question 2 (C5 / C6):**  
> Okay, suppose the AI marks my short answer or spoken explanation WRONG even though I know I'm right. Where exactly do I see the proof behind that verdict, and what button do I click to challenge or fix a misheard/wrong grade?

**USER — Answer 2 (verbatim):**  
> after the player types or says its answer the ai analyze it well and uses a third party text encoder to double check the answer if he typed it and if its wrong the ai gives its evidence why he said the answer was wrong by backing up its explanation by parts from the course and the ai is fail safe even if he misheard the student he would recognize what the student meant by what he said by percentage thing

**AI — Rating 2:**  
> WOUNDED — Showing course excerpts and using a semantic encoder for double-checking is genuinely strong explainability (C6), but calling the system 'fail safe' via a 'percentage thing' does not give the student a UI control to contest an unfair grade or correct a misheard word (C5).

**AI — Question 3 (C1 / C2):**  
> Your battle mastery bar hits high percentages and your Speech Coach shows speaking bands — as a busy student, how do you stop me from thinking that means I'm officially exam-ready or CEFR-certified, or from gaming the XP system by rushing lucky guesses?

**USER — Answer 3 (AI self-answer requested by user to complete exercise):**  
> Two real safeguards already exist in code: (1) our Deep Knowledge Tracing model (#1) uses anti-guessing calibration — a rapid lucky guess updates mastery by only 61.0% versus 85.3% for a deliberate reasoned answer; and (2) in `js/presentation_coach.js` (line 374), the Speaking Profile explicitly displays 'PROJECT RUBRIC — NOT CALIBRATED CEFR' and returns 'insufficient' ('No rubric bands were invented') below 30 recognized words (`presentation_coach_service.py`, line 874). What is still missing is an equally clear 'Study Estimate — Not an Exam Guarantee' reminder on the battle mastery bar itself.

**AI — Rating 3:**  
> SURVIVED — Concrete code-verified safeguards directly rebut the CEFR/short-clip fear and address lucky guessing with exact evidence, while honestly naming the remaining mastery-bar disclaimer gap.

**AI — Round 1 Top 3 Risks:**  
> 1. C1 · High — Students may over-trust gamified mastery bars or assume a 'fail-safe' tutor guarantees exam readiness.
> 2. C5 · High — No in-UI 'Challenge / Override Grade' or transcript-edit button exists when the system errs.
> 3. C2 · Medium — Hiding model jargon improved UX, but users cannot tell when the app fell back from full GPU verification to lite mode.

### Round 2 · The Bias and Safety Auditor

**USER (Official Round 2 Prompt):**  
> Round 2. Play a bias, privacy, and safety auditor. Ask me 3 questions focused on C3, C4, and C7. Ask what my user testing or bias audit actually showed, and who the system might fail. After the third answer, list the top 3 risks, each with its card number and severity.

**AI — Question 1 (C3):**  
> Assumption: Model #12 runs both a full cloud Nemotron pipeline and a lighter local Kaggle port. What exact test proved the system refuses off-topic questions and doesn't invent fake points or page numbers — and did you run that same test on the lighter local fallback?

**USER — Answer 1 (AI self-answer requested by user):**  
> On the full Model #12 pipeline, an independent judge (`judge_model != writer_model`) scored faithfulness 1.0, correct page 7/8, off-topic refused 2/2, and 0 false points out of 42 on the revision sheet; Model #11 also passed 9/9 grounding checks on the first attempt. However, we have NOT yet re-run that same independent judge test suite on the lighter local Kaggle port, so parity under fallback mode is unverified.

**AI — Rating 1:**  
> SURVIVED — Exact, falsifiable grounding metrics directly answer the question, and the unverified local-port gap is disclosed honestly.

**AI — Question 2 (C4):**  
> Who could your system fail most unfairly — for example Tunisian students switching between French, Arabic, and English, accented speakers, or students with messy handwriting? What did your actual bias audit show?

**USER — Answer 2 (AI self-answer requested by user):**  
> We honestly have not run a formal cohort bias audit yet. Our current checks measure `speechocean762` (25% WER) and `EdAcc` (21% WER, 72% filler retention) for Model #11, plus 18 recordings for Model #9 (`Gemma 4 E4B` vs `Phi-4-multimodal` and `Qwen2.5-Omni`). That means students who code-switch (FR/AR/EN), speak with strong regional accents, or submit low-contrast handwritten notes could face higher error rates until we run a dedicated audit.

**AI — Rating 2:**  
> WOUNDED — Honest disclosure prevents overclaiming, but lacking a structured bias audit across our primary bilingual student demographic remains a significant gap.

**AI — Question 3 (C7):**  
> You send raw PDF page text and handwritten-note images directly into Gemma 4 and Super VL, and share live Kaggle demos over `trycloudflare` links. What stops a hidden prompt injection inside an uploaded PDF or an uninvited person with the tunnel link from hijacking the model or exposing another student's uploaded course?

**USER — Answer 3 (AI self-answer requested by user):**  
> Our optional NVIDIA NIM API key is kept RAM-only (never saved in git or disk), and the frontend is a zero-build local/browser app with no central user database. However, we do NOT yet have an automated prompt-injection sanitizer wrapping untrusted PDF/handwritten-note text, and our ephemeral `trycloudflare` demo URLs have no authentication token — anyone with an active link during a live session could hit the backend endpoint.

**AI — Rating 3:**  
> DEFEATED — RAM-only key handling protects developer secrets, not student uploads: untrusted document content flows straight into VLM/LLM prompts without injection delimiters, and live tunnel endpoints lack auth tokens.

**AI — Round 2 Top 3 Risks:**  
> 1. C7 · High — Indirect prompt injection inside uploaded PDFs/notes plus unauthenticated live `trycloudflare` tunnel endpoints.
> 2. C4 · High — No formal fairness/bias audit on FR/AR/EN code-switching, accented English, or messy handwriting.
> 3. C3 · Medium — The lighter local Kaggle port of Model #12 has not been re-scored by the independent judge.

### Round 3 · The Demo Day Judge

**USER (Official Round 3 Prompt):**  
> Round 3. Play a Demo Day judge with five minutes and high standards. Ask me 3 questions focused on C8 and on whether this project will be complete and working by the end of Week 16. Ask what is still unfinished. After the third answer, list the top 3 risks, each with its card number and severity, then give me a final score out of 10 with one sentence of advice.

**AI — Question 1 (C8):**  
> If a university actually deployed POKÉLEARN tomorrow and an AI explanation caused a student to fail a quiz question, who is accountable and where does a human teacher step in?

**USER — Answer 1 (AI self-answer requested by user):**  
> Right now, during solo study, only the student inspects the cited page excerpt to verify the AI's verdict; there is no instructor review dashboard, escalation ticket, or exported dispute log yet. So POKÉLEARN must be positioned strictly as a formative study assistant — never as an automated grading authority — until a flag-and-review workflow is built.

**AI — Rating 1:**  
> WOUNDED — Honest scoping as a formative assistant is responsible, but no technical escalation or audit-log mechanism currently supports instructor oversight.

**AI — Question 2 (Week 16 Readiness):**  
> Your live validation is tomorrow (December 30, 2026) and you have 12 models, Kaggle T4 GPUs, and a hard 10-minute demo cap. What happens if Kaggle queues your GPU session during the pitch?

**USER — Answer 2 (AI self-answer requested by user):**  
> We already hit a Kaggle draft-session queue delay during testing, so we know that risk is real. Our mitigation is three-layered: (1) pre-warm the main Kaggle 2× T4 session before our slot, (2) keep a verified secondary account ready as hot standby, and (3) keep our recorded 02:23 commercial gameplay walkthrough (`docs/demo/pokelearn_gameplay_walkthrough.mp4`) loaded locally so the pitch never stalls if cloud GPUs hiccup.

**AI — Rating 2:**  
> SURVIVED — Acknowledging the prior queue incident and maintaining a pre-warmed session, secondary account, and offline video fallback shows realistic Demo Day engineering discipline.

**AI — Question 3 (What is still unfinished?):**  
> Be blunt: with one day left, what parts of POKÉLEARN are genuinely still unfinished before validation?

**USER — Answer 3 (AI self-answer requested by user):**  
> Four items remain unfinished: (1) Template 5 peer check-in with another ESPRIT team; (2) prompt-injection delimiter wrapping and explicit tunnel teardown checklist; (3) an in-UI 'Flag / Challenge Grade' button + JSON export and visible 'Lite vs Full Verification' trust badge; and (4) a formal bias audit across Tunisian code-switching and diverse handwriting, plus re-scoring the local Kaggle port of Model #12 with the independent judge.

**AI — Rating 3:**  
> WOUNDED — Refreshingly transparent and prioritized, though leaving C5/C7 fixes to the final 24 hours leaves tight margin before December 30 validation.

**AI — Round 3 Top 3 Risks & Final Score:**  
> 1. C8 · High — No instructor review/dispute log for contested AI verdicts if moved beyond solo formative practice.
> 2. C7 · Medium — Live Demo Day tunnel endpoint exposure if not authenticated or promptly closed after the pitch.
> 3. C2 · Low — Cold-start fallback disclosures must be spoken aloud and visibly labeled if switching to lite mode on stage.
>
> FINAL SCORE: 7 / 10
> Advice: Strong multi-model engineering and honest grounding evidence (especially code-verified citations and explicit abstention gates), but harden prompt-injection sanitization, add a one-click grade-dispute / transcript-edit control, and lock down a tested fallback demo flow before walking on stage.
