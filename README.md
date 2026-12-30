# POKÉLEARN — 12-Model Multimodal Adaptive E-Learning RPG & Study Platform

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Play%20in%20Browser-brightgreen.svg)](https://zaabola.github.io/E-Learning/)
[![Gameplay Trailer](https://img.shields.io/badge/Gameplay%20Trailer-Watch%20Demo%20(2%3A23)-ff6b6b.svg)](https://zaabola.github.io/E-Learning/docs/demo/pokelearn_gameplay_walkthrough.mp4)
[![Red Teaming](https://img.shields.io/badge/Red%20Teaming-7%2F10%20Verified%20Audit-972837.svg)](docs/report/pokelearn_red_teaming.md)
[![Release](https://img.shields.io/badge/Release-v1.0.0-blue.svg)](https://github.com/zaabola/E-Learning/releases/tag/v1.0.0)
![Frontend](https://img.shields.io/badge/Frontend-HTML5%20%2F%20Vanilla%20JS%20(Zero%20Build)-E34F26.svg)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-12--Model%20AI-EE4C2C.svg)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An AI-powered adaptive educational RPG built in **vanilla HTML5 / Canvas / JavaScript** (zero build tools, double-click `file://` or static deploy) paired with a **12-model PyTorch & Multimodal AI backend** (`server.py` / `kaggle_run_game.py`). The platform transforms arbitrary academic courses—including live uploaded `.pdf`, `.pptx`, `.docx`, handwritten note photos, prepared speech scripts, and audio recordings—into an interactive GBA-style monster-catching adventure featuring grounded diagram puzzles, adaptive quiz battles, **AI-driven town, trail, gym & studio NPCs**, live **Presentation Training** (webcam/voice delivery + prepared script comparison), a **Gemma 4 E4B Oral Explanation Verifier**, an **EduCast AI Podcast Studio**, and a **Notes to Knowledge Study Library**.

* **Core Adaptive Tutoring Loop (`Models #1–#7`)**: Runs privacy-first with **zero webcam or microphone surveillance** (GDPR/FERPA compliant), inferring concept mastery, forgetting decay, and affective states strictly from in-game behavioral telemetry.
* **v20 Drapalla Region RPG & Student-Centered Polish**: Preserves the animated Mega Charizard X title screen and launches a course-adapted incoming-call intro into a 25-map world (`SAUDADE TOWN`, `LIMERICO TOWN`, `ROUTE 1 · FERNWAY`, interiors & gyms) featuring 43 placed NPCs, `32` local OGG audio tracks (`17` BGM / `7` ME / `8` SE), `333` layered avatar customizer PNGs (Wardrobe Mirror in `YOUR ROOM`), a 21-zone interactive Region Map with fast travel, overhead depth rendering (`saudade_overhead.png`), and golden-hour atmospheric effects. The `v19–v20` polish strips all internal AI model names from student-facing UIs, adds a live overworld corner HUD (`JOURNAL`, `MENU`, persistent `SFX ON/OFF`), clickable bottom proximity prompt pills, golden prop glints, responsive breakpoints, a `pokelearn-v20` service worker, and zero-noise GitHub Pages offline fallback.
* **Opt-In Presentation Training (`Models #8 & #11` / `YOUR ROOM` PC `[1]` & `SAUDADE ORAL ARENA`)**: Unifies `[A] LIVE DELIVERY (CAM + MIC)` (`Models/OralCoach/`) and `[B] SCRIPT & SPEECH REPORT` (`Models/PresentationCoach/psa/`, Module SO-PSA-01) inside the bedroom Studio PC (also accessible via `Coach KAIA` in `SAUDADE ORAL ARENA` and `ENTER -> ORAL STUDIO`), immediately releasing all media tracks on exit.
* **Oral Explanation Verifier (`Model #9` / `YOUR ROOM` PC `[2]` & `PROF. HICKORY'S LAB` PC)**: Resamples incoming audio to `16 kHz`, normalizes it, and splits it into `<=30s` chunks. The text of all PDF pages and the audio are sent in a **single request** with no separate transcription model. `google/gemma-4-E4B-it` lists each claim and labels it `CORRECT`, `INCORRECT`, or `NON VÉRIFIABLE` with page citations and corrections, running in `bfloat16` across two T4 GPUs (selected over `Phi-4-multimodal` and `Qwen2.5-Omni` on `18` recordings).
* **EduCast AI Podcast Studio (`Model #10` / `SAUDADE TOWN` `EDUCAST RADIO`)**: Converts course PDFs and notes into prerequisite-DAG-ordered Socratic dual-host podcasts (`DJ ELLA` & `CO-HOST LEO`) inside Saudade Town's farm-style `EDUCAST RADIO` cottage (`16×12` broadcast interior) with EN/FR/AR neural TTS and Ask-the-Podcast RAG Q&A.
* **Notes to Knowledge Study Studio (`Model #12` / `LIMERICO TOWN` `STUDY LIBRARY` & `YOUR ROOM` Study Desk)**: Turns a course PDF and handwritten notes into cited chat, a structured course, and a revision sheet—reading each page as an image with NVIDIA Nemotron Super VL, detecting diagrams locally (`Tesseract` + `SigLIP 2`), retrieving via Nemotron Embed + FR/EN BM25 (`RRF`) in Qdrant + Nemotron Rerank, answering via Nemotron Lightning with code-verified `[filename, p. X]` citations, and scoring via an independent judge (**faithfulness `1.0`**, **`0/42`** false sheet points), plus a lighter local Kaggle port.

---

## Live Demo & Screenshots

> **Play Live in Your Browser:** [**`https://zaabola.github.io/E-Learning/`**](https://zaabola.github.io/E-Learning/) *(Zero-install HTML5 RPG via GitHub Pages with offline curriculum fallbacks; boot [**Option B**](#option-b-kaggle-2-tesla-t4-all-12-models--resilient-https-tunnel) on Kaggle `2× Tesla T4` for the full 12-model VLM/LLM/Oral/RAG backend.)*
>
> **Watch the Gameplay Trailer (`02:23`):** [**Stream in Browser**](https://zaabola.github.io/E-Learning/docs/demo/pokelearn_gameplay_walkthrough.mp4) · [**View MP4 in Repo**](docs/demo/pokelearn_gameplay_walkthrough.mp4) *(Full narrated walkthrough covering Character Studio, Live Course Upload, Adaptive Story, Notes to Knowledge, Live Presentation Coach, Oral Verifier, Diagram Lab, EduCast Radio, and Adaptive Battles.)*

| Title Screen & Live Course Uploader | 333-Layer Character Studio |
| :---: | :---: |
| ![Title Screen & Course Uploader](docs/screenshots/title_screen.png) | ![Character Studio Customizer](docs/screenshots/character_studio.png) |
| **Upload `.pdf`, `.pptx`, `.docx`, or slides right at launch** | **Customize trainer sprite, skin tone, hair & outfits** |
| **Adaptive AI Battle & Live DKT Mastery HUD** | **EduCast AI Podcast Studio (`EDUCAST RADIO`)** |
| ![Adaptive AI Battle](docs/screenshots/adaptive_battle.png) | ![EduCast Radio Interior](assets/maps/void_interiors/radio_studio.png) |
| **Flow-calibrated encounters tracking concept mastery (`0/5 ★`)** | **Farm-town `16×12` broadcast booth in Saudade Town** |

<details>
<summary><b>View Empirical Dataset & Model EDA Dashboards (DKT, RL Affect & Semantic Grader)</b></summary>

| Knowledge Tracing (`432,928` Clean ASSISTments Sequences) | RL Affect Calibration (`6,117,947` Classroom Interactions) |
| :---: | :---: |
| ![DKT EDA Visualizations](Models/DKT/eda_results/eda_visualizations.png) | ![RL Affective Visualizations](Models/RL/eda_results/eda_affective_visualizations.png) |

| Semantic Short-Answer Grader (`99,631` Pairs incl. PAWS Traps) |
| :---: |
| ![Answer Grader EDA Visualizations](Models/AnswerEvaluator/eda_results/eda_grader_visualizations.png) |

</details>

---

## 1. End-to-End 12-Model System Architecture

```mermaid
flowchart TD
    %% UPSTREAM INPUTS
    subgraph UPSTREAM ["Upstream Inputs: Built-In & Student-Uploaded Materials"]
        Docs["Course Docs (.pdf / .pptx / .docx / .json)"]
        NotesImg["Typed & Handwritten Student Notes (.pdf / .docx / .png / .jpg)"]
        Speech["Prepared Scripts + Spoken Audio / Webcam"]
    end

    %% STAGE 1: MULTIMODAL COURSE INGESTION & VISION
    subgraph STAGE1 ["Stage 1: Multimodal Ingestion & Visual Grounding"]
        VLM["Model #5: Qwen3-VL-8B-Instruct\n• Chapter-balanced visual diagram extraction\n• Non-spoiler Lab Monitor puzzles & OCR fallback"]
        DINO["Model #4: LLMDet-Large / Grounding-DINO-Tiny\n• Zero-shot open-vocabulary schematic localization\n• Grades player click & dragged-box IoU"]
    end

    %% STAGE 2: COGNITIVE BRAIN & RL GAME MASTER
    subgraph STAGE2 ["Stage 2: Privacy-First Cognitive Brain (Telemetry Only)"]
        Telemetry["Behavioral Telemetry\n• Latency, rapid-guess / flow / struggle bands\n• Retry streaks, hints & format"]
        DKT["Model #1: Final-DKT-GRU\n• Tracks P(Mastery) & Ebbinghaus decay"]
        RL["Model #2: Dueling Double-DQN\n• Flow-Theory DDA (<1 ms), Action [0..4]"]
    end

    %% STAGE 3: SHARED STAGE-4 LLM ORCHESTRATOR
    subgraph STAGE3 ["Stage 3: Stage-4 LLM Orchestrator (Multi-GPU / Async Prefetch)"]
        Reasoner["Model #6: DeepSeek-R1-Distill-Qwen-7B\n• Grounded EN/FR MCQs, rubrics & hints\n• Independent N2K Judge"]
        Stylist["Model #7: Meta-Llama-3.1-8B-Instruct + QLoRA\n• QLoRA On: <=136-char GBA banter\n• Base Mode (0 extra VRAM): NPCs, Stories, Coach/PSA/EduCast/N2K Writer"]
    end

    %% STAGE 4: MULTIMODAL STUDY STUDIOS & ORAL COACHES
    subgraph STAGE_STUDIOS ["Stage 4: Opt-In Oral, Podcast & Notes Studios (0-Docker Integrations)"]
        Oral["Model #8: Live Oral Coach (Models/OralCoach/)\n• MediaPipe + HSEmotion + Silero VAD + Parselmouth\n• audEERING + faster-whisper (FP16) -> 7 Gauges & XP"]
        PSA["Model #11: Presentation Coach (Models/PresentationCoach/)\n• faster-whisper + MiniLM + DeBERTa NLI + Pitch Mode\n• Fluency/Grammar/MTLD evidence & grounded report"]
        Verifier["Model #9: Gemma 4 E4B Verifier (Models/OralVerifier/)\n• Single-request audio (<=30s, 16 kHz) + full PDF text (no ASR)\n• bfloat16 on 2x T4 · Selected vs Phi-4-multimodal & Qwen2.5-Omni (18 recs)"]
        EduCast["Model #10: EduCast AI Podcast (Models/EduCast/)\n• PyMuPDF + DAG Prereq Graph + Critic + edge-tts (EN/FR/AR)\n• 16-bit Broadcast & Ask-the-Podcast RAG"]
        N2K["Model #12: Notes to Knowledge (Models/NotesToKnowledge/)\n• Super VL + Tesseract/SigLIP 2 + Qdrant (Embed/BM25/RRF) + Rerank + Lightning\n• Independent Judge (1.0 faithfulness) + Lighter Local Kaggle SQLite Port"]
    end

    %% STAGE 5: EVALUATION & RPG ENGINE
    subgraph STAGE5 ["Stage 5: Semantic Grading & Browser RPG Engine"]
        Grader["Model #3: DeBERTa-v3-Small\n• Open-text tactical attack & Boss grading (PAWS-hardened)"]
        Game["HTML5 Canvas RPG Engine v20 (server.py / kaggle_run_game.py)\n• Jargon-free HUD, proximity prompts & zero-noise offline fallback\n• 25 Maps, 32 OGG Tracks: YOUR ROOM, SAUDADE TOWN, LAB, ORAL ARENA, RADIO, LIBRARY"]
        Player((Student Player))
    end

    Docs -->|"POST /api/course/ingest"| VLM
    Docs --> Reasoner
    Docs --> Verifier
    Docs --> EduCast
    Docs --> N2K
    NotesImg --> N2K
    Speech --> Oral
    Speech --> PSA
    Speech --> Verifier

    VLM -->|"Grounded schemas"| DINO
    VLM -->|"Syllabi & handwritten OCR"| N2K
    Player -->|"Clicks/drags target on Lab Monitor"| DINO
    DINO -->|"IoU verdict"| DKT

    Stylist -->|"Shared Stage-4 GPU Writer (0 extra VRAM)"| Oral
    Stylist -->|"Stage4ReportLLMAdapter"| PSA
    Stylist -->|"Socratic Episode Writer"| EduCast
    Stylist -->|"N2K Writer (Local Mode)"| N2K
    Reasoner -->|"Independent Judge != Writer"| N2K

    Oral <-->|"Streaming Cam/Mic & Finish -> Script Report"| PSA
    Player -->|"Bedroom PC/Desk, Oral Arena, Radio, Library (Z)"| Game
    Oral <-->|"/api/oral_coach/*"| Game
    PSA <-->|"/api/psa/*"| Game
    Verifier <-->|"/api/oral_verifier/*"| Game
    EduCast <-->|"/api/podcast/*"| Game
    N2K <-->|"/api/notes/*"| Game
    Game --> Telemetry
    Telemetry --> DKT
    Telemetry --> RL
    DKT -->|"Mastery & decay"| RL
    RL -->|"Action [0..4] & target concept"| Reasoner
    Reasoner -->|"Verified facts & JSON"| Stylist
    Stylist -->|"Persona banter, stories & NPC replies"| Game
    Game -->|"Open-text defense"| Grader
    Grader -->|"Score -> Crit / Partial / Fizzle"| Game
    Grader --> DKT
```

---

## 2. Model Overview & Empirical Benchmark Results

Every core component in the pipeline is benchmarked individually and end-to-end rather than relying on unverified prompts:

### Model #1: Cognitive Knowledge Tracer (`Final-DKT-GRU`)
* **Role**: Tracks latent mastery per syllabus concept and models Ebbinghaus-style memory decay to schedule spaced-repetition encounters.
* **Architecture**: 2-layer Context-Aware LayerNorm GRU (`embed_dim = 96`, `hidden_dim = 192`, `num_layers = 2`, `dropout = 0.30`, `582,913` parameters) with a 13-dimensional behavioral telemetry encoder (log latency, rapid-guess `<5s`, flow `5–15s`, deliberate `15–60s`, struggle `>60s`, retry counts, scaffold usage, format) and a 9-dimensional leak-free upcoming spaced-repetition readout.
* **Trained On**: ASSISTments 2009–2010 Benchmark (`432,928` clean interaction sequences across `138` mapped skills; best ROC-AUC checkpoint at epoch `13`, early stop at epoch `23`).
* **Benchmark Results** (`Models/DKT/results/models_summary.csv`):
  * **Test ROC-AUC**: **`0.7996`** (outperforming `DKT-LSTM` at `0.7732` and standard `DKT-GRU` at `0.7754`).
  * **Test Accuracy**: **`74.43%`**.
  * **Anti-Guessing Calibration**: Distinguishes rapid lucky guesses (`61.0%` mastery update) from deliberate reasoned answers (`85.3%`).
  * **Inference Speed**: **`2.37 ms`** on CPU.

### Model #2: Pedagogical Game Master (`Dueling Double-DQN`)
* **Role**: Dynamic Difficulty Adjustment (DDA) grounded in Csikszentmihalyi's Flow Theory.
* **Architecture**: Dueling Deep Q-Network (`35,590` parameters) separating State Value $V(s)$ and Advantage $A(s,a)$ over a 12-dimensional student cognitive/affective state vector.
* **Action Space (`[0..4]`)**:
  * `[0]` Audio Hint + Scaffolded Quiz (rescues frustrated or stalled learners).
  * `[1]` Easy Recall Wild Encounter (builds baseline confidence).
  * `[2]` Medium Flow Trainer Battle (sustains optimal challenge).
  * `[3]` Prerequisite Review Battle (remediates foundation gaps).
  * `[4]` Hard Open-Text Boss Synthesis Challenge (awards Concept Mastery Stars).
* **Calibrated On**: **`6,123,270` rows (`2.80 GB`)** of empirical student affective interaction logs (`Models/RL/results/rl_models_summary.csv`).
* **Benchmark Results**:
  * **Mean Evaluation Reward**: **`+19.23`** (`19.2348`, outperforming Random at `13.41`, Static Medium at `18.80`, Final-Double-DQN at `18.42`, and PPO-ActorCritic at `18.91`).
  * **Affective Metrics**: Highest learner concentration (**`85.54%`**), lowest frustration (**`29.28%`**), and lowest boredom (**`11.90%`**).
  * **Decision Speed**: **`0.258 ms`** on CPU.

### Model #3: Semantic Answer Evaluator (`DeBERTa-v3-Small`)
* **Role**: Grades open-ended student explanations submitted during tactical attacks (`[T] Own Words`) and Boss Synthesis encounters (`Action [4]`).
* **Architecture**: Cross-Encoder (`microsoft/deberta-v3-small`, `142,490,884` / `142.5M` parameters) outputting 3-way probabilities (`correct`, `partial`, `incorrect`) and continuous semantic equivalence scores.
* **Trained On**: **`99,631` pairs** across `SciEntsBank`, `Beetle`, `MultiNLI`, `STS-B`, and adversarial `Google PAWS`.
* **Benchmark Results** (`Models/AnswerEvaluator/results/grader_models_summary.csv`):
  * **3-Way Accuracy**: **`79.84%`** (vs. keyword overlap baseline at `39.95%` and `MiniLM-L12-H384` at `77.17%`).
  * **Binary ROC-AUC**: **`0.9241`**.
  * **Adversarial PAWS Trap Accuracy**: **`93.61%`** (resists negation flips and inverted cause-effect phrasing).
  * **Latency**: **`10.2 ms`** on GPU / **`<25 ms`** on CPU.

### Model #4: In-Game Diagram Vision Evaluator (`LLMDet-Large` / `Grounding-DINO-Tiny`)
* **Role**: Grades interactive visual inspections on the Laboratory Calibration Terminal (`Lab Monitor`) from student mouse clicks or dragged bounding boxes.
* **Architecture**:
  * **Kaggle / `>=10 GB` VRAM**: Auto-loads `iSEE-Laboratory/llmdet_large` (`343,055,703` params, CVPR 2025 Swin-Large) with automatic fallback to `IDEA-Research/grounding-dino-base` → `IDEA-Research/grounding-dino-tiny`.
  * **Local 4 GB GPU / CPU**: Loads `IDEA-Research/grounding-dino-tiny` (`172,250,626` params) offline from `Models/GroundingDINO/checkpoints/`.
  * Includes dot-free label sanitization (`sanitize_dino_labels()` for `MMGroundingDinoProcessor`) and multi-occurrence `valid_boxes` IoU scoring (`iou >= 0.35`, or center-inside box with `iou >= 0.18`).
* **Benchmark Results** (`Models/GroundingDINO/results/grounding_dino_summary.csv`):
  * **Audit Scenarios**: **`30/30` expected verdicts (`100.0%`)** across `10` technical diagram puzzles × `3` test cases (center click, dragged bounding box, distractor click).
  * **Mean Dragged-Box IoU**: **`0.894`** (range `0.8322–0.9220`).
  * **Mean CUDA Latency**: **`523 ms`** (range `517.83–526.95 ms`).

### Model #5: Multimodal Course & Diagram VLM (`Qwen/Qwen3-VL-8B-Instruct`)
* **Role**: Powers live `.pdf` / `.pptx` / `.docx` ingestion (`custom_course_ingestor.py`), high-resolution schematic grounding, non-spoiler Lab Monitor challenge generation (`_question_leaks_label()` anti-leak filter), VLM-verified bounding-box refinement (`verify_box_contains_label_live()`), and handwritten/scanned note OCR for Model `#12`.
* **Architecture & Precision**:
  * Loaded on Kaggle in **4-bit NF4** for the language backbone with **FP16 vision & merger layers** (`llm_int8_skip_modules=["visual", "model.visual", "merger", "deepstack_merger_list", "multi_modal_projector", "lm_head"]`), pinned to **`cuda:1`** (`5,294,239,984` packed parameters).
  * Fallback chain: `Qwen/Qwen3-VL-8B-Instruct` → `Qwen/Qwen2.5-VL-7B-Instruct` → `Qwen/Qwen2-VL-7B-Instruct`.
  * Local PCs automatically run `mode="hybrid"`, serving pre-extracted diagram caches (`Models/VLM/data/vlm_extracted_diagrams.json`).
* **Benchmark Results** (`Models/VLM/results/vlm_benchmark_summary.csv`, `10` diagram components `c0_p1`..`c4_p2`):
  * **Mean Standalone VLM IoU**: **`0.979`** (range `0.9671–0.9848`).
  * **Mean Fused VLM + DINO IoU**: **`0.993`** (range `0.9834–0.9963`).
  * **Mean DeBERTa VQA Verification Gap**: Correct VQA score **`0.988`** vs. Distractor Trap **`0.008`** (**`0.980`** mean separation gap, range `0.9708–0.9845`).

### Model #6: Pedagogical Reasoner LLM (`DeepSeek-R1-Distill-Qwen-7B`)
* **Role**: Generates course-grounded multiple-choice questions (`4` unique choices + shuffled `correct_idx`), Socratic hints, Open-Text Boss Synthesis rubrics, retrieval-grounded answers (`answer_course_question()`), and serves as the **strictly independent LLM Judge** (`judge_model != writer_model`) in Notes to Knowledge (`Model #12`).
* **Architecture**: `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` in **4-bit NF4** pinned to **`cuda:0`** (`4,352,972,288` packed parameters), with fallback to `Qwen/Qwen2.5-7B-Instruct` → `Qwen/Qwen2.5-3B-Instruct` → curriculum bank. Uses closed-`<think>` prefill (`max_new_tokens=340`), `strip_think_trace()`, strict JSON extraction, and bilingual EN/FR matching.
* **Diagnostic Audit** (`evaluate_stage4_llms.py`, `10` cases across RL Tiers `0..4` EN/FR): **`70.0%`** strict JSON validity and `25.32s` mean latency on initial un-prefilled Kaggle audit (subsequently optimized via closed-`<think>` prefill to skip runaway chain-of-thought traces).

### Model #7: Retro-GBA Persona Stylizer (`Meta-Llama-3.1-8B-Instruct` + QLoRA)
* **Role**: Generates in-character RPG banter, Prof. Ada briefings, custom course opening storylines (`generate_course_story()`), and bilingual open-ended chat across town/gym/studio/library NPCs; also reused **with zero extra VRAM** via `_base_model_ctx()` as the shared writer backend for Oral Coach (`Stage4TipWriter`), Presentation Coach (`Stage4ReportLLMAdapter`), EduCast Socratic Podcast dialogue, and local-mode Notes to Knowledge (`Model #12`).
* **Custom Fine-Tuning (`train_persona_qlora.py`)**:
  * **Dataset (`build_persona_dataset.py`)**: `419` bilingual EN/FR examples (`311 train / 48 val / 60 test`), formatted with assistant-only loss masking so gradients update exclusively on persona responses.
  * **LoRA Config**: `r = 16`, `alpha = 32`, NF4 4-bit base (`4,582,543,360` packed params), **`41,943,040` trainable parameters (`0.915%`)**, `3` epochs (`1606.7s` total on Kaggle T4).
  * **Hybrid Adapter Runtime Switching (`_base_model_ctx()`)**: Keeps the trained QLoRA adapter active for strict JSON GBA battle banter (`<=136` chars) and Prof. Ada briefings, while dynamically disabling the adapter (`model.disable_adapter()`) for conversational NPC Q&A (`_detect_user_language()`), PDF storyline generation, and Studio writers.

#### Observed QLoRA Training Progression (Validation Set `n = 48`)

| Stage | Train Loss | Val Loss | Val Perplexity (PPL) | Epoch Time |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline (Pre-training)** | — | `2.3933` | `10.95` | — |
| **Epoch 1** | `0.8423` | `0.1444` | `1.16` | `536.3s` |
| **Epoch 2** | `0.0589` | `0.0414` | `1.04` | `533.3s` |
| **Epoch 3 (Final)** | **`0.0281`** | **`0.0322`** | **`1.03` (-90.6%)** | `534.0s` |

#### Observed Held-Out Test Comparison (`test = 60` PPL / `n = 24` Generative Audit)

| Metric | Base `Meta-Llama-3.1-8B` | Fine-Tuned QLoRA (`r=16, alpha=32`) | Improvement |
| :--- | :---: | :---: | :---: |
| **Held-Out Test Loss** | `2.3804` | **`0.0400`** | **-98.3%** |
| **Held-Out Test PPL** | `10.81` (`10.809`) | **`1.04`** (`1.041`) | **-90.4%** |
| **Strict JSON Validity** | `91.67%` | **`100.0%`** | **+8.33 pts** |
| **GBA Box Compliance (`<=136 chars`)** | `0.0%` | **`100.0%`** | **+100.0 pts** |
| **Mean Generation Latency** | `5.43s` | `14.48s` | Budgeted via async prefetch |

---

### Model #8: Live Multimodal Oral Presentation Coach (`Models/OralCoach/`)
* **Role**: Real-time delivery coach inside the bedroom PC (`[1] PRESENTATION TRAINING -> [A] LIVE DELIVERY (CAM + MIC)`), analyzing speaking clarity, eye contact, vocal prosody, pacing, filler words, and affective confidence while prompting the player on their weakest curriculum concept—and seamlessly handing the finished recording + metrics straight into `[B] SCRIPT & SPEECH REPORT`.
* **Multimodal Sensor Stack**:
  * **Face & Eye Contact**: `MediaPipe FaceLandmarker` (`face_landmarker.task` — gaze blendshapes, yaw/pitch head pose, smiles, blinks) + `HSEmotion` (`enet_b0_8_va_mtl` 8 emotions + valence/arousal).
  * **Voice & Speech**: `Silero VAD` (`512`-sample `16 kHz` streaming blocks via `BrowserAudioSource`), `Praat Parselmouth` (semitone pitch & intonation variance), `audEERING wav2vec2-large-robust-12-ft-emotion-msp-dim` (vocal arousal/dominance/valence in **FP16** on GPU), and `faster-whisper` (`small`/`base` in **FP16** with automatic **CPU `int8`** fallback).
* **Coaching & Recommendation Loop (`coach/`)**:
  * Calibrates for the first `30s` of speech (`Baseline`), computes `7` normalized channels (`stress`, `confidence`, `energy`, `positivity`, `eye_contact`, `expressiveness`, `pace` WPM) plus `fillers_per_min`, retrieves cited advice cards (`knowledge/cards/`) with BM25, rewrites concise tips via **`Stage4TipWriter`**, awards **Oral XP & Levels**, and logs sessions to `Models/OralCoach/logs/session-*.jsonl`.

### Model #9: Oral Explanation Verifier (`google/gemma-4-E4B-it`, `Models/OralVerifier/`)
* **Role**: Accessible inside the bedroom PC (`[2] ORAL VERIFIER`) and `PROF. HICKORY'S LAB`, Model `#9` checks whether a student's spoken explanation accurately reflects their course PDF.
* **Pipeline (`gemma4_verifier_service.py`)**:
  * Incoming audio is resampled to **`16 kHz`**, normalized, and split into chunks of **at most `30 s`**.
  * The text of **all PDF pages and the audio are sent in a single request**, with **no separate transcription model**.
  * Gemma 4 first lists the student's claims, then labels each one **`CORRECT`**, **`INCORRECT`**, or **`NON VÉRIFIABLE`**, with page citations and corrections.
* **Selection Benchmark**: Runs in **`bfloat16` across two T4 GPUs**. Selected after a comparison with **`Phi-4-multimodal`** and **`Qwen2.5-Omni`** on **`18` recordings**, where it was the most accurate at detecting students' errors.
* **Execution Topologies**:
  * **Dedicated Notebook 2 Worker (Recommended)**: `kaggle_run_gemma4_worker.py` runs `google/gemma-4-E4B-it` (`bfloat16` across `2× T4` or `4-bit NF4` fallback), exposed via `kaggle_tunnel.py` and linked live via `--verifier-url` or pasted inside the in-game worker bar.
  * **Single-Notebook / Offline Fallback**: Runs locally on Notebook 1 (`4-bit NF4`) or deterministic fallback on CPU-only PCs.

### Model #10: EduCast AI Podcast Studio (`Models/EduCast/`)
* **Role**: Generates structured, grounded, two-host educational podcast episodes from any course PDF or active RPG syllabus, hosted inside **`SAUDADE TOWN`'s farm-style `EDUCAST RADIO`** cottage (`door (53, 15)` -> `16×12` broadcast studio with `DJ ELLA` & `CO-HOST LEO`, plus a Research Audio Shelf shortcut in `PROF. HICKORY'S LAB`).
* **6-Stage Pipeline (`educast_service.py`)**:
  1. **Page-Provenance Extraction**: `PyMuPDF` page-by-page ingestion (`course_material/` or uploaded `.pdf`).
  2. **Concept Clustering**: Lexical/semantic clustering with exact page citation alignment.
  3. **Topological Knowledge Graph DAG**: Builds prerequisite dependencies across concepts with automatic cycle breaking so episodes teach foundations before advanced topics.
  4. **Socratic Two-Host Writer + Critic Guardrail**: Synthesizes conversational ELLA/LEO dialogue using existing Stage-4 `Llama-3.1-8B` (**0 extra VRAM**) or grounded fallback, then verifies atomic claims, symbolic/numeric fidelity, and DAG ordering.
  5. **Expressive Neural TTS (`edge-tts` + `mutagen`)**: Renders EN, FR, and AR multi-voice audio (`GuyNeural`/`JennyNeural`, `HenriNeural`/`EloiseNeural`, `HamedNeural`/`ZariyahNeural`) with emotion prosody tags and exact MP3 timestamps (Web Speech fallback if offline).
  6. **16-Bit Broadcast Player & Ask-the-Podcast RAG**: Interactive stage animation synced with teleprompter subtitles + text/mic RAG Q&A grounded in course pages.

### Model #11: Presentation Coach — Prepared Speech Comparison & English Proficiency (`Models/PresentationCoach/psa/`, Module SO-PSA-01)
* **Role**: Unified inside `YOUR ROOM` PC (`[1] PRESENTATION TRAINING -> [B] SCRIPT & SPEECH REPORT`) alongside Model `#8`, comparing what you **actually said** (from a live take, browser recording, or uploaded `.wav/.mp3/.m4a/...`) against the **script you prepared** (`.txt/.docx/.pdf/.md` or pasted text).
* **9-Stage Privacy-First Pipeline (`presentation_coach_service.py` + `psa/`)**:
  * **Structured Script Parser**: Recognizes numbered sections, headings, bullet lists, and table rows without counting bare headings as ideas.
  * **ASR & VAD**: `faster-whisper` (`small.en`, `int8`, `keep_disfluencies=True` to preserve fillers/false starts) + `Silero VAD` (energy-VAD fallback in `audio.py`), enforcing honest quality gates (`>=10s` audio, `>=30` words, median word prob `>=0.45`).
  * **Meaning Matching & Pitch Mode**: `sentence-transformers/all-MiniLM-L6-v2` + `cross-encoder/nli-deberta-v3-small` categorize each idea (`communicated`, `partly communicated`, `contradicted`, `not detected`, `uncertain`) with contrast-cue contradiction filtering and automatic **Section-level Pitch Mode** when summarizing a longer deck; optional toggleable `Voxtral-Mini-3B` audio-LM (`llama.cpp mtmd`) listens to raw audio directly.
  * **Speaking Evidence (`1–4` Rubric + Timestamps)**: Reports Fluency (speech rate/pauses/fillers), Grammar (LanguageTool `en-US` when Java 17+ is installed; skips gracefully otherwise), Vocabulary (`MTLD`), Coherence connectors, and Teacher-Review uncertain-word flags (never exposes fake `% confidence`).
  * **Grounded Final Report**: Reuses Stage-4 `Meta-Llama-3.1-8B-Instruct` via `Stage4ReportLLMAdapter` (**0 extra VRAM**) enforced by `validate_report()` with automatic `template_report()` fallback.
* **Module SO-PSA-01 Evaluation Benchmarks**:
  * **Idea Matching (synthetic test split)**: **`0.84`** macro-F1 (vs. word overlap `0.28`, embeddings-only `0.45–0.49`).
  * **Multimodal Pipeline (`44` synthetic test recordings)**: **`0.828`** macro-F1, **`0.891`** accuracy, `3/220` abstentions (`0.886` pre-contrast-cue).
  * **Pitch Mode & Real L2 ASR**: **`0.933`** covered-vs-not-covered (`0.867` status accuracy); **`25%` WER** on `speechocean762` and **`21%` WER** (`72%` filler retention) on `EdAcc`; Spearman $\rho = 0.53$ fluency correlation; **`9/9`** reports passing every grounding check on first attempt.

### Model #12: Notes to Knowledge Study Studio (`Models/NotesToKnowledge/`)
* **Role**: Turns a student's course PDF and handwritten notes into a **cited chat**, a **structured course**, and a **revision sheet** inside **`LIMERICO TOWN`'s `STUDY LIBRARY`** (`CLARA` & `SAM`, door `(21, 11)`) and the **`YOUR ROOM` Study Desk (`tile 'b'`)** shortcut.
* **Full Pipeline**:
  * **Page & Diagram Reading**: Each page is read as an image by **NVIDIA Nemotron Super VL**; diagrams are found locally (**Tesseract + SigLIP 2**) and described alongside the page text.
  * **Hybrid Retrieval & Verified Chat**: Retrieval combines **Nemotron Embed** and **FR/EN BM25** in **Qdrant** (**RRF**), re-ranked by **Nemotron Rerank**; **Nemotron Lightning** answers with code-verified `[filename, p. X]` citations, or explicitly refuses (`"not found"`).
  * **Single-Call Revision Sheet**: Sends the course, the image of the notes, and the diagrams to **Super VL** in one call to classify **noted / partly noted / missed points**, plus misread words (e.g., `"TimeCraft" → "Minecraft"`).
  * **Independent Judge Evaluation (`judge_model != writer_model`)**: Faithfulness **`1.0`**, correct page **`7/8`**, off-topic refused **`2/2`**, and **`0` false points out of `42`** on the revision sheet.
* **Lighter Local Kaggle Port (`notes_to_knowledge_service.py`)**:
  * Runs directly inside the game on Kaggle with zero extra VRAM using `Models/NotesToKnowledge/data/n2k.sqlite`, accent-folded FR/EN BM25 + `all-MiniLM-L6-v2` + `RRF`, `Qwen3-VL-8B` / `RapidOCR` OCR, Stage-4 `Llama-3.1-8B` writer, and Stage-4 `DeepSeek-R1-7B` independent judge. Optional **NVIDIA NIM Cloud** activates only when `NVIDIA_API_KEY` is provided at runtime (env var, gitignored `.env`, or the in-app **`API KEY`** RAM-only drawer).

---

### Kaggle `2× Tesla T4` Multi-GPU VRAM Placement & Compute Topology

When booted on Kaggle (`2 × 16 GB T4`), `server.py` / `kaggle_run_game.py` shards models and shares weights across studios cleanly:

| Execution Node / Device | Assigned Models & Services | Quantization / Precision | Notes |
| :--- | :--- | :--- | :--- |
| **NB1 `cuda:0` (`~15 GiB`)** | `DeepSeek-R1-Distill-Qwen-7B` (`#6` + `#12` Judge) + `LLMDet-Large` (`#4`) + `Meta-Llama-3.1-8B` Shard 0 (`#7`) | 4-bit NF4 (`LLM`), FP32/FP16 (`DINO`) | Shared (0 extra VRAM) with `#8` Tips, `#10` EduCast, `#11` PSA Report, `#12` N2K Writer/Judge |
| **NB1 `cuda:1` (`~15 GiB`)** | `Qwen3-VL-8B-Instruct` (`#5` + `#12` OCR) + `Meta-Llama-3.1-8B` Shard 1 + **Oral Coach (`audEERING`, `faster-whisper`)** | 4-bit NF4 VLM/LLM + FP16 Vision & Audio | `_pick_best_cuda_device()` picks highest free VRAM (`>=1.8 GiB`); automatic CPU fallback |
| **NB1 CPU / SQLite / ONNX** | `#1 DKT`, `#2 DQN`, `#3 DeBERTa-v3-Small`, `#8` (`MediaPipe`, `HSEmotion`, `Silero`, `Parselmouth`), `#10` (`edge-tts` Network + DAG), `#11` (`small.en` `int8` + `MiniLM` + `NLI` + `LanguageTool`), `#12` (`SQLite` + `BM25` + `MiniLM` + `RapidOCR`) | FP32 / `int8` / ONNX / CPU | Interactive Stage-4 requests signal `_interactive_pending`; Live Oral pauses background prefetch (`set_vlm_busy(True)`) |
| **NB2 Optional (`2× T4` / Colab)** | `kaggle_run_gemma4_worker.py` → **`Model #9` (`google/gemma-4-E4B-it`)** | `bfloat16` (`2× T4`) or `4-bit NF4` | Linked live to NB1 via `kaggle_tunnel.py` HTTPS URL (`--verifier-url` or live UI bar), keeping NB1 VRAM clear |
| **Optional NVIDIA NIM Cloud** | **`Model #12`** Cloud Accelerator (`nemotron-3.5-lightning-30b-a3b`, `nemotron-3.5-super-vl-120b-a12b`, `nemotron-3-nano-omni-30b-a3b-reasoning`) | Hosted NVIDIA API | Enabled only at runtime via `NVIDIA_API_KEY` (env var, gitignored `.env`, or UI RAM key) |

---

## 3. Codebase Structure

```text
DL-Interactive_L/
├── index.html                           # Browser entry point & plain-<script> dependency order
├── server.py                            # Local/Kaggle HTTP server & 45 REST endpoints (/api/*)
├── kaggle_run_game.py                   # Turnkey Kaggle Notebook 1 launcher + resilient HTTPS tunnel
├── kaggle_run_gemma4_worker.py          # Optional Kaggle/Colab Notebook 2 dedicated Gemma 4 E4B worker
├── kaggle_tunnel.py                     # Multi-provider HTTPS tunnel (Cloudflare + Pinggy + localhost.run + ngrok)
├── validate.js                          # Frontend game, map, warp & sprite integrity check (Node.js)
├── manifest.json / sw.js / vercel.json  # PWA manifest (`pokelearn-v20`), service worker & static deploy
├── AUTHORS.md / CONTRIBUTING.md / LICENSE  # Team DeepThinkers credits, guidelines & MIT license
├── extract_firered_battle_assets.py     # Battle VFX & UI extraction utility
├── download-assets.js / download-overworld.js  # Local sprite & RMXP tileset asset fetchers
│
├── css/
│   └── style.css                        # GBA/Void bezels, Battle/NPC, Oral Studio, PSA, EduCast & N2K modals
│
├── assets/                              # 100% Local-Only Visual & Audio Assets (zero runtime hotlinks)
│   ├── audio/{bgm,me,se}/               # 32 OGG Vorbis tracks (17 BGM, 7 fanfare MEs, 8 SFX)
│   ├── player-assets/                   # 333 layered avatar customizer PNGs (Nya, Ronan, Seren, Badges)
│   ├── maps/                            # 48 map, interior & overhead PNGs (`saudade_overhead.png`, `radio_studio.png`, ...)
│   ├── portraits/ & characters/         # Void floating dialog portraits & NPC walk sheets
│   └── ui/ & sprites/                   # Celestial battle boxes, quest/title UI & front/back monster sprites
│
├── js/                                  # Vanilla HTML5 RPG Engine
│   ├── main.js                          # Title screen, 2x logical loop, adaptive viewport, incoming-call intro
│   ├── overworld.js                     # Grid movement, 4-way trainer LOS, PC/Desk/Radio/Library triggers, 43 placed NPCs
│   ├── battle.js                        # Gen-3 combat, catch math, status VFX, adaptive quiz integration & battle BGM
│   ├── ui.js                            # Void dialog/portraits, NPC Intel Chat, Oral Studio, Lab Monitor, Region Map, Journal
│   ├── void_player_renderer.js          # 333-layer customizable protagonist sprite & battle-back compositor
│   ├── void_map_gestures.js             # Drapalla Region Atlas pinch/zoom/drag & fast-travel navigation
│   ├── presentation_coach.js            # [B] Script & Speech Report HUD (`Models/PresentationCoach` UI)
│   ├── podcast_studio.js                # 16-bit Broadcast Stage, Script, Ask-the-Podcast RAG & Episodes modal
│   ├── notes_studio.js                  # NotebookLM-style Notes to Knowledge modal (Chat/Course/Revision/Judge)
│   ├── ai_tutor.js                      # Client bridge to all /api/* endpoints + offline file:// fallbacks
│   ├── audio.js & save.js               # HTML5 OGG BGM/ME/SE engine + WebAudio synth fallback + localStorage saves
│   └── data/                            # 25 tile-string maps (`maps.js`), `void_region.js`, `void_player_assets.js`, species, moves, items, sprites
│
├── Models/                              # AI Backend & Orchestration
│   ├── engine/                          # knowledgequest_engine.py & curriculum_bank.py
│   ├── DKT/                             # Model #1: Final-DKT-GRU + ckpts + results
│   ├── RL/                              # Model #2: Dueling Double-DQN + student_env.py + results
│   ├── AnswerEvaluator/                 # Model #3: DeBERTa-v3-Small grader + PAWS audit
│   ├── GroundingDINO/                   # Model #4: LLMDet-Large / Grounding-DINO-Tiny + tests
│   ├── VLM/                             # Model #5: Qwen3-VL-8B + PDF/PPTX/DOCX ingestor
│   ├── LLM/                             # Models #6 & #7: DeepSeek-R1 + Llama-3.1-8B + QLoRA trainer/eval
│   ├── OralCoach/                       # Model #8: Live Oral Presentation Coach (sensors, BM25 cards, logs)
│   ├── OralVerifier/                    # Model #9: Gemma 4 E4B Oral Explanation Verifier service
│   ├── EduCast/                         # Model #10: EduCast AI 6-stage Socratic Podcast Studio + audio/episodes
│   ├── PresentationCoach/               # Model #11: Module SO-PSA-01 (`psa/`) + Stage4ReportLLMAdapter
│   ├── NotesToKnowledge/                # Model #12: SQLite Hybrid RAG + OCR + Course/Revision + Independent Judge
│   └── test_integrated_pipeline.py      # Full-course closed-loop audit across Models #1, #2, and #3
│
├── docs/                                # Published Demo, Screenshots & Validation Deliverables
│   ├── demo/pokelearn_gameplay_walkthrough.mp4  # Narrated 02:23 commercial gameplay trailer
│   ├── screenshots/                     # title_screen.png, character_studio.png, adaptive_battle.png
│   └── report/                          # Red-Teaming deliverables (pokelearn_red_teaming.md & .docx)
│
└── course_material/                     # Built-in Syllabi, Structured Notes & Podcast Audio
    ├── generate_podcast_audio.py
    └── vision_yolo_ocr/
```

---

## 4. Execution, QLoRA Training & Verification Guide

### Prerequisites
* Windows, macOS, or Linux (local mode) **OR** Kaggle Notebook (`GPU T4 x2`, `Internet: ON`, `Persistence: Files only`).
* Python `3.10+` with CUDA support (CPU fallback is automatic for Models `#1–#4`, `#11`, and SQLite/BM25 `#12`).
* Node.js (for `validate.js`, JS syntax checks, and optional asset scripts).

---

### Option A: Local Execution (`<=4 GB` VRAM or CPU)

Runs Models `#1–#4` locally with hybrid pre-extracted VLM diagrams, offline/template fallbacks, and optional Studio features:

```powershell
# 1. Clone main and create virtual environment
git clone -b main https://github.com/zaabola/E-Learning.git
cd E-Learning
python -m venv .venv
.\.venv\Scripts\activate

# 2. Install core AI backend dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install transformers datasets scikit-learn numpy pillow pyttsx3 pymupdf python-pptx python-docx

# 3. (Optional) Enable Studio Modules (#8 Oral Coach, #10 EduCast, #11 PSA, #12 Notes OCR)
pip install -r Models/OralCoach/requirements.txt
pip install -r Models/EduCast/requirements.txt
pip install -r Models/PresentationCoach/requirements_kaggle.txt
pip install -r Models/NotesToKnowledge/requirements_kaggle.txt
python Models/OralCoach/setup_models.py

# 4. (Optional) Enable NVIDIA NIM Cloud models for Notes to Knowledge (never commit keys to git!)
$env:NVIDIA_API_KEY="PASTE-YOUR-NVIDIA-API-KEY"   # or place in a gitignored .env / use the in-app API KEY button

# 5. Boot local server and open http://127.0.0.1:8000
.\.venv\Scripts\python.exe server.py --open
```

* **Standalone Oral Coach Desktop Mode (localhost)**: Run `python Models/OralCoach/run.py` directly or click `[DESKTOP]` inside the bedroom PC modal when connected on `127.0.0.1`.
* **Offline Mode**: Opening `index.html` directly via `file://` still runs the full RPG—including offline Studio/Quiz fallbacks—via `js/ai_tutor.js`.

---

### Option B: Kaggle `2× Tesla T4` (All 12 Models + Resilient HTTPS Tunnel)

Both Notebook 1 and Notebook 2 use `kaggle_tunnel.py` for resilient public URLs: it attempts `cloudflared`, automatically fast-skips Cloudflare HTTP 429 rate limits, falls back across non-interactive SSH tunnels (`localhost.run`, `pinggy.io`) and optional `ngrok` (`NGROK_AUTHTOKEN`), and auto-reconnects dropped sessions.

#### Notebook 1: Main RPG + Models `#1–#8` & `#10–#12`

```python
import glob, os, shutil

# Reclaim root disk from any prior partial Qwen2/Qwen2.5-VL/Gemma4 downloads
!rm -rf /root/.cache/huggingface/hub/models--Qwen--Qwen2* /root/.cache/huggingface/hub/models--google--gemma-4*

REPO = "/kaggle/working/E-Learning"
if not os.path.exists(os.path.join(REPO, ".git")):
    shutil.rmtree(REPO, ignore_errors=True)
    !git clone -b main https://github.com/zaabola/E-Learning.git /kaggle/working/E-Learning
%cd /kaggle/working/E-Learning
!pkill -f kaggle_run_game.py || true
!pkill -f cloudflared || true
!git fetch origin main
!git clean -fdx -e course_material/ -e Models/OralCoach/models/ -e Models/NotesToKnowledge/data/ -e Models/LLM/checkpoints/llama31_rpg_stylizer_qlora/
!git checkout -f -B main origin/main
!git log -1 --oneline

# 1. Install dependencies for RPG + VLM + OralCoach + EduCast + PresentationCoach + NotesToKnowledge
!pip install -q -U pymupdf python-pptx python-docx bitsandbytes peft qwen-vl-utils
!pip install -q -r Models/OralCoach/requirements_kaggle.txt
!pip install -q -r Models/EduCast/requirements.txt
!pip install -q -r Models/PresentationCoach/requirements_kaggle.txt
!pip install -q -r Models/NotesToKnowledge/requirements_kaggle.txt
!pip install -q -U "transformers>=5.24.0" "accelerate>=1.16.0"
!python Models/OralCoach/setup_models.py --whisper-model base

# 2. (Optional) Restore fine-tuned QLoRA adapter from /kaggle/input/...
DST = os.path.join(REPO, "Models", "LLM", "checkpoints", "llama31_rpg_stylizer_qlora")
os.makedirs(DST, exist_ok=True)
cfg_hits = glob.glob("/kaggle/input/**/adapter_config.json", recursive=True)
if cfg_hits:
    shutil.copytree(os.path.dirname(cfg_hits[0]), DST, dirs_exist_ok=True)

# 3. (Optional) Enable NVIDIA NIM Cloud mode for Notes to Knowledge (leave "" for 100% Local GPU mode)
os.environ["NVIDIA_API_KEY"] = ""  # or use Kaggle Secrets / paste live inside the in-game API KEY drawer

# 4. Boot full server + resilient HTTPS tunnel (optionally link Notebook 2 Gemma 4 worker)
NB2_URL = ""  # e.g. "https://xxxx.trycloudflare.com" or leave "" and paste live in the UI
!python kaggle_run_game.py --verifier-url "$NB2_URL"
```

#### Optional Notebook 2: Dedicated Gemma 4 E4B Worker (`Model #9`)

Run on a Google Colab T4 or second Kaggle GPU notebook (auto single-GPU `4-bit NF4` on T4, or native `bfloat16` on Ampere+ `--precision bf16`) to offload `google/gemma-4-E4B-it` from Notebook 1:

```python
!git clone -b main https://github.com/zaabola/E-Learning.git /kaggle/working/E-Learning
%cd /kaggle/working/E-Learning
!pip install -q -U pymupdf accelerate bitsandbytes "transformers>=5.24.0"
!python kaggle_run_gemma4_worker.py
```

Copy the printed HTTPS tunnel URL into `NB2_URL` above or paste it live inside `ORAL STUDIO PC -> [2] ORAL VERIFIER`.

Useful CLI flags for `kaggle_run_game.py` / `server.py`:
* `--verifier-url https://...`: Pre-attach a dedicated Notebook 2 Gemma 4 worker.
* `--no-live-vlm`: Skip loading `Qwen3-VL-8B-Instruct` (use hybrid extracted diagrams).
* `--no-live-llm`: Skip loading `DeepSeek-R1-7B` + `Llama-3.1-8B QLoRA`.
* `--model`, `--reasoner-model`, `--stylizer-model`: Override any Hugging Face model ID.

---

### Option C: Training & Persisting the Stage-4 QLoRA Adapter

To train `Meta-Llama-3.1-8B-Instruct` on the `419`-example retro-GBA dataset and persist weights across Kaggle sessions:

```bash
# 1. Train LoRA r=16, alpha=32 for 3 epochs (~27 min on Kaggle T4)
python Models/LLM/scripts/train_persona_qlora.py --epochs 3 --lora-r 16 --lora-alpha 32

# 2. Back up the trained LoRA adapter (41.9M params) so fresh sessions restore without retraining
tar -czf /kaggle/working/llama31_rpg_qlora_ckpt.tar.gz -C Models/LLM/checkpoints llama31_rpg_stylizer_qlora

# 3. Run held-out Base vs. QLoRA comparison + DeepSeek Reasoner JSON audit
python Models/LLM/scripts/evaluate_stage4_llms.py --max-stylizer-samples 24
```

`server.py` and `kaggle_run_game.py` automatically attach `Models/LLM/checkpoints/llama31_rpg_stylizer_qlora` on startup when present.

---

### Diagnostic & Verification Commands

```powershell
# 1. End-to-End Closed-Loop Pipeline Audit (Models #1, #2, #3)
.\.venv\Scripts\python.exe Models/test_integrated_pipeline.py --auto

# 2. Individual Core Model Benchmarks (#1 DKT, #2 RL, #3 DeBERTa, #4 DINO, #5 VLM)
.\.venv\Scripts\python.exe Models/DKT/scripts/test_final_gru.py
.\.venv\Scripts\python.exe Models/RL/scripts/test_rl_gamemaster.py
.\.venv\Scripts\python.exe Models/AnswerEvaluator/scripts/test_answer_grader.py --auto
.\.venv\Scripts\python.exe Models/GroundingDINO/scripts/test_grounding_dino.py
.\.venv\Scripts\python.exe Models/VLM/scripts/test_qwen_vl.py

# 3. Python Syntax Check across Backend, Tunnel & Studio Services
.\.venv\Scripts\python.exe -m py_compile server.py kaggle_run_game.py kaggle_run_gemma4_worker.py kaggle_tunnel.py `
  Models/OralCoach/oral_coach_service.py Models/OralVerifier/gemma4_verifier_service.py `
  Models/EduCast/educast_service.py Models/PresentationCoach/presentation_coach_service.py `
  Models/NotesToKnowledge/notes_to_knowledge_service.py

# 4. Frontend Map, Warp, Sprite & JavaScript Integrity Check
Get-ChildItem js -Recurse -Filter *.js | ForEach-Object { node --check $_.FullName }
node validate.js
```

---

## 5. Gameplay Mechanics & Progression

### Controls

| Key | Overworld Action | Battle / Modal Action |
| :--- | :--- | :--- |
| **Arrows / WASD** | Move character (grid movement) | Navigate menus / select moves |
| **Z / Space** | Talk to NPCs / open `YOUR ROOM` Mirror (`M`), Studio PC (`k`), Study Desk (`b`), `EDUCAST RADIO` Console, `STUDY LIBRARY` Terminal, `PROF. HICKORY'S LAB` Consoles (`H`, `k`, `b`) | Confirm move / advance typewriter text |
| **Hold X / B** *(outdoors)* | **Running Shoes** (sprint speed + ground dust puffs) | — |
| **X / Esc / Backspace** | Cancel / close modal | Return to move select / exit modal |
| **Enter** | Open Start Menu (`JOURNAL`, `DIAGRAM LAB`, `ORAL STUDIO`, `NEW COURSE`, `PARTY`, `BAG`, `REGION MAP`, `TRAINER CARD`, `SAVE`, `EXIT`) | Confirm selection |
| **T** | — | Switch MCQ moves to **Open-Text Explanation (`DeBERTa-v3`)** |
| **H** | — | Play **Spoken Podcast / Socratic Hint** |
| **M** | Toggle OGG Vorbis / WebAudio BGM & SFX | Toggle audio |
| **S / V** | — | In **Oral Studio**: toggle WebAudio SFX (`S`) / spoken TTS tips (`V`) |
| **F** | Toggle fullscreen | Toggle fullscreen |

* **Mobile Support**: On touch devices (coarse pointer, landscape), an adaptive virtual D-pad, `A`/`B` buttons, and `START` button appear automatically.

---

### Core Gameplay Features

#### 0. Drapalla Region RPG World, Incoming Call Intro & Avatar Customizer (`v20`)
* **Title Screen → Course-Adapted Incoming Call Intro**: Keeps the animated Mega Charizard X title screen (`NEW GAME` / `CONTINUE` + live course upload), then triggers an incoming-call intro adapted to your active/uploaded course inside `YOUR ROOM` (`UPSTAIRS HALL`, `MOM'S ROOM`, `YOUR HOUSE`).
* **333-Layer Wardrobe Mirror Customizer**: Interact with the Wardrobe Mirror (`tile 'M'`) in `YOUR ROOM` (`Z`/`Space`) to customize your trainer's appearance across `333` layered PNG parts (`Nya`, `Ronan`, `Seren`, accessories & badges) rendered seamlessly across overworld walk/run sprites and battle backs.
* **Atmosphere, Depth Layers & Audio**: Explore `25` playable maps anchored by `SAUDADE TOWN` (`79×65`) with overhead depth rendering (`saudade_overhead.png` for 3-tile street lamps & archways), golden-hour lighting/particles, `32` local OGG Vorbis tracks (`17` BGM, `7` fanfare MEs, `8` SFX), an interactive `21`-zone Drapalla **Region Map** (`ENTER -> REGION MAP`) with fast travel, and **Trainer Card**.
* **`v19–v20` Student-Centered UI/UX Polish**: Removed internal AI model names across all student-facing views (`f08a6f3`), added a live overworld corner HUD (`JOURNAL`, `MENU`, persistent `SFX ON/OFF`), clickable bottom proximity prompt pills, subtle golden prop glints, responsive breakpoints, and zero-noise static offline fallback (`5ec2c18`).

#### 1. `YOUR ROOM` Studio PC, `SAUDADE ORAL ARENA` & `PROF. HICKORY'S LAB` PC (`Models #8, #9 & #11`)
* **`YOUR ROOM` Camera & Studio PC (`tile 'k'` + `Z`)**, **`ENTER -> ORAL STUDIO`**, and **`SAUDADE ORAL ARENA` (`Coach KAIA`)** open the unified **Oral Studio**:
  * **`[1] PRESENTATION TRAINING`**: Pairs **`[A] LIVE DELIVERY (CAM + MIC)`** (`Model #8` — mirrored webcam, eye-contact brackets, 7 delivery gauges, BM25/Stage-4 tips, Oral XP) with **`[B] SCRIPT & SPEECH REPORT`** (`Model #11` / Module SO-PSA-01 — automatic handoff of your live take or uploaded script+audio to compare delivered meaning against your script, inspect fluency/grammar/MTLD/coherence evidence, and read a grounded coaching report).
  * **`[2] ORAL VERIFIER`**: Runs `Model #9` (`google/gemma-4-E4B-it`) directly on your `.pdf` slides and spoken audio—locally or connected to a dedicated Notebook 2 worker URL—scoring claims `A1..An` with page citations and inverted-definition fixes.
* **`PROF. HICKORY'S LAB` Wave-Monitor PC (`tile (1, 8)` / `(2, 8)` + `Z`)** boots `[2] ORAL VERIFIER` directly inside the research lab (while `tile 'b'` opens the Research Audio Shelf / EduCast player).

#### 2. `YOUR ROOM` Study Desk & `LIMERICO TOWN` `STUDY LIBRARY` (`Model #12` — Notes to Knowledge)
* **Instant Access at Spawn**: Walk to the Study Desk (`tile 'b'`) in `YOUR ROOM` and press **`Z`** to open `NotesStudio` immediately.
* **Limerico Town `STUDY LIBRARY` (`door (21, 11)`, `13×11` interior)**: Features custom 16-bit exterior/interior art, an entrance welcome cutscene with **Librarian `CLARA`** and **Scholar `SAM`**, interactive archive shelves (`tile 'b'`), and LLM chat.
* Upload course `.pdf`/`.docx`/`.txt`/`.md` files + typed/photographed handwritten notes (`.png/.jpg/.jpeg/.webp`), or click **`SYNC RPG`** to import your active RPG course, then explore **`[1] RAG CHAT`**, **`[2] COURSE`**, **`[3] REVISION SHEET`**, and **`[4] JUDGE & ENGINE`**.

#### 3. `SAUDADE TOWN` `EDUCAST RADIO` Studio (`Model #10` — EduCast AI Podcast)
* Enter the farm-style **EDUCAST RADIO** cottage in **Saudade Town** (`door (53, 15)` -> `16×12` warm cedar studio interior) to trigger **`HOST ELLA`** & **`CO-HOST LEO`'s** welcome broadcast scenario.
* Features a 16-bit animated broadcast canvas with live lip-sync, prerequisite DAG chapter progression, EN/FR/AR neural audio synthesis (`edge-tts`), episode archive, and **`ASK PODCAST`** text/mic RAG Q&A.

#### 4. AI-Powered Town, Trail, Gym & Studio NPCs (`43` Placed NPCs Across `25` Maps / `POST /api/npc/chat`)
Talk to any character across `SAUDADE TOWN`, `ROUTE 1 · FERNWAY`, `LIMERICO TOWN`, houses, gyms, and studios (`Z`/`Space`) for course-adapted storyline greetings, **Course Intel Chat** (`Llama-3.1-8B` / `DeepSeek-R1`), or direct Studio launches:

| Location | NPC Speaker (`ID`) | Distinct Character Persona / Role |
| :--- | :--- | :--- |
| **`YOUR HOUSE`** | `MOM` (`mom`) | Loving, overprotective RPG mom comparing tough concepts to soup, sweaters, and doing the dishes |
| **`SEREN`'s / `NYA`'s House** | `RONAN'S MOM` (`rival_mom`), `DR. VANCE` (`seren_dad`), `LUMI` (`seren_kid`) | Warm neighborhood families sharing backstory on your rivals studying before dawn |
| **`PROF. HICKORY'S LAB`** | `PROF. HICKORY` (`prof_ada`), `ASSISTANT PECAN` (`pecan`), `LAB AIDE TOMAS` (`lab_aide`) | Lead researcher translating `Final-DKT-GRU` metrics into strategy, DINO/VLM Lab Aide, and Pecan's vision-console guidance |
| **`SAUDADE TOWN`** | `RIVAL RONAN` (`tr_rex`), `NYA`, `SEREN`, `HEIMSKUR` (`hv1`), `MAPLE` (`hv2`), `YUI` (`hv3`), `LILLIA`, `ZERYN`, `JINJOE` | Three course-benchmarking rivals + quirky farm-town residents dropping hints & dialogue |
| **`SAUDADE ORAL ARENA`** | `COACH KAIA` (`kaia_coach`) | Direct gateway to `[1] Live Presentation Coach`, `[2] Gemma 4 Oral Verifier`, and speaking Q&A |
| **`EDUCAST RADIO`** | `HOST ELLA` (`dj_ella`), `CO-HOST LEO` (`cohost_leo`) | Upbeat broadcast producer (`ELLA`) & curious live studio co-host (`LEO`) launching EduCast AI episodes & Ask-the-Podcast RAG |
| **`ROUTE 1 · FERNWAY`** | `RIVAL NYA`, `SCOUT CAL` (`tr_cal`), `MIRA` (`tr_mira`) | Expedition trail trainers testing foundational & mid-tier course mastery |
| **`LIMERICO TOWN`** | `RIVAL SEREN`, `BORIS` (`sv1`), `RYKER` (`sv2`), `DAISY`, `STEFAN`, `LINDA`, `SCHOLAR TIM` | Ranch town locals, study scholars, and pre-gym veterans |
| **`STUDY LIBRARY`** | `LIBRARIAN CLARA` (`librarian_clara`), `SCHOLAR SAM` (`scholar_sam`) | Precision-loving head archivist (`CLARA`) & caffeinated exam-prep researcher (`SAM`) guiding Notes to Knowledge |
| **`POKEMON CENTER` & `POKE MART`** | `NURSE JOYCE` (`nurse`), `CLERK OTTO` (`clerk`) | Cheerful healing-center nurse (`NURSE`) & fast-talking infomercial Mart hustler (`CLERK`) |
| **`LIMERICO RANCH GYM`** | `RANCHER SIESTA` (`tr_rocco`), `RANCHER FOREST` (`tr_forest`), `LEADER CLARA` (`tr_mason`) | Gruff ranch trainers and Gym Leader testing deep synthesis for Badge mastery |

#### 5. Live PDF / PPTX / Word Ingestion & Grounded Lab Monitor
* Press **`ENTER` → `NEW COURSE`** (or **`JOURNAL` → Tab `[3] DIAGRAM LAB & NEW COURSE`**) to upload any `.pdf`, `.pptx`, `.docx`, or schematic image.
* **`Qwen3-VL-8B` + `LLMDet-Large`** extract balanced diagrams per chapter, discard tiny logos/blank crops, verify bounding boxes, generate conceptual non-spoiler lab questions (`"Identify the component responsible for..."`), and synthesize a custom course-themed opening RPG cutscene via `Llama-3.1-8B`.
* Inspecting any Laboratory Console (`tile 'H'`) opens the **Lab Monitor**, letting players click or drag bounding boxes across technical schematics graded live via IoU against VLM/DINO ground truth.

#### 6. Adaptive Turn-Based Battles & Background Prefetching
* **Line-of-Sight Trainers**: Trainers scan all four cardinal directions and challenge you with RL-calibrated questions and LLM-stylized battle lines.
* **Answer-Driven Combat Multipliers**: Correct MCQ moves deal `1.15×` Focused Strike damage, accurate Open-Text / Boss Neural Strikes deal `1.35×`, partial answers scale down (`>=0.35×` / `0.55×` fallback), and traps/errors fizzle while giving the opponent a counter-attack window.
* **Authentic GBA Combat Mechanics**: 17-type chart, STAB multipliers, accuracy/evasion stages, status effects, 3-shake ball capture math, and EXP sharing.
* **Background Prefetch Queue**: `KnowledgeQuestEngine` prefetches next encounters asynchronously while prioritizing active user clicks and Studio/NPC requests.

#### 7. The Field Journal (`ENTER -> JOURNAL`)
* **Tab `[1]` — AI Mastery & Affect**: Live `Final-DKT-GRU` per-concept mastery bars, Concept Synthesis Stars (`★`), and real-time Focus / Frustration / Boredom gauges.
* **Tab `[2]` — Study Notes & Audio**: Concept revision bullets and 15-second spoken lecture audio playback.
* **Tab `[3]` — Diagram Lab & New Course**: Model telemetry status, direct Lab Monitor launcher, and live document ingestion uploader.

---

## 6. Dynamic Course Integration (`course_material/` & REST API)

Beyond the live document uploader (`POST /api/course/ingest`), structured courses can be dropped into `course_material/<course_id>/course_curriculum.json` and registered automatically by `curriculum_bank.py`:

```json
{
  "course_id": "course_identifier",
  "title": "Course Name",
  "concepts": [
    {
      "concept_id": 0,
      "title": "Foundational Concept",
      "prereqs": [],
      "podcast_audio": "audio/hint_c0.wav",
      "podcast_hint": "Spoken key takeaway...",
      "summary_bullets": ["Bullet 1", "Bullet 2"],
      "easy_mc": [{ "question": "...", "choices": ["..."], "correct_idx": 0 }],
      "boss_open": [{ "question": "...", "reference": "..." }]
    }
  ]
}
```

Key REST API endpoints served by `server.py` (`GET` / `POST`):
* **Tutor & RPG**: `GET /api/status`, `/api/vision/puzzles`, `/api/course/story`, `/api/npc/dialogue`, `/api/course/ingest/status`
* **Encounters, Vision & Ingestion**: `POST /api/session/reset`, `/api/session/sync`, `/api/encounter/next`, `/api/encounter/submit`, `/api/vision/evaluate`, `/api/vision/vqa`, `/api/npc/chat`, `/api/course/ingest`
* **Oral Presentation Coach (`Model #8`)**: `GET /api/oral_coach/status` | `POST /api/oral_coach/start`, `/api/oral_coach/ingest`, `/api/oral_coach/mute`, `/api/oral_coach/stop`, `/api/oral_coach/launch_desktop`
* **Oral Explanation Verifier (`Model #9`)**: `GET /api/oral_verifier/status`, `/api/oral_verifier/job` | `POST /api/oral_verifier/set_worker`, `/api/oral_verifier/verify`
* **EduCast AI Podcast Studio (`Model #10`)**: `GET /api/podcast/status`, `/api/podcast/episodes`, `/api/podcast/job` | `POST /api/podcast/generate`, `/api/podcast/ask`
* **Presentation Speech Coach (`Model #11`)**: `GET /api/psa/status`, `/api/psa/job` | `POST /api/psa/analyze`, `/api/psa/rerun`, `/api/psa/delete`
* **Notes to Knowledge Study Studio (`Model #12`)**: `GET /api/notes/status`, `/api/notes/notebooks`, `/api/notes/job` | `POST /api/notes/notebooks`, `/api/notes/source/upload`, `/api/notes/source/toggle`, `/api/notes/sync_course`, `/api/notes/chat`, `/api/notes/generate`, `/api/notes/judge`, `/api/notes/set_api_key`

---

## 7. Team DeepThinkers (ESPRIT) & Validation Deliverables

Built by **Team DeepThinkers** at **ESPRIT School of Engineering** (see [`AUTHORS.md`](AUTHORS.md) and [`CONTRIBUTING.md`](CONTRIBUTING.md)):

| Team Member | Primary Module Ownership |
| :--- | :--- |
| **Ilyess Zaabouti** | RPG Engine (`v20`), Models `#1–#7` (DKT, RL, DeBERTa, DINO/LLMDet, Qwen3-VL, DeepSeek-R1, QLoRA Llama-3.1), Multi-GPU Integration |
| **Iyed Rabhi** | **Model `#8`** — Live Multimodal Oral Presentation Coach (`Models/OralCoach/`) |
| **Eya Jallouli** | **Model `#9`** — Oral Explanation Verifier (`google/gemma-4-E4B-it`, `Models/OralVerifier/`) |
| **Ella Hemdana** | **Model `#10`** — EduCast AI Podcast Studio (`Models/EduCast/`) |
| **Ahmed Hbaieb** | **Model `#11`** — Presentation Speech Analysis Coach (Module SO-PSA-01, `Models/PresentationCoach/`) |
| **Khaoula Riahi** | **Model `#12`** — Notes to Knowledge Study Studio (`Models/NotesToKnowledge/`) |

### Published Red-Teaming Deliverables
* **Markdown Audit:** [`docs/report/pokelearn_red_teaming.md`](docs/report/pokelearn_red_teaming.md) — 5 official templates, Boss Round scorecard (**`7/10`**), verified risk register (incl. `C7` blind spot & code-proven `AI Error`), finish-strong plan, and full verbatim transcript.
* **Word Document:** [`docs/report/PokeLearn_Red_Teaming_DeepThinkers.docx`](docs/report/PokeLearn_Red_Teaming_DeepThinkers.docx) — Formatted submission deliverable ready for peer review check-in (Template 5).

---

## Assets & Educational Disclaimer

This project is an original non-commercial educational research prototype inspired by classic handheld monster-catching RPGs. All platform code, dialogue engines, Studio/Coach integrations, training pipelines, and curriculum content are original work.

Optional visual and audio assets (stored locally in `assets/`, never hotlinked at runtime, with built-in procedural Canvas sprite and WebAudio synth fallbacks in `js/data/sprites.js` and `js/audio.js`) originate from:
* Front & back monster/item sprites: `42arch/pokemon-dataset-zh` and `PokeAPI/sprites` (fetched via `download-assets.js`).
* Overworld tilesets & RMXP character walk sheets: `torresflo/Pokemon-Obsidian` (fetched via `download-overworld.js`).
* Drapalla/Saudade region artwork, layered avatar parts (`assets/player-assets/`), portraits, and `.ogg` soundtrack cues: fan-made Pokémon Void Chapter 1 visual/audio assets alongside original custom interior art (`radio_studio.png`, `study_library.png`).

Pokémon is a trademark of Nintendo, Creatures Inc., and GAME FREAK inc. No copyright infringement is intended; all third-party sprite and audio assets remain the property of their respective owners and are used strictly for non-commercial academic demonstration.
