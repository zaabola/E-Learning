# EduCast AI — Multimodal Agentic Educational Podcast Platform

EduCast AI transforms heterogeneous learning materials (lecture videos, audio notes, PDFs, PowerPoint decks, Word documents, diagrams, and raw student notes) into grounded, multilingual (**English, French, Arabic**) two-host educational podcasts rendered on an authentic **240×160 Game Boy Advance 16-bit RPG pixel-art stage**.

## Architecture (6-Stage Multimodal Agentic Pipeline)

1. **Stage 1 — Modality-Specific Perception**: `Gemma 4 E2B` (USM Conformer native audio-multimodal model — direct waveform perception without a separate STT stage) with acoustic diarization, `OpenCV` scene-change keyframe sampling, `RapidOCR` (PaddleOCR ONNX) bounding boxes, `Qwen2.5-VL` diagram/equation understanding, and `PyMuPDF` / `python-pptx` / `python-docx` structural extraction — all retaining immutable provenance pointers (`source_id`, `modality`, `page_number`, `timestamp_start/end`, `bounding_box`).
2. **Stage 2 — Original Cross-Modal Semantic Alignment & Fusion Engine (Core R&D)**: `BAAI/bge-m3` multilingual dense embeddings, hybrid semantic-temporal-structural alignment kernel, agglomerative richness-weighted deduplication + novel-sentence synthesis, `mDeBERTa-v3-base-mnli-xnli` cross-source contradiction detection, and PageRank + Cross-Modal Repetition + Instructional Emphasis scoring.
3. **Stage 3 — Structured Educational Knowledge Graph (DAG)**: Concept definitions, LaTeX formulas, concrete examples, prerequisite DAG with deterministic `NetworkX` cycle-breaking and difficulty-aware topological sorting, indexed alongside ChromaDB.
4. **Stage 4 — Multi-Agent Script Generation & Hallucination Guardrail**: Planner Agent → Multilingual Socratic Dialogue Writer Agent → Verification/Critic Agent scoring atomic claims via NLI entailment, dense support, and symbolic/numeric fidelity with bounded self-correcting regeneration.
5. **Stage 5 — Multilingual Expressive Speech Synthesis**: `Edge-TTS` neural EN/FR/AR Teacher & Curious Student voice profiles with emotion-conditioned prosody and exact MP3 duration measurement.
6. **Stage 6 — Audio-Visual Synchronization Manifest**: Unified JSON timeline driving the native 240×160 HTML5 `<canvas>` GBA engine with Web Audio API `AnalyserNode` real-time RMS lip-sync, 12 FPS sprite animations, emote bubbles, ducked 8-bit chiptune SFX, exact Source Drawer, and **Text + Native Voice "Ask the Podcast"** Multimodal RAG sidebar (powered natively by Gemma 4 E2B audio waveforms).

## Quick Start

### 1. Configure Qwen LLM & Qwen2.5-VL API Key
Copy `.env.example` to `.env` (already created) and set `LLM_API_KEY` (and `LLM_BASE_URL` / `LLM_MODEL` / `VLM_MODEL`) to your preferred OpenAI-compatible provider (NVIDIA NIM, OpenRouter, DashScope, or local Ollama).

### 2. Run Backend (FastAPI)
```powershell
cd backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 3. Run Frontend (React + Vite)
```powershell
cd frontend
npm run dev
```
Open http://localhost:5173 in your browser.

### 4. Run Tests & Reproducible Ablations
```powershell
cd backend
.\.venv\Scripts\pytest.exe tests/test_pipeline_stages.py -v

# Reproducible CLI ablation harness
.\.venv\Scripts\python.exe ..\evaluation\run_ablations.py --course-id <COURSE_ID> --language en
```
