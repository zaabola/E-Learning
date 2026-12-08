# Authors & Team Credits — POKÉLEARN (DeepThinkers — ESPRIT)

POKÉLEARN is a collaborative 12-model multimodal adaptive E-Learning RPG built by the **DeepThinkers** team at **ESPRIT**.

## Contributors & Module Ownership

| Contributor | Role & Owned Modules | Reference Branch / Location |
| :--- | :--- | :--- |
| **Zaabola** (`zaabola`) | Vanilla HTML5/Canvas RPG Engine (v18 Drapalla region), Core Models `#1–#7` (`Final-DKT-GRU`, `Dueling Double-DQN`, `DeBERTa-v3-Small`, `LLMDet-Large`/`Grounding-DINO`, `Qwen3-VL-8B`, `DeepSeek-R1-7B` + `Llama-3.1-8B QLoRA` NPCs), Kaggle `2× T4` multi-GPU orchestration, `kaggle_tunnel.py`, and full 12-model platform integration | `main` (`js/`, `Models/DKT/`, `Models/RL/`, `Models/AnswerEvaluator/`, `Models/GroundingDINO/`, `Models/VLM/`, `Models/LLM/`) |
| **iyedrabhi** | **Model `#8`** — Live Multimodal Oral Presentation Coach (`MediaPipe`, `HSEmotion`, `Silero VAD`, `Praat Parselmouth`, `audEERING`, `faster-whisper`, BM25 card retrieval & coaching loop) | `oral_coach` (`Models/OralCoach/`) |
| **EyaJallouli** | **Model `#9`** — Gemma 4 E4B Oral Explanation Verifier (audio segmentation, whole-course PDF claim verification & Notebook pipeline) | `oral_explanation_verification` (`Models/OralVerifier/`) |
| **Ella Hemdana** | **Model `#10`** — EduCast AI Podcast Studio (6-stage page-provenance extraction, prerequisite DAG, Socratic dialogue & multilingual TTS) | `podcast` (`Models/EduCast/`) |
| **Ahmed** | **Model `#11`** — Presentation Speech Analysis Coach (Module SO-PSA-01: prepared script vs. spoken delivery matching, Pitch Mode & fluency/grammar/MTLD rubrics) | `presentation-coach` (`Models/PresentationCoach/`) |
| **khaoulariahi** | **Model `#12`** — Notes to Knowledge Study Studio (FR/EN hybrid BM25 + dense RAG, handwritten note OCR, structured revision sheets & independent LLM Judge) | `note_to_kowledge` (`Models/NotesToKnowledge/`) |

## Contact & Affiliation

- **Team:** DeepThinkers
- **Institution:** ESPRIT
- **Repository:** [zaabola/E-Learning](https://github.com/zaabola/E-Learning)
- **License:** MIT (`LICENSE`)
