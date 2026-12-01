"""SO-PSA-01: Prepared Speech Comparison & English Oral Proficiency Assessment."""

import os as _os
from pathlib import Path as _Path

ROOT = _Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"

# Portable, self-contained model store. Every model lives inside the project folder, so
# copying the folder to another PC carries the models with it, and nothing is read from the
# user profile:
#   models/hf/hub        Hugging Face cache (Whisper, embeddings, NLI, Moonshine)
#   models/languagetool  LanguageTool server (grammar)
#   models/llm           GGUF files for llama.cpp (psa/llm/providers.py)
# This must run before huggingface_hub is imported, which happens because every entry point
# imports psa first. A variable that is already set in the environment wins.
for _k, _v in {
    "HF_HUB_CACHE": str(MODELS_DIR / "hf" / "hub"),
    "LTP_PATH": str(MODELS_DIR / "languagetool"),
    # Quieter model loading on Windows (no symlink warnings / progress bars in logs).
    "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "TRANSFORMERS_VERBOSITY": "error",
    "TOKENIZERS_PARALLELISM": "false",
    # Local-only rule: use cached checkpoints without contacting the Hub at run time.
    # scripts/download_models.py switches this off for itself.
    "HF_HUB_OFFLINE": "1",
}.items():
    _os.environ.setdefault(_k, _v)

__version__ = "0.1.0"
