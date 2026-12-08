# Contributing to POKÉLEARN

Thank you for contributing to **POKÉLEARN** (DeepThinkers — ESPRIT). Please follow these guidelines so the HTML5 RPG engine, AI model backend, and Kaggle workflows stay reliable and conflict-free.

## Branch & Pull Request Workflow

1. Branch off the latest `main`:
   ```bash
   git checkout main
   git pull origin main
   git checkout -b feat/your-topic
   ```
2. Keep pull requests focused on a single feature, bugfix, model improvement, or documentation update.
3. Target `main` when opening a Pull Request on GitHub.

## Hard Architecture Rules

- **Zero-build frontend:** Do not introduce npm runtime dependencies, ES module bundlers, or build steps. Scripts load in plain `<script>` order from `index.html`.
- **Graceful offline & Canvas fallbacks:** Every sprite/tile renderer must fall back cleanly to code-drawn art in `js/data/sprites.js`, and every `/api/*` call must degrade gracefully when running via `file://` without a live backend.
- **Local-only assets:** Never hotlink external image or audio URLs at runtime. Commit validated local assets under `assets/`.
- **Protect secrets & credentials:** Never commit API keys (such as `NVIDIA_API_KEY`, Hugging Face tokens, or `.env` files) or temporary notebooks/data caches.

## Required Validation Before Opening a PR

Run these checks from the repository root before committing:

```powershell
# 1. JavaScript syntax & RPG data/map/warp/sprite integrity
Get-ChildItem js -Recurse -Filter *.js | ForEach-Object { node --check $_.FullName }
node validate.js

# 2. Python backend syntax verification
python -m py_compile server.py kaggle_run_game.py kaggle_run_gemma4_worker.py kaggle_tunnel.py `
  Models/OralCoach/oral_coach_service.py Models/OralVerifier/gemma4_verifier_service.py `
  Models/EduCast/educast_service.py Models/PresentationCoach/presentation_coach_service.py `
  Models/NotesToKnowledge/notes_to_knowledge_service.py
```

When modifying save structures (`js/save.js`), document any save-slot or schema version bumps in your PR description, and keep `README.md` updated whenever user-facing controls or features change.
