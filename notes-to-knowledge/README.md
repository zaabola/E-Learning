# Notes to Knowledge

Assistant d'étude : l'étudiant dépose ses cours et ses notes (PDF, PDF scannés, notes manuscrites, texte).
L'application les lit (texte, figures, OCR), répond aux questions avec des citations vérifiées (RAG), produit
un cours structuré par chapitres et une fiche de révision qui compare le cours aux notes. Un juge LLM évalue la
qualité. Chaque étudiant a ses propres matières.

## Prérequis
- Python 3.13, Docker (pour Qdrant), Tesseract OCR (`fra+eng`, chemin dans `assistant/config.yaml` → `layout.tesseract_cmd`)
- Une clé NVIDIA (build.nvidia.com) dans `notes-to-knowledge/.env` : copier `assistant/.env.example`

## Installation (depuis `notes-to-knowledge/`)
```powershell
python -m venv .venv; .venv\Scripts\Activate.ps1
pip install -r assistant/requirements.lock.txt
copy assistant\.env.example .env      # puis mettre la vraie clé
```

## Lancer (toujours depuis `notes-to-knowledge/`)
```powershell
docker compose up -d                                                  # Qdrant (:6333)
python -m assistant.worker                                            # tâches de fond (lecture, cours, fiche)
streamlit run assistant/app/student_app.py --server.port=8502         # étudiant : http://localhost:8502/?etudiant=alice
streamlit run assistant/app/streamlit_app.py                          # interface dev : http://localhost:8501
python -m assistant.scripts.judge                                     # juge LLM (optionnel)
```

## Tests
```powershell
pytest              # sans appel réseau
pytest -m live      # appels réels à l'API NVIDIA
```
Les données (base SQLite, cache, fichiers) sont créées dans `data/`, ignoré par git.
