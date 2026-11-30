from __future__ import annotations

import logging
from typing import Any, List

import numpy as np

from app.config import settings
from app.services.model_lifecycle import model_lifecycle

logger = logging.getLogger(__name__)


def _load_embedding_model() -> Any:
    import torch
    from sentence_transformers import SentenceTransformer

    device = settings.resolve_torch_device()
    if device == "cpu":
        torch.set_num_threads(6)

    model_kwargs: dict[str, Any] = {}
    if device == "cuda":
        model_kwargs["torch_dtype"] = torch.float16

    logger.info("Loading embedding model %s on %s", settings.embedding_model, device)
    try:
        model = SentenceTransformer(
            settings.embedding_model,
            device=device,
            local_files_only=True,
            model_kwargs=model_kwargs if model_kwargs else None,
        )
    except Exception:
        model = SentenceTransformer(
            settings.embedding_model,
            device=device,
            model_kwargs=model_kwargs if model_kwargs else None,
        )
    model.max_seq_length = 384
    return model


def encode_texts(texts: List[str], batch_size: int = 32) -> np.ndarray:
    """
    Encodes texts into L2-normalized float32 embeddings using BGE-M3 (kept warm in memory).
    """
    if not texts:
        return np.zeros((0, 1), dtype=np.float32)

    model = model_lifecycle.acquire(f"emb:{settings.embedding_model}", _load_embedding_model)
    vecs = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    arr = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    return arr / norms
