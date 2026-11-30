from __future__ import annotations

import gc
import logging
from typing import Any, Callable, Dict

logger = logging.getLogger(__name__)


class SequentialModelLifecycle:
    """
    Caches local embedding (BGE-M3) and NLI (mDeBERTa-XNLI) models in memory
    after their first load so Stage 2, Stage 4 Critic, and RAG never ping-pong
    reload weights from disk across dialogue turns.
    """

    def __init__(self) -> None:
        self._cache: Dict[str, Any] = {}

    def acquire(self, key: str, loader: Callable[[], Any]) -> Any:
        if key in self._cache and self._cache[key] is not None:
            return self._cache[key]

        logger.info("Loading model '%s' into memory cache (one-time load)...", key)
        model = loader()
        self._cache[key] = model
        return model

    def release(self) -> None:
        # Keep CPU/RAM models warm in self._cache; only flush unused garbage/CUDA cache
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


model_lifecycle = SequentialModelLifecycle()
