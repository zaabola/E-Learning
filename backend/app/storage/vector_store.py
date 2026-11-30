from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

import numpy as np

from app.config import settings
from app.models.schemas import FusedKnowledgeCluster, ProvenancePointer
from app.pipeline.stage2_fusion.embeddings import encode_texts

logger = logging.getLogger(__name__)


class MultimodalVectorStore:
    """
    Persistent ChromaDB vector store indexing Stage 2 FusedKnowledgeClusters
    with precomputed BGE-M3 embeddings and strict provenance metadata.
    Used by Stage 4 Critic verification and 'Ask the Podcast' Multimodal RAG.
    """

    def __init__(self) -> None:
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            import chromadb
            self._client = chromadb.PersistentClient(path=str(settings.chroma_dir))
        return self._client

    @staticmethod
    def _collection_name(course_id: str) -> str:
        safe = "".join(c if c.isalnum() or c in "_-" else "_" for c in course_id)
        return f"course_{safe}"[:63]

    def index_clusters(
        self,
        course_id: str,
        clusters: List[FusedKnowledgeCluster],
        embeddings: Optional[np.ndarray] = None,
    ) -> int:
        if not clusters:
            return 0

        client = self._get_client()
        col_name = self._collection_name(course_id)
        try:
            client.delete_collection(col_name)
        except Exception:
            pass

        col = client.create_collection(
            name=col_name,
            metadata={"hnsw:space": "cosine"},
        )

        if embeddings is None or len(embeddings) != len(clusters):
            embeddings = encode_texts([c.synthesized_text for c in clusters])

        ids = [c.cluster_id for c in clusters]
        docs = [c.synthesized_text for c in clusters]
        metas = [
            {
                "course_id": course_id,
                "cluster_id": c.cluster_id,
                "importance_score": float(c.importance_score),
                "modalities": ",".join(m.value for m in c.modalities),
                "provenance_json": json.dumps(
                    [p.model_dump() for p in c.provenance_pointers], ensure_ascii=False
                ),
            }
            for c in clusters
        ]

        col.add(
            ids=ids,
            documents=docs,
            embeddings=[vec.tolist() for vec in embeddings],
            metadatas=metas,
        )
        return len(clusters)

    def query(
        self,
        course_id: str,
        query_text: str,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        client = self._get_client()
        col_name = self._collection_name(course_id)
        try:
            col = client.get_collection(col_name)
        except Exception:
            return []

        count = col.count()
        if count == 0:
            return []

        q_emb = encode_texts([query_text])[0].tolist()
        res = col.query(
            query_embeddings=[q_emb],
            n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"],
        )

        hits: List[Dict[str, Any]] = []
        ids = res.get("ids", [[]])[0]
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]

        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            prov_raw = meta.get("provenance_json", "[]") if meta else "[]"
            try:
                provenances = [ProvenancePointer.model_validate(p) for p in json.loads(prov_raw)]
            except Exception:
                provenances = []
            # Chroma cosine distance = 1 - cosine_similarity
            sim = round(max(0.0, 1.0 - float(dist)), 4)
            hits.append(
                {
                    "cluster_id": cid,
                    "text": doc,
                    "similarity": sim,
                    "importance_score": float(meta.get("importance_score", 0.5)) if meta else 0.5,
                    "provenances": provenances,
                }
            )
        return hits


vector_store = MultimodalVectorStore()
