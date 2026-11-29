"""Protocol-compatible asynchronous retrieval backed by Qdrant."""

from __future__ import annotations

import asyncio
import threading
from typing import Any

from app.schemas import Passage

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class QdrantRetriever:
    """Embed a query with Sentence Transformers and return Qdrant passages."""

    def __init__(
        self,
        url: str,
        collection: str = "esc_guidelines",
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        client: Any | None = None,
        embedder: Any | None = None,
    ) -> None:
        if not url:
            raise ValueError("QDRANT_URL must be configured")
        self.url = url
        self.collection = collection
        self.model_name = model_name
        self._client = client
        self._embedder = embedder
        self._initialization_lock = threading.Lock()

    @property
    def configured(self) -> bool:
        return bool(self.url)

    async def search(self, query: str, k: int = 3) -> list[Passage]:
        if not query.strip() or k <= 0:
            return []
        return await asyncio.to_thread(self._search, query, k)

    def _search(self, query: str, k: int) -> list[Passage]:
        vector = self._get_embedder().encode(
            query, normalize_embeddings=True, show_progress_bar=False
        )
        response = self._get_client().query_points(
            collection_name=self.collection,
            query=vector.tolist(),
            limit=k,
            with_payload=True,
        )
        passages: list[Passage] = []
        for point in response.points:
            payload = point.payload or {}
            text = payload.get("text")
            if not isinstance(text, str) or not text.strip():
                continue
            source = payload.get("source")
            passages.append(
                Passage(
                    source=source if isinstance(source, str) else "unknown",
                    text=text,
                    score=point.score,
                )
            )
        return passages

    def _get_client(self) -> Any:
        if self._client is None:
            with self._initialization_lock:
                if self._client is None:
                    from qdrant_client import QdrantClient

                    self._client = QdrantClient(url=self.url)
        return self._client

    def _get_embedder(self) -> Any:
        if self._embedder is None:
            with self._initialization_lock:
                if self._embedder is None:
                    from sentence_transformers import SentenceTransformer

                    self._embedder = SentenceTransformer(self.model_name)
        return self._embedder

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
