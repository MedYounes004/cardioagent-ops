"""Index document chunks in a persistent Qdrant collection."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from rag_engine.chunking import Document, chunk_documents
from rag_engine.retriever import DEFAULT_EMBEDDING_MODEL


def index_documents(
    documents: Sequence[Document],
    client: Any,
    collection: str = "esc_guidelines",
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    chunk_size: int = 1000,
    overlap: int = 150,
    batch_size: int = 64,
    embedder: Any | None = None,
) -> int:
    if batch_size < 1:
        raise ValueError("batch_size must be greater than zero")
    chunks = chunk_documents(list(documents), chunk_size, overlap)
    if not chunks:
        return 0

    if embedder is None:
        from sentence_transformers import SentenceTransformer

        embedder = SentenceTransformer(model_name)

    vectors = embedder.encode(
        [chunk.text for chunk in chunks],
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    if len(vectors) != len(chunks):
        raise ValueError("embedding model returned an unexpected number of vectors")
    vector_size = len(vectors[0])
    if vector_size == 0 or any(len(vector) != vector_size for vector in vectors):
        raise ValueError("embedding model returned vectors with inconsistent dimensions")

    from qdrant_client.http import models

    if client.collection_exists(collection):
        existing = client.get_collection(collection)
        configured_vectors = existing.config.params.vectors
        configured_size = (
            configured_vectors.size
            if hasattr(configured_vectors, "size")
            else None
        )
        if configured_size != vector_size:
            raise ValueError(
                f"collection {collection!r} has vector size {configured_size}, "
                f"but the embedding model produces {vector_size}"
            )
    else:
        client.create_collection(
            collection_name=collection,
            vectors_config=models.VectorParams(
                size=vector_size, distance=models.Distance.COSINE
            ),
        )

    for start in range(0, len(chunks), batch_size):
        batch_chunks = chunks[start : start + batch_size]
        batch_vectors = vectors[start : start + batch_size]
        client.upsert(
            collection_name=collection,
            points=[
                models.PointStruct(
                    id=chunk.id,
                    vector=vector.tolist(),
                    payload={
                        "text": chunk.text,
                        "source": chunk.source,
                        "page": chunk.page,
                        "chunk_index": chunk.chunk_index,
                    },
                )
                for chunk, vector in zip(batch_chunks, batch_vectors, strict=True)
            ],
            wait=True,
        )
    return len(chunks)
