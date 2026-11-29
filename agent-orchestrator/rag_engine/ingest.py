"""CLI for loading ESC guideline files and indexing them in Qdrant."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from qdrant_client import QdrantClient

from rag_engine.chunking import load_documents
from rag_engine.indexer import index_documents
from rag_engine.retriever import DEFAULT_EMBEDDING_MODEL


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path",
        type=Path,
        help="directory or file containing extractable PDF, Markdown, or UTF-8 text",
    )
    parser.add_argument(
        "--url", default=os.getenv("QDRANT_URL", "http://localhost:6333")
    )
    parser.add_argument(
        "--collection", default=os.getenv("QDRANT_COLLECTION", "esc_guidelines")
    )
    parser.add_argument(
        "--model", default=os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    )
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--overlap", type=int, default=150)
    args = parser.parse_args()

    documents = load_documents(args.path)
    if not documents:
        parser.error(f"no extractable PDF, Markdown, or text documents found in {args.path}")
    client = QdrantClient(url=args.url)
    try:
        count = index_documents(
            documents,
            client,
            collection=args.collection,
            model_name=args.model,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
        )
    finally:
        client.close()
    print(f"Indexed {count} chunks from {len(documents)} document pages.")


if __name__ == "__main__":
    main()
