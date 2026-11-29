"""Measure retrieval hit-rate against a small source-labeled evaluation set."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any

from rag_engine.retriever import DEFAULT_EMBEDDING_MODEL, QdrantRetriever


def retrieval_hit_rate(results: list[list[str]], relevant_sources: list[set[str]]) -> float:
    if not results or len(results) != len(relevant_sources):
        raise ValueError("results and relevant_sources must have the same non-zero length")
    hits = sum(
        bool(set(returned_sources) & expected)
        for returned_sources, expected in zip(results, relevant_sources, strict=True)
    )
    return hits / len(results)


def load_queries(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("evaluation file must contain a non-empty JSON array")
    for item in data:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("query"), str)
            or not item["query"].strip()
            or not isinstance(item.get("relevant_sources"), list)
            or not item["relevant_sources"]
            or not all(isinstance(source, str) for source in item["relevant_sources"])
        ):
            raise ValueError(
                "each evaluation item needs a non-empty query and relevant_sources array"
            )
    return data


async def evaluate(
    retriever: QdrantRetriever, queries: list[dict[str, Any]], k: int
) -> tuple[float, list[tuple[str, list[str], bool]]]:
    results: list[list[str]] = []
    details: list[tuple[str, list[str], bool]] = []
    expected: list[set[str]] = []
    for item in queries:
        passages = await retriever.search(item["query"], k=k)
        sources = [passage.source for passage in passages]
        relevant = set(item["relevant_sources"])
        results.append(sources)
        expected.append(relevant)
        details.append((item["query"], sources, bool(set(sources) & relevant)))
    return retrieval_hit_rate(results, expected), details


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--url", default=os.getenv("QDRANT_URL", "http://localhost:6333"))
    parser.add_argument(
        "--collection", default=os.getenv("QDRANT_COLLECTION", "esc_guidelines")
    )
    parser.add_argument(
        "--model", default=os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    )
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--min-hit-rate", type=float, default=0.0)
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k must be at least one")
    if not 0 <= args.min_hit_rate <= 1:
        parser.error("--min-hit-rate must be between zero and one")

    queries = load_queries(args.queries)
    retriever = QdrantRetriever(args.url, args.collection, args.model)
    try:
        hit_rate, details = asyncio.run(evaluate(retriever, queries, args.k))
    finally:
        retriever.close()
    for query, sources, hit in details:
        print(f"{'HIT' if hit else 'MISS'}: {query} -> {', '.join(sources) or 'no results'}")
    print(f"Retrieval hit-rate@{args.k}: {hit_rate:.1%} ({len(details)} queries)")
    if hit_rate < args.min_hit_rate:
        raise SystemExit(
            f"hit-rate {hit_rate:.1%} is below required {args.min_hit_rate:.1%}"
        )


if __name__ == "__main__":
    main()
