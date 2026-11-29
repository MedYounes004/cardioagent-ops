import asyncio
import sys
import types
from types import SimpleNamespace

import pytest

from app.schemas import Passage
from rag_engine.chunking import Document, chunk_documents, chunk_text, load_documents
from rag_engine.evaluate import evaluate, load_queries, retrieval_hit_rate
from rag_engine.indexer import index_documents
from rag_engine.retriever import QdrantRetriever


def test_chunk_text_normalizes_and_overlaps():
    chunks = chunk_text("one two three four five six", chunk_size=12, overlap=4)
    assert chunks == ["one two", "two three", "three four", "four five", "five six"]


def test_chunk_text_rejects_invalid_overlap():
    with pytest.raises(ValueError, match="overlap"):
        chunk_text("text", chunk_size=5, overlap=5)


def test_chunk_documents_assigns_stable_source_aware_ids():
    document = Document("A short guideline excerpt.", "chapter.pdf", page=2)
    first = chunk_documents([document], chunk_size=100, overlap=0)
    second = chunk_documents([document], chunk_size=100, overlap=0)
    assert first[0].id == second[0].id
    assert first[0].source == "chapter.pdf"
    assert first[0].page == 2


def test_retrieval_hit_rate_counts_queries_with_any_relevant_source():
    assert retrieval_hit_rate(
        [["a.txt", "b.txt"], ["c.txt"], ["c.txt"]],
        [{"b.txt"}, {"missing.txt"}, {"c.txt"}],
    ) == pytest.approx(2 / 3)


def test_retrieval_hit_rate_rejects_empty_or_mismatched_results():
    with pytest.raises(ValueError):
        retrieval_hit_rate([], [])
    with pytest.raises(ValueError):
        retrieval_hit_rate([["a.txt"]], [])


def test_load_queries_checks_required_fields(tmp_path):
    query_file = tmp_path / "queries.json"
    query_file.write_text('[{"query":"topic","relevant_sources":["topic.txt"]}]', encoding="utf-8")
    assert load_queries(query_file)[0]["query"] == "topic"
    query_file.write_text('[{"query":"","relevant_sources":[]}]', encoding="utf-8")
    with pytest.raises(ValueError, match="each evaluation item"):
        load_queries(query_file)


def test_load_documents_reads_supported_text_files(tmp_path):
    (tmp_path / "chapter.md").write_text("Guideline text.", encoding="utf-8")
    (tmp_path / "ignored.html").write_text("Not supported.", encoding="utf-8")
    documents = load_documents(tmp_path)
    assert documents == [Document("Guideline text.", "chapter.md")]


def test_index_documents_creates_collection_and_upserts_chunks(monkeypatch):
    class Vector(list):
        def tolist(self):
            return list(self)

    class Embedder:
        def encode(self, texts, **kwargs):
            assert texts == ["A short passage."]
            return [Vector([0.1, 0.2])]

    class Client:
        def __init__(self):
            self.created = None
            self.points = []

        def collection_exists(self, collection):
            return False

        def create_collection(self, **kwargs):
            self.created = kwargs

        def upsert(self, **kwargs):
            self.points.extend(kwargs["points"])

    models = SimpleNamespace(
        VectorParams=lambda **kwargs: SimpleNamespace(**kwargs),
        Distance=SimpleNamespace(COSINE="cosine"),
        PointStruct=lambda **kwargs: SimpleNamespace(**kwargs),
    )
    qdrant_module = types.ModuleType("qdrant_client")
    http_module = types.ModuleType("qdrant_client.http")
    http_module.models = models
    monkeypatch.setitem(sys.modules, "qdrant_client", qdrant_module)
    monkeypatch.setitem(sys.modules, "qdrant_client.http", http_module)

    client = Client()
    count = index_documents(
        [Document("A short passage.", "chapter.txt")],
        client,
        collection="guidelines",
        chunk_size=100,
        overlap=0,
        embedder=Embedder(),
    )
    assert count == 1
    assert client.created["collection_name"] == "guidelines"
    assert client.created["vectors_config"].size == 2
    assert client.created["vectors_config"].distance == "cosine"
    assert client.points[0].payload["source"] == "chapter.txt"
    assert client.points[0].payload["text"] == "A short passage."


def test_qdrant_retriever_returns_passages_and_scores():
    class Embedder:
        def encode(self, query, **kwargs):
            assert query == "guideline query"
            return SimpleNamespace(tolist=lambda: [0.1, 0.2])

    class Client:
        def query_points(self, **kwargs):
            assert kwargs["limit"] == 2
            return SimpleNamespace(
                points=[
                    SimpleNamespace(
                        payload={"source": "chapter.pdf", "text": "Relevant passage"},
                        score=0.91,
                    ),
                    SimpleNamespace(payload={"source": "empty", "text": " "}, score=0.1),
                ]
            )

    retriever = QdrantRetriever("http://qdrant", client=Client(), embedder=Embedder())
    passages = asyncio.run(retriever.search("guideline query", k=2))
    assert passages == [
        Passage(source="chapter.pdf", text="Relevant passage", score=0.91)
    ]


def test_qdrant_retriever_skips_empty_queries_and_nonpositive_k():
    retriever = QdrantRetriever("http://qdrant")
    assert asyncio.run(retriever.search("  ")) == []
    assert asyncio.run(retriever.search("query", k=0)) == []


def test_qdrant_retriever_requires_url():
    with pytest.raises(ValueError, match="QDRANT_URL"):
        QdrantRetriever("")


def test_evaluate_returns_hit_flags_for_expected_sources():
    class Retriever:
        async def search(self, query, k=3):
            source = "expected.txt" if query == "match" else "other.txt"
            return [Passage(source=source, text="passage")]

    queries = [
        {"query": "match", "relevant_sources": ["expected.txt"]},
        {"query": "miss", "relevant_sources": ["expected.txt"]},
    ]
    hit_rate, details = asyncio.run(evaluate(Retriever(), queries, k=1))
    assert hit_rate == 0.5
    assert details == [
        ("match", ["expected.txt"], True),
        ("miss", ["other.txt"], False),
    ]
