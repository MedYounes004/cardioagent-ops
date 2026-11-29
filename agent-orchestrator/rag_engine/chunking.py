"""Load guideline files and split their text into stable, overlapping chunks."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from pathlib import Path

CHUNK_NAMESPACE = uuid.UUID("ef10ee79-d41f-451d-82b9-bda2a59c4c57")


@dataclass(frozen=True)
class Document:
    text: str
    source: str
    page: int | None = None


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    source: str
    page: int | None
    chunk_index: int


def load_documents(path: Path) -> list[Document]:
    """Load UTF-8 text/Markdown files and extractable PDF pages recursively."""
    if not path.exists():
        raise FileNotFoundError(f"guideline path does not exist: {path}")

    files = [path] if path.is_file() else sorted(path.rglob("*"))
    documents: list[Document] = []
    for file_path in files:
        if not file_path.is_file():
            continue
        suffix = file_path.suffix.lower()
        if suffix in {".txt", ".md"}:
            relative_source = _source_name(path, file_path)
            text = file_path.read_text(encoding="utf-8")
            if text.strip():
                documents.append(Document(text=text, source=relative_source))
        elif suffix == ".pdf":
            from pypdf import PdfReader

            relative_source = _source_name(path, file_path)
            for page_number, page in enumerate(PdfReader(file_path).pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    documents.append(
                        Document(text=text, source=relative_source, page=page_number)
                    )
    return documents


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[str]:
    """Split text by character count, preferring word boundaries and retaining overlap."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = min(start + chunk_size, len(normalized))
        if end < len(normalized):
            boundary = normalized.rfind(" ", start + chunk_size // 2, end)
            if boundary > start:
                end = boundary
        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(normalized):
            break
        next_start = end - overlap
        previous_space = normalized.rfind(" ", 0, next_start + 1)
        if previous_space >= start:
            next_start = previous_space + 1
        if next_start <= start:
            next_start = end
        start = next_start
    return chunks


def chunk_documents(
    documents: list[Document], chunk_size: int = 1000, overlap: int = 150
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for document in documents:
        for index, text in enumerate(
            chunk_text(document.text, chunk_size=chunk_size, overlap=overlap)
        ):
            stable_key = f"{document.source}:{document.page}:{index}:{text}"
            chunk_id = str(uuid.uuid5(CHUNK_NAMESPACE, stable_key))
            chunks.append(
                Chunk(
                    id=chunk_id,
                    text=text,
                    source=document.source,
                    page=document.page,
                    chunk_index=index,
                )
            )
    return chunks


def _source_name(root: Path, file_path: Path) -> str:
    if root.is_file():
        return file_path.name
    return file_path.relative_to(root).as_posix()
