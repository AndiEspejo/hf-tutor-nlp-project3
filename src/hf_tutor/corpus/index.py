"""Índice vectorial persistente de chunks del curso (Chroma, similitud coseno)."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from hf_tutor.corpus.embeddings import Embedder

COLLECTION = "course_chunks"
BATCH_SIZE = 128


@dataclass(frozen=True)
class Chunk:
    id: str
    course: str
    unit_title: str
    section_title: str
    local: str
    url: str
    curriculum_position: int
    heading_path: str
    text: str

    def embedding_text(self) -> str:
        return f"{self.section_title} | {self.heading_path}\n\n{self.text}"


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float


_METADATA_FIELDS = [f.name for f in fields(Chunk) if f.name not in ("id", "text")]


class CourseIndex:
    def __init__(self, persist_dir: Path, embedder: Embedder) -> None:
        persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(persist_dir), settings=ChromaSettings(anonymized_telemetry=False)
        )
        self._embedder = embedder

    def _collection(self):
        return self._client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    def count(self) -> int:
        return self._collection().count()

    def rebuild(self, chunks: list[Chunk]) -> int:
        """Reemplaza todo el índice con `chunks`; devuelve cuántos se indexaron."""
        if COLLECTION in [c.name for c in self._client.list_collections()]:
            self._client.delete_collection(COLLECTION)
        collection = self._collection()
        for start in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[start : start + BATCH_SIZE]
            collection.add(
                ids=[c.id for c in batch],
                documents=[c.text for c in batch],
                embeddings=self._embedder.embed_documents([c.embedding_text() for c in batch]),
                metadatas=[{name: getattr(c, name) for name in _METADATA_FIELDS} for c in batch],
            )
        return collection.count()

    def search(
        self, query: str, k: int = 5, course: str | None = None, before_position: int | None = None
    ) -> list[SearchHit]:
        collection = self._collection()
        total = collection.count()
        if total == 0:
            return []
        result = collection.query(
            query_embeddings=[self._embedder.embed_query(query)],
            n_results=min(k, total),
            where=_where(course, before_position),
            include=["documents", "metadatas", "distances"],
        )
        return [
            SearchHit(chunk=Chunk(id=id_, text=doc, **meta), score=1.0 - distance)
            for id_, doc, meta, distance in zip(
                result["ids"][0],
                result["documents"][0],
                result["metadatas"][0],
                result["distances"][0],
                strict=True,
            )
        ]

    def search_lessons(
        self, query: str, k: int = 3, course: str | None = None, before_position: int | None = None
    ) -> list[SearchHit]:
        """El chunk con mejor puntaje por lección, para recomendar lecciones completas."""
        best: dict[str, SearchHit] = {}
        for hit in self.search(query, k=k * 5, course=course, before_position=before_position):
            key = f"{hit.chunk.course}:{hit.chunk.local}"
            if key not in best:
                best[key] = hit
        return list(best.values())[:k]


def _where(course: str | None, before_position: int | None) -> dict[str, Any] | None:
    conditions: list[dict[str, Any]] = []
    if course is not None:
        conditions.append({"course": course})
    if before_position is not None:
        conditions.append({"curriculum_position": {"$lt": before_position}})
    if not conditions:
        return None
    return conditions[0] if len(conditions) == 1 else {"$and": conditions}
