"""Embeddings locales de Hugging Face (sentence-transformers)."""

from __future__ import annotations

from typing import Protocol


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class SentenceTransformerEmbedder:
    """Encapsula un modelo de sentence-transformers; agrega los prefijos query/passage
    que esperan los modelos E5."""

    def __init__(self, model_name: str, batch_size: int = 32, show_progress: bool = False) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.show_progress = show_progress
        self._uses_e5_prefixes = "e5" in model_name.lower()
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prefixed = [f"passage: {t}" for t in texts] if self._uses_e5_prefixes else texts
        return self._encode(prefixed, self.show_progress)

    def embed_query(self, text: str) -> list[float]:
        prefixed = f"query: {text}" if self._uses_e5_prefixes else text
        return self._encode([prefixed], False)[0]

    def _encode(self, texts: list[str], progress: bool) -> list[list[float]]:
        vectors = self.model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=progress
        )
        return vectors.tolist()
