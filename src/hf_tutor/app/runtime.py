"""Recursos compartidos de la app: settings y el grafo del tutor compilado."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from hf_tutor.agents.chat import IndexNotBuiltError, build_chat_graph
from hf_tutor.config import ConfigError, Settings, load_settings


@dataclass(frozen=True)
class Runtime:
    graph: object
    settings: Settings


def create_runtime() -> Runtime:
    """Construye el grafo desde el entorno; lanza ConfigError o IndexNotBuiltError."""
    from hf_tutor.corpus.embeddings import SentenceTransformerEmbedder

    settings = load_settings()
    embedder = SentenceTransformerEmbedder(settings.embedding_model)
    graph, _store, _close = build_chat_graph(settings, embedder)
    return Runtime(graph=graph, settings=settings)


@st.cache_resource(show_spinner=False)
def get_settings() -> Settings:
    return load_settings(require_api_key=False)


@st.cache_resource(show_spinner=False)
def get_runtime() -> Runtime:
    return create_runtime()


def runtime_or_stop() -> Runtime:
    """El grafo del tutor, o un `st.error` con el mensaje exacto y el script detenido."""
    try:
        return get_runtime()
    except (ConfigError, IndexNotBuiltError) as exc:
        st.error(str(exc))
        st.stop()
